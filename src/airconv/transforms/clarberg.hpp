#pragma once

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace mullion::clarberg {
using namespace llvm;

// Static bounds and sign-directed lowering (Clarberg et al., 2010, §§4.1–4.3).
// The domain is finite nonnegative scalar binary32, excluding -0 and
// subnormals. Unknown includes untyped reads, NaN and unproved branches.
// Nothing is evaluated at a reduced precision or moved across a branch.
struct Bounds {
  APFloat lo, hi;
};

inline std::optional<Bounds>
unsignedRange(Value *v) {
  if (!v->getType()->isIntegerTy(32))
    return std::nullopt;
  uint32_t top = UINT32_MAX;
  if (auto b = dyn_cast<BinaryOperator>(v)) {
    if (auto k = dyn_cast<ConstantInt>(b->getOperand(1))) {
      if (b->getOpcode() == Instruction::And)
        top = k->getZExtValue();
      if (b->getOpcode() == Instruction::LShr && k->getZExtValue() < 32)
        top >>= k->getZExtValue();
    }
  } else if (auto z = dyn_cast<ZExtInst>(v)) {
    top >>= 32 - z->getSrcTy()->getIntegerBitWidth();
  }
  APFloat hi(0.0f);
  hi.convertFromAPInt(APInt(32, top), false, APFloat::rmTowardPositive);
  return Bounds{APFloat(0.0f), hi};
}

inline std::optional<Bounds>
infer(Value *v, unsigned &budget) {
  if (!budget || !v->getType()->isFloatTy())
    return std::nullopt;
  --budget;
  if (auto k = dyn_cast<ConstantFP>(v)) {
    const APFloat &x = k->getValueAPF();
    if (!x.isNegative() && (x.isNormal() || x.isZero()))
      return Bounds{x, x};
    return std::nullopt;
  }
  if (auto s = dyn_cast<SelectInst>(v)) {
    auto a = infer(s->getTrueValue(), budget);
    auto b = infer(s->getFalseValue(), budget);
    if (a && b)
      return Bounds{std::min(a->lo, b->lo), std::max(a->hi, b->hi)};
    return std::nullopt;
  }
  if (auto u = dyn_cast<UIToFPInst>(v))
    return unsignedRange(u->getOperand(0));
  auto c = dyn_cast<CallInst>(v);
  if (!c || !c->getCalledFunction())
    return std::nullopt;
  auto name = c->getCalledFunction()->getName();
  if (name == "air.convert.f.f32.u.i32" && c->arg_size() == 1)
    return unsignedRange(c->getArgOperand(0));
  if (name != "air.fma.f32" || c->arg_size() != 3)
    return std::nullopt;
  auto a = infer(c->getArgOperand(0), budget);
  auto b = infer(c->getArgOperand(1), budget);
  auto d = infer(c->getArgOperand(2), budget);
  if (!a || !b || !d)
    return std::nullopt;
  // All operands are nonnegative, so only two corners are needed.
  // Outward rounding includes a possible one-ulp crossing of the clamp.
  // Require a normal lower bound to avoid dependence on flush-to-zero.
  a->lo.fusedMultiplyAdd(b->lo, d->lo, APFloat::rmTowardNegative);
  a->hi.fusedMultiplyAdd(b->hi, d->hi, APFloat::rmTowardPositive);
  if (!a->lo.isNormal() || !a->hi.isNormal())
    return std::nullopt;
  return a;
}

inline Value *
lower(CallInst &call) {
  if (!call.getType()->isFloatTy() || !call.getCalledFunction() || !call.doesNotAccessMemory() ||
      call.isConvergent() || call.hasOperandBundles() || call.isMustTailCall())
    return nullptr;
  auto name = call.getCalledFunction()->getName();
  unsigned budget = 16;
  bool absolute = name == "air.fast_fabs.f32" || name == "air.fabs.f32";
  if (call.arg_size() == 1 && (absolute || name == "air.fast_saturate.f32")) {
    auto x = call.getArgOperand(0);
    if (auto a = infer(x, budget); a && (absolute || a->hi <= APFloat(1.0f)))
      return x;
    return nullptr;
  }
  bool minimum = name == "air.fast_fmin.f32" || name == "air.fmin.f32";
  if (call.arg_size() != 2 || !(minimum || name == "air.fast_fmax.f32" || name == "air.fmax.f32"))
    return nullptr;
  Value *x = call.getArgOperand(0), *y = call.getArgOperand(1);
  if (isa<ConstantFP>(x))
    std::swap(x, y);
  auto b = infer(y, budget);
  if (!b)
    return nullptr;
  auto a = infer(x, budget);
  if (!a)
    return nullptr;
  if (a->hi <= b->lo)
    return minimum ? x : y;
  if (b->hi <= a->lo)
    return minimum ? y : x;

  // A normalized store often has a positive bias. The upper limit can
  // still be crossed. Retain it as a saturate modifier on the original FMA.
  auto k = dyn_cast<ConstantFP>(y);
  if (name != "air.fast_fmin.f32" || !k || !k->isExactlyValue(1.0) || !a->lo.isNormal() ||
      !x->hasOneUse() || !isa<CallInst>(x))
    return nullptr;
  auto ty = x->getType();
  auto sig = FunctionType::get(ty, {ty}, false);
  auto &ctx = call.getContext();
  auto attr = AttributeList::get(ctx, {{~0U, Attribute::get(ctx, Attribute::ReadNone)},
                                       {~0U, Attribute::get(ctx, Attribute::NoUnwind)},
                                       {~0U, Attribute::get(ctx, Attribute::WillReturn)}});
  auto sat = call.getModule()->getOrInsertFunction("air.fast_saturate.f32", sig, attr);
  return IRBuilder<>(&call).CreateCall(sat, {x});
}

inline unsigned
simplify(Function &f) {
  unsigned count = 0;
  for (auto &block : f) {
    for (auto it = block.begin(); it != block.end();) {
      auto *call = dyn_cast<CallInst>(&*it++);
      if (call && !call->use_empty()) {
        if (Value *fold = lower(*call)) {
          call->replaceAllUsesWith(fold);
          call->eraseFromParent();
          ++count;
        }
      }
    }
  }
  return count;
}

// Conservative finite-interval domain for proving float->integer conversion
// guards (AIRBuilder::CreateConvertToInteger) redundant without changing
// rounding, NaN/Inf, signed-zero, subnormal/FTZ, or poison semantics.
// Every proven interval guarantees the value is finite (neither NaN nor Inf)
// and lies within [lo, hi] in exact real order.
struct FiniteBounds {
  APFloat lo, hi;
  bool mayBeNegZero;
  bool mayBeSubnormal;
};

namespace detail {

inline APFloat
apMin(const APFloat &a, const APFloat &b) {
  return a.compare(b) == APFloat::cmpLessThan ? a : b;
}

inline APFloat
apMax(const APFloat &a, const APFloat &b) {
  return a.compare(b) == APFloat::cmpGreaterThan ? a : b;
}

inline bool
isPureAirCall(const CallInst *c) {
  return c && c->getCalledFunction() && c->doesNotAccessMemory() && !c->isConvergent() && !c->hasOperandBundles() &&
         !c->isMustTailCall();
}

inline bool
hasIntPoisonFlags(const Value *v) {
  if (isa<PoisonValue>(v) || isa<UndefValue>(v))
    return true;
  if (auto *obo = dyn_cast<OverflowingBinaryOperator>(v))
    if (obo->hasNoSignedWrap() || obo->hasNoUnsignedWrap())
      return true;
  if (auto *peo = dyn_cast<PossiblyExactOperator>(v))
    if (peo->isExact())
      return true;
  return false;
}

inline bool
isFPArithOp(const Value *v) {
  if (auto *i = dyn_cast<Instruction>(v)) {
    unsigned opc = i->getOpcode();
    if (opc == Instruction::FAdd || opc == Instruction::FSub || opc == Instruction::FMul ||
        opc == Instruction::FDiv || opc == Instruction::FRem || opc == Instruction::FNeg)
      return true;
    if (auto *c = dyn_cast<CallInst>(i))
      if (auto *fn = c->getCalledFunction())
        return fn->getName() == "air.fma.f32";
  }
  return false;
}

inline std::optional<uint32_t>
unsignedBitMask(Value *v, unsigned &budget) {
  auto *ity = dyn_cast<IntegerType>(v->getType());
  if (!ity)
    return std::nullopt;
  unsigned width = ity->getBitWidth();
  if (width == 0 || width > 32)
    return std::nullopt;
  if (hasIntPoisonFlags(v))
    return std::nullopt;
  uint32_t allBits = width == 32 ? UINT32_MAX : (uint32_t(1) << width) - 1;
  if (auto *k = dyn_cast<ConstantInt>(v))
    return uint32_t(k->getZExtValue()) & allBits;
  if (!budget)
    return allBits;
  --budget;
  if (auto *z = dyn_cast<ZExtInst>(v)) {
    auto sub = unsignedBitMask(z->getOperand(0), budget);
    return sub ? std::optional<uint32_t>(*sub & allBits) : std::nullopt;
  }
  if (auto *s = dyn_cast<SelectInst>(v)) {
    if (isa<PoisonValue>(s->getCondition()) || isa<UndefValue>(s->getCondition()))
      return std::nullopt;
    auto a = unsignedBitMask(s->getTrueValue(), budget);
    auto b = unsignedBitMask(s->getFalseValue(), budget);
    return (a && b) ? std::optional<uint32_t>((*a | *b) & allBits) : std::nullopt;
  }
  if (auto *b = dyn_cast<BinaryOperator>(v)) {
    switch (b->getOpcode()) {
    case Instruction::And: {
      auto a = unsignedBitMask(b->getOperand(0), budget);
      auto c = unsignedBitMask(b->getOperand(1), budget);
      return (a && c) ? std::optional<uint32_t>((*a & *c) & allBits) : std::nullopt;
    }
    case Instruction::Or:
    case Instruction::Xor: {
      auto a = unsignedBitMask(b->getOperand(0), budget);
      auto c = unsignedBitMask(b->getOperand(1), budget);
      return (a && c) ? std::optional<uint32_t>((*a | *c) & allBits) : std::nullopt;
    }
    case Instruction::LShr: {
      auto *k = dyn_cast<ConstantInt>(b->getOperand(1));
      if (!k || k->getZExtValue() >= width)
        return std::nullopt;
      auto a = unsignedBitMask(b->getOperand(0), budget);
      return a ? std::optional<uint32_t>((*a >> k->getZExtValue()) & allBits) : std::nullopt;
    }
    default:
      break;
    }
  }
  return allBits;
}

inline std::optional<FiniteBounds>
intToFloatBounds(Value *v, bool isSigned, unsigned &budget) {
  auto *ity = dyn_cast<IntegerType>(v->getType());
  if (!ity)
    return std::nullopt;
  unsigned width = ity->getBitWidth();
  if (width == 0 || width > 32)
    return std::nullopt;
  auto mask = unsignedBitMask(v, budget);
  if (!mask)
    return std::nullopt;
  uint32_t signBit = uint32_t(1) << (width - 1);
  if (!isSigned || (*mask & signBit) == 0) {
    APFloat hi(0.0f);
    hi.convertFromAPInt(APInt(32, *mask), false, APFloat::rmTowardPositive);
    return FiniteBounds{APFloat(0.0f), hi, false, false};
  }
  APFloat lo(0.0f), hi(0.0f);
  lo.convertFromAPInt(APInt::getSignedMinValue(width), true, APFloat::rmTowardNegative);
  hi.convertFromAPInt(APInt::getSignedMaxValue(width), true, APFloat::rmTowardPositive);
  return FiniteBounds{lo, hi, false, false};
}

inline bool
intervalOverlapsSubnormal(const APFloat &lo, const APFloat &hi) {
  if (lo.isDenormal() || hi.isDenormal())
    return true;
  if (lo.isZero() && hi.isZero())
    return false;
  APFloat minNorm = APFloat::getSmallestNormalized(APFloat::IEEEsingle(), false);
  APFloat negMinNorm = APFloat::getSmallestNormalized(APFloat::IEEEsingle(), true);
  return lo.compare(minNorm) == APFloat::cmpLessThan && hi.compare(negMinNorm) == APFloat::cmpGreaterThan;
}

inline APFloat
beforeFloat(double value) {
  APFloat fp{static_cast<float>(value)};
  APInt bits = fp.bitcastToAPInt();
  return APFloat(APFloat::IEEEsingle(), bits - 1);
}

inline bool
parseFloatToIntConvert(StringRef name, bool &isSigned, uint32_t &bits) {
  if (name == "air.convert.u.i16.f.f32") {
    isSigned = false;
    bits = 16;
    return true;
  }
  if (name == "air.convert.s.i16.f.f32") {
    isSigned = true;
    bits = 16;
    return true;
  }
  if (name == "air.convert.u.i32.f.f32") {
    isSigned = false;
    bits = 32;
    return true;
  }
  if (name == "air.convert.s.i32.f.f32") {
    isSigned = true;
    bits = 32;
    return true;
  }
  if (name == "air.convert.u.i64.f.f32") {
    isSigned = false;
    bits = 64;
    return true;
  }
  if (name == "air.convert.s.i64.f.f32") {
    isSigned = true;
    bits = 64;
    return true;
  }
  return false;
}

inline bool
matchPreciseMinMaxConst(Value *v, StringRef fnName, Value *&inner, APFloat &bound) {
  auto *c = dyn_cast<CallInst>(v);
  if (!isPureAirCall(c) || c->arg_size() != 2 || c->getCalledFunction()->getName() != fnName)
    return false;
  Value *a = c->getArgOperand(0), *b = c->getArgOperand(1);
  ConstantFP *k = dyn_cast<ConstantFP>(b);
  Value *other = a;
  if (!k) {
    k = dyn_cast<ConstantFP>(a);
    other = b;
  }
  if (!k || !k->getValueAPF().isFinite())
    return false;
  inner = other;
  bound = k->getValueAPF();
  return true;
}

inline Value *
extractExactIntSource(Value *v, Type *dstTy) {
  if (auto *s = dyn_cast<SIToFPInst>(v))
    return s->getOperand(0)->getType() == dstTy ? s->getOperand(0) : nullptr;
  if (auto *u = dyn_cast<UIToFPInst>(v))
    return u->getOperand(0)->getType() == dstTy ? u->getOperand(0) : nullptr;
  if (auto *c = dyn_cast<CallInst>(v); isPureAirCall(c) && c->arg_size() == 1) {
    auto n = c->getCalledFunction()->getName();
    if ((n == "air.convert.f.f32.s.i32" || n == "air.convert.f.f32.u.i32") &&
        c->getArgOperand(0)->getType() == dstTy)
      return c->getArgOperand(0);
  }
  return nullptr;
}

} // namespace detail

inline std::optional<FiniteBounds>
inferFinite(Value *v, unsigned &budget) {
  if (!budget || !v->getType()->isFloatTy() || isa<PoisonValue>(v) || isa<UndefValue>(v))
    return std::nullopt;
  --budget;

  if (auto *k = dyn_cast<ConstantFP>(v)) {
    const APFloat &x = k->getValueAPF();
    if (!x.isFinite())
      return std::nullopt;
    return FiniteBounds{x, x, x.isNegZero(), x.isDenormal()};
  }

  if (auto *u = dyn_cast<UIToFPInst>(v))
    return detail::intToFloatBounds(u->getOperand(0), false, budget);

  if (auto *s = dyn_cast<SIToFPInst>(v))
    return detail::intToFloatBounds(s->getOperand(0), true, budget);

  if (auto *sel = dyn_cast<SelectInst>(v)) {
    if (isa<PoisonValue>(sel->getCondition()) || isa<UndefValue>(sel->getCondition()))
      return std::nullopt;
    auto a = inferFinite(sel->getTrueValue(), budget);
    auto b = inferFinite(sel->getFalseValue(), budget);
    if (!a || !b)
      return std::nullopt;
    return FiniteBounds{detail::apMin(a->lo, b->lo), detail::apMax(a->hi, b->hi),
                        a->mayBeNegZero || b->mayBeNegZero, a->mayBeSubnormal || b->mayBeSubnormal};
  }

  if (auto *un = dyn_cast<UnaryOperator>(v); un && un->getOpcode() == Instruction::FNeg) {
    if (un->hasNoNaNs() || un->hasNoInfs())
      return std::nullopt;
    auto a = inferFinite(un->getOperand(0), budget);
    if (!a)
      return std::nullopt;
    APFloat lo = a->hi;
    APFloat hi = a->lo;
    lo.changeSign();
    hi.changeSign();
    bool zeroInRange = a->lo.compare(APFloat(0.0f)) != APFloat::cmpGreaterThan &&
                       a->hi.compare(APFloat(0.0f)) != APFloat::cmpLessThan;
    return FiniteBounds{lo, hi, a->mayBeNegZero || zeroInRange, a->mayBeSubnormal};
  }

  if (auto *b = dyn_cast<BinaryOperator>(v)) {
    unsigned opc = b->getOpcode();
    if (opc != Instruction::FAdd && opc != Instruction::FSub && opc != Instruction::FMul)
      return std::nullopt;
    if (b->hasNoNaNs() || b->hasNoInfs())
      return std::nullopt;
    // Allow reassoc/contract/arcp/afn only on an isolated single operation whose
    // operands are not FP arithmetic ops, so reassociation or FMA contraction
    // cannot escape the outward-rounded IEEE interval.
    bool relaxed = b->hasAllowReassoc() || b->hasAllowContract() || b->hasAllowReciprocal() || b->hasApproxFunc();
    if (relaxed && (detail::isFPArithOp(b->getOperand(0)) || detail::isFPArithOp(b->getOperand(1))))
      return std::nullopt;
    auto lhs = inferFinite(b->getOperand(0), budget);
    auto rhs = inferFinite(b->getOperand(1), budget);
    if (!lhs || !rhs)
      return std::nullopt;

    APFloat lo(0.0f), hi(0.0f);
    if (opc == Instruction::FAdd) {
      lo = lhs->lo;
      hi = lhs->hi;
      lo.add(rhs->lo, APFloat::rmTowardNegative);
      hi.add(rhs->hi, APFloat::rmTowardPositive);
    } else if (opc == Instruction::FSub) {
      lo = lhs->lo;
      hi = lhs->hi;
      lo.subtract(rhs->hi, APFloat::rmTowardNegative);
      hi.subtract(rhs->lo, APFloat::rmTowardPositive);
    } else {
      APFloat lEnds[2] = {lhs->lo, lhs->hi};
      APFloat rEnds[2] = {rhs->lo, rhs->hi};
      bool first = true;
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          APFloat pLo = lEnds[i], pHi = lEnds[i];
          pLo.multiply(rEnds[j], APFloat::rmTowardNegative);
          pHi.multiply(rEnds[j], APFloat::rmTowardPositive);
          if (!pLo.isFinite() || !pHi.isFinite())
            return std::nullopt;
          if (first) {
            lo = pLo;
            hi = pHi;
            first = false;
          } else {
            lo = detail::apMin(lo, pLo);
            hi = detail::apMax(hi, pHi);
          }
        }
      }
    }
    if (!lo.isFinite() || !hi.isFinite())
      return std::nullopt;
    bool zeroInRange = lo.compare(APFloat(0.0f)) != APFloat::cmpGreaterThan &&
                       hi.compare(APFloat(0.0f)) != APFloat::cmpLessThan;
    bool negZero = b->hasNoSignedZeros() || lhs->mayBeNegZero || rhs->mayBeNegZero || lo.isNegZero() ||
                   hi.isNegZero() || (opc != Instruction::FMul && zeroInRange) ||
                   (opc == Instruction::FMul && zeroInRange &&
                    (lhs->lo.isNegative() || rhs->lo.isNegative()));
    return FiniteBounds{lo, hi, negZero,
                        lhs->mayBeSubnormal || rhs->mayBeSubnormal || detail::intervalOverlapsSubnormal(lo, hi)};
  }

  auto *c = dyn_cast<CallInst>(v);
  if (!detail::isPureAirCall(c))
    return std::nullopt;
  auto name = c->getCalledFunction()->getName();

  if (c->arg_size() == 1) {
    if (name == "air.convert.f.f32.u.i32")
      return detail::intToFloatBounds(c->getArgOperand(0), false, budget);
    if (name == "air.convert.f.f32.s.i32")
      return detail::intToFloatBounds(c->getArgOperand(0), true, budget);
    if (name == "air.floor.f32" || name == "air.fast_floor.f32" || name == "air.ceil.f32" ||
        name == "air.fast_ceil.f32" || name == "air.trunc.f32" || name == "air.fast_trunc.f32") {
      auto a = inferFinite(c->getArgOperand(0), budget);
      if (!a)
        return std::nullopt;
      auto rm = (name == "air.floor.f32" || name == "air.fast_floor.f32") ? APFloat::rmTowardNegative
              : (name == "air.ceil.f32" || name == "air.fast_ceil.f32")   ? APFloat::rmTowardPositive
                                                                           : APFloat::rmTowardZero;
      APFloat lo = a->lo, hi = a->hi;
      lo.roundToIntegral(rm);
      hi.roundToIntegral(rm);
      if (!lo.isFinite() || !hi.isFinite())
        return std::nullopt;
      return FiniteBounds{lo, hi, a->mayBeNegZero || a->lo.isNegative(), false};
    }
    if (name == "air.fabs.f32" || name == "air.fast_fabs.f32") {
      auto a = inferFinite(c->getArgOperand(0), budget);
      if (!a)
        return std::nullopt;
      if (a->lo.compare(APFloat(0.0f)) != APFloat::cmpLessThan)
        return FiniteBounds{a->lo, a->hi, false, a->mayBeSubnormal};
      if (a->hi.compare(APFloat(0.0f)) != APFloat::cmpGreaterThan) {
        APFloat lo = a->hi, hi = a->lo;
        lo.changeSign();
        hi.changeSign();
        return FiniteBounds{lo, hi, false, a->mayBeSubnormal};
      }
      APFloat negLo = a->lo;
      negLo.changeSign();
      return FiniteBounds{APFloat(0.0f), detail::apMax(negLo, a->hi), false, a->mayBeSubnormal};
    }
    if (name == "air.saturate.f32" || name == "air.fast_saturate.f32") {
      auto a = inferFinite(c->getArgOperand(0), budget);
      if (!a)
        return std::nullopt;
      APFloat lo = detail::apMax(APFloat(0.0f), detail::apMin(APFloat(1.0f), a->lo));
      APFloat hi = detail::apMax(APFloat(0.0f), detail::apMin(APFloat(1.0f), a->hi));
      return FiniteBounds{lo, hi, a->mayBeNegZero && lo.isZero(), a->mayBeSubnormal};
    }
    return std::nullopt;
  }

  if (c->arg_size() == 2) {
    bool isMin = name == "air.fmin.f32" || name == "air.fast_fmin.f32";
    bool isMax = name == "air.fmax.f32" || name == "air.fast_fmax.f32";
    if (!isMin && !isMax)
      return std::nullopt;
    // Require BOTH operands proven finite: MSL leaves air.fast_fmin/fast_fmax
    // undefined on NaN/Inf, so an unproved operand cannot be bounded by a clamp.
    auto a = inferFinite(c->getArgOperand(0), budget);
    auto b = inferFinite(c->getArgOperand(1), budget);
    if (!a || !b)
      return std::nullopt;
    APFloat lo = isMin ? detail::apMin(a->lo, b->lo) : detail::apMax(a->lo, b->lo);
    APFloat hi = isMin ? detail::apMin(a->hi, b->hi) : detail::apMax(a->hi, b->hi);
    return FiniteBounds{lo, hi, a->mayBeNegZero || b->mayBeNegZero, a->mayBeSubnormal || b->mayBeSubnormal};
  }

  if (c->arg_size() == 3 && name == "air.fma.f32") {
    auto a = inferFinite(c->getArgOperand(0), budget);
    auto b = inferFinite(c->getArgOperand(1), budget);
    auto d = inferFinite(c->getArgOperand(2), budget);
    if (!a || !b || !d)
      return std::nullopt;
    APFloat aEnds[2] = {a->lo, a->hi};
    APFloat bEnds[2] = {b->lo, b->hi};
    APFloat lo(0.0f), hi(0.0f);
    bool first = true;
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        APFloat cLo = aEnds[i], cHi = aEnds[i];
        cLo.fusedMultiplyAdd(bEnds[j], d->lo, APFloat::rmTowardNegative);
        cHi.fusedMultiplyAdd(bEnds[j], d->hi, APFloat::rmTowardPositive);
        if (!cLo.isFinite() || !cHi.isFinite())
          return std::nullopt;
        if (first) {
          lo = cLo;
          hi = cHi;
          first = false;
        } else {
          lo = detail::apMin(lo, cLo);
          hi = detail::apMax(hi, cHi);
        }
      }
    }
    bool zeroInRange = lo.compare(APFloat(0.0f)) != APFloat::cmpGreaterThan &&
                       hi.compare(APFloat(0.0f)) != APFloat::cmpLessThan;
    return FiniteBounds{lo, hi, a->mayBeNegZero || b->mayBeNegZero || d->mayBeNegZero || zeroInRange,
                        a->mayBeSubnormal || b->mayBeSubnormal || d->mayBeSubnormal ||
                            detail::intervalOverlapsSubnormal(lo, hi)};
  }

  return std::nullopt;
}

inline unsigned
simplifyConversionGuards(Function &f) {
  SmallVector<CallInst *, 64> converts;
  SmallVector<FCmpInst *, 64> fcmps;
  for (auto &block : f) {
    for (auto &inst : block) {
      if (auto *call = dyn_cast<CallInst>(&inst)) {
        bool isSigned = false;
        uint32_t bits = 0;
        if (detail::isPureAirCall(call) && call->arg_size() == 1 && call->getArgOperand(0)->getType()->isFloatTy() &&
            detail::parseFloatToIntConvert(call->getCalledFunction()->getName(), isSigned, bits) &&
            call->getType()->isIntegerTy(bits))
          converts.push_back(call);
      } else if (auto *cmp = dyn_cast<FCmpInst>(&inst)) {
        if (cmp->getOperand(0)->getType()->isFloatTy() && !cmp->use_empty())
          fcmps.push_back(cmp);
      }
    }
  }

  SmallVector<WeakTrackingVH, 128> dead;
  unsigned count = 0;

  // Pass 1: Remove proven-redundant air.fmax/air.fmin range clamps on scalar
  // float->integer conversions, and fold lossless exact-integer round-trips.
  for (CallInst *call : converts) {
    bool isSigned = false;
    uint32_t bits = 0;
    detail::parseFloatToIntConvert(call->getCalledFunction()->getName(), isSigned, bits);
    APFloat lowBound(float(isSigned ? -std::ldexp(1.0, int(bits - 1)) : 0.0));
    APFloat topBound = detail::beforeFloat(std::ldexp(1.0, int(isSigned ? bits - 1 : bits)));

    Value *arg = call->getArgOperand(0);
    Value *val = arg;
    CallInst *fminCall = nullptr;
    CallInst *fmaxCall = nullptr;
    APFloat minConst(0.0f), maxConst(0.0f);

    if (Value *inner = nullptr; detail::matchPreciseMinMaxConst(val, "air.fmin.f32", inner, minConst)) {
      fminCall = cast<CallInst>(val);
      val = inner;
    }
    if (Value *inner = nullptr; detail::matchPreciseMinMaxConst(val, "air.fmax.f32", inner, maxConst)) {
      fmaxCall = cast<CallInst>(val);
      val = inner;
    }

    unsigned budget = 32;
    auto bounds = inferFinite(val, budget);
    if (!bounds)
      continue;
    if (bounds->lo.compare(lowBound) == APFloat::cmpLessThan ||
        bounds->hi.compare(topBound) == APFloat::cmpGreaterThan)
      continue;
    if (fmaxCall && bounds->lo.compare(maxConst) == APFloat::cmpLessThan)
      continue;
    if (fminCall && bounds->hi.compare(minConst) == APFloat::cmpGreaterThan)
      continue;

    // Exact round-trip: float->int(int->float(x)) == x bit-for-bit when x is
    // proven inside the lossless binary32 integer range (|x| <= 2^24, x >= 0 if unsigned).
    APFloat exactLo(isSigned ? -16777216.0f : 0.0f);
    APFloat exactHi(16777216.0f);
    if (Value *intSrc = detail::extractExactIntSource(val, call->getType());
        intSrc && bounds->lo.compare(exactLo) != APFloat::cmpLessThan &&
        bounds->hi.compare(exactHi) != APFloat::cmpGreaterThan) {
      call->replaceAllUsesWith(intSrc);
      dead.push_back(call);
      if (fminCall)
        dead.push_back(fminCall);
      if (fmaxCall)
        dead.push_back(fmaxCall);
      if (auto *valInst = dyn_cast<Instruction>(val))
        dead.push_back(valInst);
      ++count;
      continue;
    }

    if (val != arg) {
      call->setArgOperand(0, val);
      if (fminCall)
        dead.push_back(fminCall);
      if (fmaxCall)
        dead.push_back(fmaxCall);
      ++count;
    }
  }

  // Pass 2: Fold proven-false overflow (fcmp oge/olt) and NaN (fcmp uno) guards
  // that feed only select instructions, preserving CFG completely.
  for (FCmpInst *cmp : fcmps) {
    if (cmp->use_empty())
      continue;
    SmallVector<SelectInst *, 4> selects;
    bool allSelectConds = true;
    for (User *u : cmp->users()) {
      auto *sel = dyn_cast<SelectInst>(u);
      if (!sel || sel->getCondition() != cmp || sel->getTrueValue() == cmp || sel->getFalseValue() == cmp) {
        allSelectConds = false;
        break;
      }
      selects.push_back(sel);
    }
    if (!allSelectConds || selects.empty())
      continue;

    bool alwaysFalse = false;
    auto pred = cmp->getPredicate();
    if (pred == FCmpInst::FCMP_UNO) {
      unsigned b0 = 32, b1 = 32;
      alwaysFalse = inferFinite(cmp->getOperand(0), b0).has_value() && inferFinite(cmp->getOperand(1), b1).has_value();
    } else if (pred == FCmpInst::FCMP_OGE) {
      if (auto *k = dyn_cast<ConstantFP>(cmp->getOperand(1));
          k && k->getValueAPF().isNormal() && !k->getValueAPF().isNegative()) {
        unsigned b0 = 32;
        if (auto a = inferFinite(cmp->getOperand(0), b0);
            a && a->hi.compare(k->getValueAPF()) == APFloat::cmpLessThan)
          alwaysFalse = true;
      }
    } else if (pred == FCmpInst::FCMP_OLT) {
      if (auto *k = dyn_cast<ConstantFP>(cmp->getOperand(1));
          k && k->getValueAPF().isNormal() && k->getValueAPF().isNegative()) {
        unsigned b0 = 32;
        if (auto a = inferFinite(cmp->getOperand(0), b0);
            a && a->lo.compare(k->getValueAPF()) != APFloat::cmpLessThan)
          alwaysFalse = true;
      }
    }

    if (!alwaysFalse)
      continue;

    for (SelectInst *sel : selects) {
      sel->replaceAllUsesWith(sel->getFalseValue());
      dead.push_back(sel);
    }
    dead.push_back(cmp);
    ++count;
  }

  // Pass 3: Erase only instructions made dead by Passes 1 and 2.
  bool progress = true;
  while (progress) {
    progress = false;
    for (auto &vh : dead) {
      auto *inst = dyn_cast_or_null<Instruction>(static_cast<Value *>(vh));
      if (!inst || !inst->use_empty())
        continue;
      if (isa<SelectInst>(inst) || isa<FCmpInst>(inst) || isa<SIToFPInst>(inst) || isa<UIToFPInst>(inst) ||
          detail::isPureAirCall(dyn_cast<CallInst>(inst))) {
        inst->eraseFromParent();
        vh = nullptr;
        progress = true;
      }
    }
  }

  return count;
}

} // namespace mullion::clarberg
