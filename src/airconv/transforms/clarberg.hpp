#pragma once

#include "llvm/ADT/APFloat.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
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
  if (count)
    llvm::errs() << "mullion: " << count << " interval simplifications in " << f.getName() << "\n";
  return count;
}

} // namespace mullion::clarberg
