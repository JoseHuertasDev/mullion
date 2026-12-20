#pragma once
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

namespace mullion::sparse {

inline bool binary_factor(llvm::Value *value);

struct Condition {
  enum Test { Zero, Nonpositive, Finite, Reference } test;
  llvm::Value *value;

  llvm::Value *
  failed(llvm::IRBuilder<> &ir) const {
    using namespace llvm;
    if (test == Reference) {
      // Accept only finite reference magnitudes >= 1, from the current
      // draw's constants. Excludes NaN, infinity and either signed zero.
      auto bits = ir.CreateAnd(ir.CreateBitCast(value, ir.getInt32Ty()), ir.getInt32(0x7fffffff));
      return ir.CreateOr(ir.CreateICmpULT(bits, ir.getInt32(0x3f800000)), ir.CreateICmpUGE(bits, ir.getInt32(0x7f800000)));
    }
    if (test == Nonpositive) {
      // Positive encodings include +Inf and positive NaNs. The unsigned
      // upper range catches -Inf and negative NaNs. Test the bits so a
      // positive subnormal cannot turn into zero in the comparison.
      auto bits = ir.CreateBitCast(value, ir.getInt32Ty());
      return ir.CreateOr(ir.CreateICmpSGT(bits, ir.getInt32(0)), ir.CreateICmpUGE(bits, ir.getInt32(0xff800000)));
    }
    if (auto vector = dyn_cast<FixedVectorType>(value->getType())) {
      auto bits = ir.CreateBitCast(value, FixedVectorType::get(ir.getInt32Ty(), vector->getNumElements()));
      Value *bad = ir.getFalse();
      for (unsigned j = 0; j < vector->getNumElements(); ++j) {
        auto x = ir.CreateExtractElement(bits, ir.getInt32(j));
        auto mismatch = test == Zero ? ir.CreateICmpNE(x, ir.getInt32(0))
                                     : ir.CreateICmpUGE(ir.CreateAnd(x, ir.getInt32(0x7fffffff)), ir.getInt32(0x7f800000));
        bad = ir.CreateOr(bad, mismatch);
      }
      return bad;
    }
    return ir.CreateICmpNE(ir.CreateBitCast(value, ir.getInt32Ty()), ir.getInt32(0));
  }
};

namespace weights {

using namespace llvm;

inline bool
named(Value *v, StringRef name) {
  auto c = dyn_cast<CallInst>(v);
  return c && c->getCalledFunction() && c->getCalledFunction()->getName() == name;
}

inline Value *
other(Value *v, unsigned opcode, Value *operand) {
  auto i = dyn_cast<BinaryOperator>(v);
  if (!i || i->getOpcode() != opcode)
    return nullptr;
  return i->getOperand(0) == operand ? i->getOperand(1) : i->getOperand(1) == operand ? i->getOperand(0) : nullptr;
}

inline bool
match_zero(Value *v) {
  auto c = dyn_cast<ConstantInt>(v);
  return c && c->isZero();
}

inline Value *
unpack(Value *v) {
  if (auto b = dyn_cast<BitCastInst>(v))
    return b->getOperand(0);
  return v;
}

// Only direct values read from Metal constant storage. Do not base a
// branch on a partially defined vector or a lane with an arbitrary index.
inline bool
scalar_load(Value *v) {
  auto x = dyn_cast<LoadInst>(unpack(v));
  return x && x->isSimple() && x->getPointerAddressSpace() == 2 && x->getType()->isSingleValueType() &&
         (x->getType()->isIntegerTy(32) || x->getType()->isFloatTy());
}

inline bool
is_splat(ShuffleVectorInst *shuffle) {
  return shuffle && shuffle->getShuffleMask().size() == 3 &&
         llvm::all_of(shuffle->getShuffleMask(), [](int lane) { return lane == 0; });
}

inline bool
triple(Value *v) {
  if (v->getType() != FixedVectorType::get(Type::getFloatTy(v->getContext()), 3))
    return false;
  if (auto splat = dyn_cast<ShuffleVectorInst>(v)) {
    auto insert = dyn_cast<InsertElementInst>(unpack(splat->getOperand(0)));
    return is_splat(splat) && insert && match_zero(insert->getOperand(2)) && scalar_load(insert->getOperand(1));
  }
  Value *part = unpack(v);
  unsigned mask = 0;
  for (unsigned j = 0; j < 3; ++j) {
    auto x = dyn_cast<InsertElementInst>(part);
    if (!x || !scalar_load(x->getOperand(1)))
      return false;
    auto lane = dyn_cast<ConstantInt>(x->getOperand(2));
    if (!lane || lane->getZExtValue() >= 3)
      return false;
    mask |= 1u << lane->getZExtValue();
    part = x->getOperand(0);
  }
  return mask == 7;
}

// With the selected binary mask at zero these operations yield zero
// (of either sign) or NaN, including 0 * infinity. Never assume 0*x = 0.
// The latter case is handled only at the outer D3D saturate boundary.
inline Value *
masked_sum(Value *v, unsigned &budget) {
  if (budget == 0)
    return nullptr;
  --budget;
  if (binary_factor(v))
    return v;
  if (auto i = dyn_cast<Instruction>(v)) {
    if (i->getOpcode() == Instruction::FNeg || named(i, "air.fast_fabs.f32"))
      return masked_sum(i->getOperand(0), budget);
    bool fused = named(i, "air.fma.f32");
    if (i->getOpcode() != Instruction::FMul && !fused)
      return nullptr;
    Value *a = i->getOperand(0), *b = i->getOperand(1);
    if (binary_factor(b) || (isa<UnaryOperator>(b) && binary_factor(cast<Instruction>(b)->getOperand(0))))
      std::swap(a, b);
    Value *mask = masked_sum(a, budget);
    if (!mask)
      mask = masked_sum(b, budget);
    if (mask && (!fused || masked_sum(i->getOperand(2), budget) == mask))
      return mask;
  }
  return nullptr;
}

inline bool
masked_threshold(Value *v, SmallVectorImpl<Condition> &conditions) {
  // sat(binary * (bias + abs(masked_sum))) is +0 with the mask off
  // and a nonpositive bias. DXBC sat(NaN) returns 0 (D3D11.3 22.19.1).
  auto mul = dyn_cast<BinaryOperator>(v);
  if (!mul || mul->getOpcode() != Instruction::FMul)
    return false;
  for (unsigned k = 0; k < 2; ++k) {
    auto add = dyn_cast<BinaryOperator>(mul->getOperand(k));
    if (!add || add->getOpcode() != Instruction::FAdd || !binary_factor(mul->getOperand(1 - k)))
      continue;
    for (unsigned side = 0; side < 2; ++side) {
      Value *x = add->getOperand(side);
      if (!named(x, "air.fast_fabs.f32") || isa<UndefValue>(add->getOperand(1 - side)))
        continue;
      unsigned budget = 96;
      if (Value *mask = masked_sum(x, budget)) {
        conditions.push_back({Condition::Zero, mask});
        conditions.push_back({Condition::Nonpositive, add->getOperand(1 - side)});
        return true;
      }
    }
  }
  return false;
}

// The only supported uses of a saturated factor s in [0,1] are s*w and
// fma((+/-s)*rgb, weight, base). Require all the weights to be exactly
// zero and RGB coefficients finite: the product with s cannot overflow
// and both the old and replacement inputs to the FMA have the same sign.
// The alternative is a direct proof of s=0, before looking at its users.
inline bool
collect(CallInst *s, SmallVectorImpl<Condition> &conditions) {
  if (!named(s, "air.fast_saturate.f32") || !s->hasNoSignedZeros() || s->use_empty())
    return false;
  if (masked_threshold(s->getArgOperand(0), conditions))
    return true;
  SmallVector<Condition, 6> local;
  bool color = false;
  for (auto *u : s->users()) {
    if (auto w = other(u, Instruction::FMul, s)) {
      if (!scalar_load(w))
        return false;
      local.push_back({Condition::Zero, w});
      continue;
    }
    auto pack = dyn_cast<InsertElementInst>(u);
    if (!pack || !pack->hasOneUse() || !match_zero(pack->getOperand(2)) || pack->getOperand(1) != s)
      return false;
    auto splat = dyn_cast<ShuffleVectorInst>(*pack->user_begin());
    if (!is_splat(splat) || !splat->hasOneUse() || splat->getOperand(0) != pack)
      return false;
    Instruction *factor = splat;
    if (auto neg = dyn_cast<UnaryOperator>(*factor->user_begin()); neg && neg->getOpcode() == Instruction::FNeg) {
      if (!neg->hasOneUse())
        return false;
      factor = neg;
    }
    auto product = *factor->user_begin();
    auto rgb = other(product, Instruction::FMul, factor);
    if (!rgb || !triple(rgb) || !product->hasOneUse())
      return false;
    auto fma = dyn_cast<CallInst>(*product->user_begin());
    if (!fma || !named(fma, "air.fma.v3f32") || fma->getArgOperand(0) != product || !triple(fma->getArgOperand(1)))
      return false;
    color = true;
    local.push_back({Condition::Finite, rgb});
    local.push_back({Condition::Zero, fma->getArgOperand(1)});
  }
  if (!color)
    return false;
  conditions.append(local.begin(), local.end());
  return true;
}

} // namespace weights
} // namespace mullion::sparse
