#pragma once
#include "masked_weights.hpp"
#include "llvm/ADT/SmallPtrSet.h"

namespace mullion::sparse::inactive {

using namespace llvm;

// InstCombine may turn a bitcast of a packed integer select into a
// floating select. Require exact +0/+1 bits on both arms either way.
// Negative zero and exceptional values cannot pass this proof.
inline bool
packed_binary(Value *v) {
  auto lane = dyn_cast<ExtractElementInst>(v);
  if (!lane || !v->getType()->isFloatTy())
    return false;
  auto index = dyn_cast<ConstantInt>(lane->getIndexOperand());
  auto packed = dyn_cast<BitCastInst>(lane->getVectorOperand());
  auto sel = dyn_cast<SelectInst>(packed ? packed->getOperand(0) : lane->getVectorOperand());
  auto type = sel ? dyn_cast<FixedVectorType>(sel->getType()) : nullptr;
  if (!type || !index || index->getValue().uge(type->getNumElements()) || isa<UndefValue>(sel->getCondition()))
    return false;
  if (packed ? !type->getElementType()->isIntegerTy(32) : !type->getElementType()->isFloatTy())
    return false;
  for (auto arm : {sel->getTrueValue(), sel->getFalseValue()}) {
    auto constant = dyn_cast<Constant>(arm);
    auto element = constant ? constant->getAggregateElement(unsigned(index->getZExtValue())) : nullptr;
    uint64_t bits;
    if (auto fp = dyn_cast_or_null<ConstantFP>(element))
      bits = fp->getValueAPF().bitcastToAPInt().getZExtValue();
    else if (auto word = dyn_cast_or_null<ConstantInt>(element))
      bits = word->getZExtValue();
    else
      return false;
    if (bits != 0 && bits != 0x3f800000u)
      return false;
  }
  return true;
}

// Match abs(zero - reference) > epsilon, with a generous gap so that
// subnormals and signed zero cannot change the comparison. Every actual
// reference must also pass the per-invocation bit check below.
inline Value *
reference(Value *v, const SmallPtrSetImpl<Value *> &zeros) {
  auto cmp = dyn_cast<FCmpInst>(v);
  if (!cmp || cmp->getPredicate() != FCmpInst::FCMP_OGT || !weights::named(cmp->getOperand(0), "air.fast_fabs.f32"))
    return nullptr;
  auto limit = dyn_cast<ConstantFP>(cmp->getOperand(1));
  if (!limit || !limit->getType()->isFloatTy() || limit->getValueAPF().bitcastToAPInt().getZExtValue() > 0x3f000000u)
    return nullptr;
  auto delta = dyn_cast<BinaryOperator>(cast<CallInst>(cmp->getOperand(0))->getArgOperand(0));
  if (!delta || delta->getOpcode() != Instruction::FSub || !zeros.contains(delta->getOperand(0)) ||
      !weights::scalar_load(delta->getOperand(1)))
    return nullptr;
  return delta->getOperand(1);
}

// Full RGB zero when the scalar predicate is true:
// select(splat(sext(predicate) == 0), tint, 0).
inline Value *
disabled_by(SelectInst *sel) {
  auto fallback = dyn_cast<Constant>(sel->getFalseValue());
  if (!fallback || !fallback->isNullValue())
    return nullptr;
  if (sel->getCondition()->getType()->isIntegerTy(1))
    return nullptr;
  auto splat = dyn_cast<ShuffleVectorInst>(sel->getCondition());
  if (!weights::is_splat(splat))
    return nullptr;
  auto eq = dyn_cast<ICmpInst>(splat->getOperand(0));
  if (!eq || eq->getPredicate() != ICmpInst::ICMP_EQ)
    return nullptr;
  auto zero = dyn_cast<Constant>(eq->getOperand(1));
  auto insert = dyn_cast<InsertElementInst>(eq->getOperand(0));
  if (!zero || !zero->isNullValue() || !insert || !weights::match_zero(insert->getOperand(2)))
    return nullptr;
  auto sign = dyn_cast<SExtInst>(insert->getOperand(1));
  return sign && sign->getSrcTy()->isIntegerTy(1) ? sign->getOperand(0) : nullptr;
}

// Rendering Elimination (Anglada et al., HPCA 2019), adapted to a
// shader-visible SIMD neighborhood. Its signature is exact membership
// in the empty class: OR of every unsigned tap, plus reference checks.
// No previous-frame data, probabilistic matches or skipped target writes.
// Cut at whole filter outputs instead of blending 24+ per-tap phis.
// Implicit samples remain in the entry block for derivative safety.
inline unsigned
extend(ArrayRef<Instruction *> program, SmallPtrSetImpl<Instruction *> &results,
       SmallVectorImpl<Condition> &checks) {
  if (results.size() < 8 || !checks.empty())
    return 0;
  SmallPtrSet<Value *, 32> zeros;
  for (auto root : results)
    zeros.insert(root);
  SmallVector<SelectInst *, 8> outputs;
  SmallVector<Value *, 8> refs;
  for (auto i : program) {
    if (i->getOpcode() == Instruction::FMul && i->getType()->isFloatTy()) {
      for (unsigned k = 0; k < 2; ++k)
        if (zeros.contains(i->getOperand(k)) &&
            (binary_factor(i->getOperand(1 - k)) || packed_binary(i->getOperand(1 - k))))
          zeros.insert(i);
    } else if (weights::named(i, "air.fast_fmax.f32") && zeros.contains(i->getOperand(0)) &&
               zeros.contains(i->getOperand(1))) {
      zeros.insert(i);
    } else if (auto sel = dyn_cast<SelectInst>(i)) {
      if (auto predicate = disabled_by(sel))
        if (auto id = reference(predicate, zeros)) {
          outputs.push_back(sel);
          refs.push_back(id);
        }
    }
  }
  if (outputs.size() < 2 || outputs.size() > 8)
    return 0;

  // Only widen if the new cut subsumes every previous one and there is
  // no escaping use. Otherwise retain the old per-tap optimization.
  SmallPtrSet<Instruction *, 32> closed;
  closed.insert(outputs.begin(), outputs.end());
  for (auto *i : reverse(program))
    if (!i->use_empty() && all_of(i->users(), [&](User *user) { return closed.contains(cast<Instruction>(user)); }))
      closed.insert(i);
  if (!all_of(results, [&](Instruction *root) { return closed.contains(root); }))
    return 0;
  results.clear();
  results.insert(outputs.begin(), outputs.end());
  for (auto id : refs)
    checks.push_back({Condition::Reference, id});
  return outputs.size();
}

} // namespace mullion::sparse::inactive
