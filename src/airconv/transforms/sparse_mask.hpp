#pragma once

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "inactive_filters.hpp"
#include "llvm/Support/raw_ostream.h"
#include <atomic>

namespace mullion::sparse {

// Only an explicit level is allowed. The same AIR operation with a false
// control bit takes implicit derivatives and is deliberately out of scope.
inline bool
explicit_sample(llvm::CallInst *call) {
  auto callee = call->getCalledFunction();
  if (!callee || callee->getName() != "air.sample_texture_2d_array.v4f32" || call->arg_size() != 10)
    return false;
  auto level = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(6));
  return level && level->isOne();
}

// Require an unsigned texture component, possibly replaced with zero by
// null descriptor checks. Evaluate that component once in the prefix.
inline llvm::Value *
mask_source(llvm::Value *value) {
  using namespace llvm;
  auto conv = dyn_cast<CallInst>(value);
  if (!conv || !conv->getCalledFunction() || conv->getCalledFunction()->getName() != "air.convert.f.f32.u.i32")
    return nullptr;
  auto lane = dyn_cast<ExtractElementInst>(conv->getArgOperand(0));
  if (!lane)
    return nullptr;
  auto index = dyn_cast<ConstantInt>(lane->getIndexOperand());
  if (!index || index->getZExtValue() >= 4)
    return nullptr;
  Value *vector = lane->getVectorOperand();
  if (auto s = dyn_cast<SelectInst>(vector)) {
    auto fallback = dyn_cast<Constant>(s->getFalseValue());
    if (!fallback)
      return nullptr;
    auto part = fallback->getAggregateElement(unsigned(index->getZExtValue()));
    if (!part || !part->isNullValue())
      return nullptr;
    vector = s->getTrueValue();
  }
  auto field = dyn_cast<ExtractValueInst>(vector);
  if (!field || field->getNumIndices() != 1 || field->getIndices().front() != 0)
    return nullptr;
  auto read = dyn_cast<CallInst>(field->getAggregateOperand());
  return read && read->getCalledFunction() &&
                 read->getCalledFunction()->getName() == "air.read_texture_2d_array.u.v4i32"
             ? lane : nullptr;
}

inline bool
binary_factor(llvm::Value *value) {
  auto s = llvm::dyn_cast<llvm::SelectInst>(value);
  if (!s || llvm::isa<llvm::UndefValue>(s->getCondition()))
    return false;
  for (auto x : {s->getTrueValue(), s->getFalseValue()}) {
    auto c = llvm::dyn_cast<llvm::ConstantFP>(x);
    if (!c || (!c->isExactlyValue(0.0) && !c->isExactlyValue(1.0)))
      return false;
  }
  return true;
}

inline unsigned
guard(llvm::Function &f, bool masks_enabled = true, bool weights_enabled = false) {
  using namespace llvm;
  if (f.size() != 1 || !f.getParent()->getNamedMetadata("air.fragment"))
    return 0;
  auto &entry = f.getEntryBlock();
  if (!isa<ReturnInst>(entry.getTerminator()) || entry.size() < 96)
    return 0;

  SmallPtrSet<Instruction *, 32> results;
  SmallVector<Value *, 32> masks;
  SmallVector<Condition, 16> checks;
  SmallVector<Instruction *, 256> program;
  for (auto &i : entry) {
    program.push_back(&i);
    if (auto *load = dyn_cast<LoadInst>(&i)) {
      if (!load->isSimple() || load->getPointerAddressSpace() != 2)
        return 0;
    } else if (auto *call = dyn_cast<CallInst>(&i)) {
      auto callee = call->getCalledFunction();
      if (!callee || !call->onlyReadsMemory())
        return 0;
      auto name = callee->getName();
      if (name != "air.sample_texture_2d_array.v4f32" && name != "air.read_texture_2d_array.u.v4i32" &&
          name != "air.get_num_mip_levels_texture_2d_array" && name != "air.get_read_sampler" &&
          !name.startswith("air.fast_") && !name.startswith("air.fma.") && !name.startswith("air.convert.") &&
          !name.startswith("air.dot.") && !name.startswith("air.fmin.") && !name.startswith("air.fmax."))
        return 0;
      if (weights_enabled && weights::collect(call, checks))
        results.insert(call);
    } else if (i.mayReadOrWriteMemory() || i.mayHaveSideEffects()) {
      return 0;
    }
    // A float conversion from unsigned zero yields +0. Multiplication
    // by an exact +0/+1 cannot introduce a NaN, infinity or negative zero.
    if (masks_enabled && i.getOpcode() == Instruction::FMul && i.getType()->isFloatTy()) {
      for (unsigned k = 0; k < 2; ++k) {
        if (!binary_factor(i.getOperand(1 - k)))
          continue;
        if (auto source = mask_source(i.getOperand(k))) {
          results.insert(&i);
          masks.push_back(source);
        }
      }
    }
  }
  if (masks.size() < 4 && checks.empty())
    return 0;

  const unsigned inactive_filters = inactive::extend(program, results, checks);

  // The continuation needs everything except the guarded results. Only
  // move instructions whose transitive users all lead to those results.
  SmallPtrSet<Instruction *, 32> needed, shared, prefix, branch;
  auto include = [](auto &set, Value *v) {
    if (auto i = dyn_cast<Instruction>(v))
      set.insert(i);
  };
  // Keep implicit-derivative samples and every operand in the prefix.
  // Reject the optimization if one depends on a masked result.
  for (auto *i : program)
    if (auto *c = dyn_cast<CallInst>(i))
      if (c->getCalledFunction()->getName() == "air.sample_texture_2d_array.v4f32" && !explicit_sample(c))
        shared.insert(i);
  for (auto *v : masks)
    include(shared, v);
  for (auto &check : checks)
    include(shared, check.value);
  for (auto *i : llvm::reverse(program)) {
    if (!results.contains(i) && !needed.contains(i))
      continue;
    needed.insert(i);
    for (auto &v : i->operands())
      include(needed, v.get());
  }
  unsigned count = 0;
  for (auto *i : llvm::reverse(program)) {
    bool exclusive = needed.contains(i) && !shared.contains(i);
    if (exclusive && !results.contains(i))
      for (User *u : i->users())
        exclusive &= branch.contains(cast<Instruction>(u));
    if (exclusive) {
      branch.insert(i);
      if (auto c = dyn_cast<CallInst>(i))
        count += explicit_sample(c);
    } else if (needed.contains(i) || shared.contains(i)) {
      if (results.contains(i))
        return 0;
      prefix.insert(i);
      for (auto &v : i->operands())
        include(shared, v.get());
    }
  }
  if (count < 8)
    return 0;
  for (auto *i : branch)
    if (results.contains(i))
      for (auto u : i->users())
        if (branch.contains(cast<Instruction>(u)))
          return 0;

  auto &ctx = f.getContext();
  auto then = BasicBlock::Create(ctx, "mask.active", &f);
  auto join = BasicBlock::Create(ctx, "mask.done", &f);
  for (auto *i : program)
    if (!prefix.contains(i)) {
      auto target = branch.contains(i) ? then : join;
      i->moveBefore(*target, target->end());
    }

  IRBuilder<> ir(&entry);
  Value *bits = ir.getInt32(0);
  for (unsigned j = 0; j < masks.size(); ++j)
    bits = ir.CreateOr(bits, masks[j]);
  auto nonzero = ir.CreateICmpNE(bits, ir.getInt32(0));
  for (auto &check : checks)
    nonzero = ir.CreateOr(nonzero, check.failed(ir));
  // Vote once for the whole neighborhood, maintaining a uniform branch
  // around the convergent samples. All implicit derivatives precede it.
  auto vote = f.getParent()->getOrInsertFunction(
      "air.simd_any", FunctionType::get(ir.getInt1Ty(), {ir.getInt1Ty()}, false),
      AttributeList::get(ctx, {{~0U, Attribute::get(ctx, Attribute::Convergent)},
                               {~0U, Attribute::get(ctx, Attribute::NoUnwind)},
                               {~0U, Attribute::get(ctx, Attribute::WillReturn)}}));
  ir.CreateCondBr(ir.CreateCall(vote, {nonzero}), then, join);
  BranchInst::Create(join, then);
  ir.SetInsertPoint(join, join->begin());
  for (auto *i : program) {
    if (!results.contains(i))
      continue;
    auto phi = ir.CreatePHI(i->getType(), 2);
    i->replaceAllUsesWith(phi);
    phi->addIncoming(Constant::getNullValue(i->getType()), &entry);
    phi->addIncoming(i, then);
  }
  if (inactive_filters) {
    static std::atomic<unsigned> reports{0};
    if (reports.fetch_add(1, std::memory_order_relaxed) < 8)
      llvm::errs() << "mullion: inactive tile signature guards " << inactive_filters
                   << " complete filters across " << masks.size() << " taps in " << f.getName() << "\n";
  }
  return count;
}

} // namespace mullion::sparse
