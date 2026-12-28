#pragma once
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/ADT/STLExtras.h"

namespace mullion::uniform_cases {
using namespace llvm;

// A fixed path through the root argument buffer and constant buffers only.
inline bool
uniform(Value *v, unsigned budget = 8) {
  if (!budget)
    return false;
  if (auto a = dyn_cast<Argument>(v))
    return a->getType()->isPointerTy() && a->getType()->getPointerAddressSpace() == 2;
  if (auto x = dyn_cast<LoadInst>(v))
    return x->isSimple() && x->getPointerAddressSpace() == 2 && uniform(x->getPointerOperand(), budget - 1);
  if (auto x = dyn_cast<GetElementPtrInst>(v))
    return x->hasAllConstantIndices() && uniform(x->getPointerOperand(), budget - 1);
  if (auto x = dyn_cast<BitCastInst>(v))
    return uniform(x->getOperand(0), budget - 1);
  return false;
}

inline bool
arithmetic(Instruction &i) {
  if (auto c = dyn_cast<CallInst>(&i)) {
    if (!c->getCalledFunction() || !c->onlyReadsMemory() || c->isConvergent())
      return false;
    StringRef n = c->getCalledFunction()->getName();
    return n.starts_with("air.fast_fabs.") || n.starts_with("air.fast_fmin.") ||
           n.starts_with("air.fast_fmax.") || n.starts_with("air.fma.");
  }
  return !isa<PHINode>(i) && !isa<AllocaInst>(i) && !i.mayReadOrWriteMemory() && !i.mayHaveSideEffects();
}

// Recognize a series of equality tests of one uniform float, each with
// an edge to a common join. Only finite, normal, nonzero tags allow a
// bitwise comparison: zeros, denormals and NaNs retain the default edge.
inline unsigned
convert(Function &f) {
  if (f.size() < 10 || f.size() > 34 || !f.getParent()->getNamedMetadata("air.fragment"))
    return 0;
  BasicBlock *entry = &f.getEntryBlock(), *join = nullptr, *at = entry;
  Value *key = nullptr;
  SmallVector<BasicBlock *, 18> chain;
  SmallVector<FCmpInst *, 18> tests;
  SmallVector<ConstantFP *, 18> tags;
  SmallPtrSet<ConstantFP *, 32> seen;
  unsigned cost = 0;
  for (unsigned j = 0; j < f.size() - 1; ++j) {
    if (j) {
      if (at == join || at->hasAddressTaken() || at->getSinglePredecessor() != chain.back())
        return 0;
      for (auto &i : *at)
        if (!arithmetic(i) || ++cost > 512)
          return 0;
    }
    chain.push_back(at);
    if (auto ubr = dyn_cast<UncondBrInst>(at->getTerminator())) {
      if (j != f.size() - 2 || ubr->getSuccessor() != join)
        return 0;
      break;
    }
    auto br = dyn_cast<CondBrInst>(at->getTerminator());
    if (!br)
      return 0;
    auto test = dyn_cast<FCmpInst>(br->getCondition());
    if (!test || test->getParent() != at ||
        (test->getPredicate() != CmpInst::FCMP_OEQ && test->getPredicate() != CmpInst::FCMP_UNE))
      return 0;
    unsigned miss = test->getPredicate() == CmpInst::FCMP_OEQ;
    if (!j) {
      key = test->getOperand(0);
      join = br->getSuccessor(1 - miss);
      if (!key->getType()->isFloatTy() || !uniform(key) || !isa<ReturnInst>(join->getTerminator()) || join->phis().empty())
        return 0;
    }
    auto c = dyn_cast<ConstantFP>(test->getOperand(1));
    if (test->getOperand(0) != key || br->getSuccessor(1 - miss) != join ||
        !c || !c->getValueAPF().isNormal() || !seen.insert(c).second)
      return 0;
    tags.push_back(c);
    tests.push_back(test);
    at = br->getSuccessor(miss);
  }
  if (tests.size() + 1 != chain.size() || cost < 96)
    return 0;
  for (auto &i : *join)
    if (!isa<PHINode>(i))
      for (auto &v : i.operands())
        if (auto op = dyn_cast<Instruction>(v); op && op->getParent() != entry && op->getParent() != join)
          return 0;

  // Each case keeps only its required expressions. Constant-fold the
  // preceding tests on that path, preserving the order of every FP op.
  auto &ctx = f.getContext();
  const auto &dl = f.getParent()->getDataLayout();
  SmallVector<BasicBlock *, 18> cases;
  for (unsigned j = 0; j < chain.size(); ++j) {
    auto bb = BasicBlock::Create(ctx, "mode", &f, join);
    cases.push_back(bb);
    DenseMap<Value *, Value *> map;
    for (unsigned k = 0; k <= j && k < tests.size(); ++k)
      map[tests[k]] = ConstantInt::getBool(ctx, (k == j) == (tests[k]->getPredicate() == CmpInst::FCMP_OEQ));
    if (j < tags.size())
      map[key] = tags[j];
    for (unsigned k = 1; k <= j; ++k) {
      for (auto &i : *chain[k]) {
        if (i.isTerminator() || map.count(&i))
          continue;
        auto clone = i.clone();
        for (Use &u : clone->operands())
          if (auto next = map.lookup(u.get()))
            u.set(next);
        Value *folded = ConstantFoldInstruction(clone, dl);
        if (auto sel = dyn_cast<SelectInst>(clone)) {
          if (auto c = dyn_cast<Constant>(sel->getCondition())) {
            if (c->isNullValue())
              folded = sel->getFalseValue();
            if (c->isAllOnesValue())
              folded = sel->getTrueValue();
          }
        }
        if (folded) {
          map[&i] = folded;
          clone->deleteValue();
        } else {
          clone->insertInto(bb, bb->end());
          map[&i] = clone;
        }
      }
    }
    UncondBrInst::Create(join, bb);
    for (auto &phi : join->phis()) {
      auto v = phi.getIncomingValueForBlock(chain[j]);
      phi.addIncoming(map.lookup(v) ? map.lookup(v) : v, bb);
    }
    for (Instruction *i = bb->getTerminator(), *prev; i; i = prev) {
      prev = i->getPrevNode();
      if (i->use_empty() && !i->isTerminator())
        i->eraseFromParent();
    }
  }
  IRBuilder<> ir(entry->getTerminator());
  // The first case was already a single comparison in the original.
  auto rest = BasicBlock::Create(ctx, "dispatch", &f, cases.front());
  if (tests[0]->getPredicate() == CmpInst::FCMP_OEQ)
    ir.CreateCondBr(tests[0], cases.front(), rest);
  else
    ir.CreateCondBr(tests[0], rest, cases.front());
  ir.SetInsertPoint(rest);
  auto bits = ir.CreateBitCast(key, ir.getInt32Ty());
  auto table = ir.CreateSwitch(bits, cases.back(), tags.size() - 1);
  for (unsigned j = 1; j < tags.size(); ++j)
    table->addCase(ir.getInt32(tags[j]->getValueAPF().bitcastToAPInt().getZExtValue()), cases[j]);
  entry->getTerminator()->eraseFromParent();
  for (auto &phi : join->phis())
    for (auto bb : chain)
      phi.removeIncomingValue(bb, false);
  for (auto bb : drop_begin(chain))
    bb->dropAllReferences();
  for (auto bb : drop_begin(chain))
    bb->eraseFromParent();
  return tags.size();
}

} // namespace mullion::uniform_cases
