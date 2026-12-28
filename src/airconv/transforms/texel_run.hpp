#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Utils/Local.h"

namespace mullion::texel {
namespace detail {
using namespace llvm;

struct Read {
  CallInst *call;
  Value *index;
  Value *first;
  Value *length;
};

// Restrict this to ordinary, typed, read-only buffer loads. Keep the original
// coordinate, including wrapping arithmetic, unless the very same comparison
// used by the translator proved the lane inside its view.
inline bool match(CallInst *call, Read &out) {
  auto fn = call->getCalledFunction();
  if (!fn || fn->getName() != "air.read_texture_buffer_1d.v4f32" || call->arg_size() != 4 ||
      !call->onlyReadsMemory() || !call->doesNotThrow() || !call->hasFnAttr(Attribute::WillReturn))
    return false;
  auto kind = dyn_cast<ConstantInt>(call->getArgOperand(3));
  auto select = dyn_cast<SelectInst>(call->getArgOperand(2));
  if (!kind || !kind->equalsInt(1) || !select || !select->getType()->isIntegerTy(32))
    return false;
  auto invalid = dyn_cast<ConstantInt>(select->getFalseValue());
  auto cmp = dyn_cast<ICmpInst>(select->getCondition());
  auto absolute = dyn_cast<BinaryOperator>(select->getTrueValue());
  if (!invalid || !invalid->isMinusOne() || !cmp || cmp->getPredicate() != CmpInst::ICMP_ULT ||
      !absolute || absolute->getOpcode() != Instruction::Add)
    return false;
  auto index = cmp->getOperand(0);
  auto first = absolute->getOperand(0);
  if (first == index)
    first = absolute->getOperand(1);
  else if (absolute->getOperand(1) != index)
    return false;
  for (auto user : call->users()) {
    auto extract = dyn_cast<ExtractValueInst>(user);
    if (!extract || extract->getNumIndices() != 1 || extract->getIndices()[0] != 0)
      return false;
  }
  out = {call, index, first, cmp->getOperand(1)};
  return true;
}

// Accept only an actual four-lane index imported from a vertex stream. Check
// the input of the branch before creating it, including explicit poison lanes.
inline bool packed(Value *v, unsigned depth = 0) {
  if (depth > 5 || v->getType() != FixedVectorType::get(Type::getInt32Ty(v->getContext()), 4))
    return false;
  if (isa<ConstantAggregateZero>(v))
    return true;
  if (auto zext = dyn_cast<ZExtInst>(v)) {
    auto load = dyn_cast<LoadInst>(zext->getOperand(0));
    return load && load->isSimple() && load->getPointerAddressSpace() == 1 &&
           load->getType() == FixedVectorType::get(Type::getInt8Ty(v->getContext()), 4);
  }
  if (auto select = dyn_cast<SelectInst>(v))
    return packed(select->getTrueValue(), depth + 1) && packed(select->getFalseValue(), depth + 1);
  if (auto phi = dyn_cast<PHINode>(v)) {
    if (!phi->getNumIncomingValues() || phi->getNumIncomingValues() > 2)
      return false;
    for (auto &value : phi->incoming_values())
      if (!packed(value.get(), depth + 1))
        return false;
    return true;
  }
  return false;
}

inline bool component(Value *v, unsigned lane, unsigned expected) {
  auto constant = dyn_cast<Constant>(v);
  auto part = constant ? dyn_cast_or_null<ConstantInt>(constant->getAggregateElement(lane)) : nullptr;
  return part && part->equalsInt(expected);
}

// Decode only the selected element, because the other lanes of LLVM's
// multiply can be poison. An equivalent triplet has the same ordered
// expressions 3*index[k]+{0,1,2}, comparison limit, view offset and sampler.
inline Value *source(Value *index, unsigned k, unsigned row) {
  auto extract = dyn_cast<ExtractElementInst>(index);
  if (!extract)
    return nullptr;
  auto number = dyn_cast<ConstantInt>(extract->getIndexOperand());
  if (!number || number->getValue().uge(4))
    return nullptr;
  unsigned lane = number->getZExtValue();
  Value *v = extract->getVectorOperand();
  auto four = FixedVectorType::get(Type::getInt32Ty(index->getContext()), 4);
  if (v->getType() != four)
    return nullptr;
  if (row) {
    auto add = dyn_cast<BinaryOperator>(v);
    if (!add || add->getOpcode() != Instruction::Add || !component(add->getOperand(1), lane, row))
      return nullptr;
    auto shuffle = dyn_cast<ShuffleVectorInst>(add->getOperand(0));
    if (!shuffle || shuffle->getOperand(0)->getType() != four || shuffle->getMaskValue(lane) != int(k))
      return nullptr;
    v = shuffle->getOperand(0);
  } else if (lane != k) {
    return nullptr;
  }
  auto mul = dyn_cast<BinaryOperator>(v);
  if (!mul || mul->getOpcode() != Instruction::Mul || !component(mul->getOperand(1), k, 3))
    return nullptr;
  return mul->getOperand(0);
}

struct Run {
  BasicBlock *block;
  Value *indices;
  CallInst *calls[12];
};

inline bool analyze(BasicBlock &bb, Run &run) {
  auto prior = bb.getSinglePredecessor();
  auto join = bb.getSingleSuccessor();
  if (!prior || !join || prior == join || bb.size() > 224 || !isa<CondBrInst, UncondBrInst>(bb.getTerminator()))
    return false;
  Read first{};
  unsigned n = 0;
  run.block = &bb;
  for (auto &inst : bb) {
    if (isa<PHINode>(inst) || isa<LoadInst>(inst) || isa<AllocaInst>(inst) || inst.mayHaveSideEffects())
      return false;
    auto call = dyn_cast<CallInst>(&inst);
    if (!call)
      continue;
    Read read{};
    if (n >= 12 || !match(call, read))
      return false;
    auto ids = source(read.index, n / 3, n % 3);
    if (!n) {
      if (!ids || !packed(ids))
        return false;
      run.indices = ids;
      first = read;
    }
    if (ids != run.indices || read.length != first.length || read.first != first.first ||
        call->getArgOperand(0) != first.call->getArgOperand(0) ||
        call->getArgOperand(1) != first.call->getArgOperand(1))
      return false;
    run.calls[n++] = call;
  }
  if (n != 12)
    return false;
  // Only the optional extra quartet, where repeated indices are common.
  // Avoid inserting a branch before the primary blend or around small reads.
  unsigned previous = 0;
  for (auto &inst : *prior)
    if (auto call = dyn_cast<CallInst>(&inst); call && call->getCalledFunction() == first.call->getCalledFunction() &&
        call->getArgOperand(0) == first.call->getArgOperand(0))
      ++previous;
  if (previous < 12)
    return false;
  for (auto &inst : bb)
    for (auto &u : inst.uses()) {
      auto user = dyn_cast<Instruction>(u.getUser());
      if (!user)
        return false;
      if (user->getParent() != &bb) {
        auto phi = dyn_cast<PHINode>(user);
        if (!phi || phi->getParent() != join || phi->getIncomingBlock(u) != &bb)
          return false;
      }
    }
  return true;
}

inline void rewrite(Run &run) {
  auto start = run.block;
  auto fn = start->getParent();
  auto join = start->getSingleSuccessor();
  // Keep the first three loads and all their original bound/null checks.
  // Specialize the rest of this straight line on exact index equality. Clone
  // the arithmetic unchanged, including zero weights, NaNs, and -0.
  auto slow = start->splitBasicBlock(run.calls[3], "texel.distinct");
  ValueToValueMapTy map;
  auto fast = CloneBasicBlock(slow, map, ".shared", fn);
  for (unsigned n = 3; n < 12; ++n) {
    auto copy = cast<Instruction>(map[run.calls[n]]);
    map[run.calls[n]] = run.calls[n % 3];
    copy->eraseFromParent();
  }
  for (auto &inst : *fast)
    RemapInstruction(&inst, map, RF_IgnoreMissingLocals);
  for (auto &phi : join->phis()) {
    auto value = phi.getIncomingValueForBlock(slow);
    auto replacement = map.lookup(value);
    phi.addIncoming(replacement ? static_cast<Value *>(replacement) : value, fast);
  }
  start->getTerminator()->eraseFromParent();
  IRBuilder<> b(start);
  auto first = b.CreateExtractElement(run.indices, uint64_t(0));
  Value *same = b.CreateICmpEQ(first, b.CreateExtractElement(run.indices, 1));
  for (unsigned n = 2; n < 4; ++n)
    same = b.CreateAnd(same, b.CreateICmpEQ(first, b.CreateExtractElement(run.indices, n)));
  b.CreateCondBr(same, fast, slow);
  // Strip only unused coordinate calculations from the new straight line.
  for (auto it = fast->rbegin(); it != fast->rend();) {
    Instruction &inst = *it++;
    if (isInstructionTriviallyDead(&inst))
      inst.eraseFromParent();
  }
}
} // namespace detail

inline unsigned reuse(llvm::Module &m) {
  using namespace llvm;
  auto vert = m.getNamedMetadata("air.vertex");
  if (!vert || vert->getNumOperands() != 1)
    return 0;
  auto fn = dyn_cast<Function>(cast<ValueAsMetadata>(vert->getOperand(0)->getOperand(0))->getValue());
  if (!fn || fn->size() > 256)
    return 0;
  SmallVector<detail::Run, 4> runs;
  for (auto &bb : *fn) {
    for (auto &inst : bb) {
      if (auto call = dyn_cast<CallInst>(&inst)) {
        auto target = call->getCalledFunction();
        if (!target || !target->getName().starts_with("air.") || !call->onlyReadsMemory() ||
            !call->doesNotThrow() || !call->hasFnAttr(Attribute::WillReturn) ||
            target->getName().contains("atomic") || target->getName().contains("barrier"))
          return 0;
      } else if (inst.mayHaveSideEffects() || (isa<LoadInst>(inst) && !cast<LoadInst>(inst).isSimple()))
        return 0;
    }
    detail::Run run{};
    if (detail::analyze(bb, run))
      runs.push_back(run);
  }
  if (runs.empty() || runs.size() > 4)
    return 0;
  for (auto &run : runs)
    detail::rewrite(run);
  return verifyModule(m, &errs()) ? 0 : runs.size();
}
} // namespace mullion::texel
