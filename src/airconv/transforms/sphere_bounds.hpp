#pragma once

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"

namespace mullion::spheres {
using namespace llvm;

inline bool named(Value *v, StringRef name) {
  auto c = dyn_cast<CallInst>(v);
  return c && c->getCalledFunction() && c->getCalledFunction()->getName() == name;
}

// Uniform for a fixed value of the induction variable. A load is only
// considered here after all writable or coherently accessed buffers are ruled out.
inline bool uniform(Value *v, PHINode *index, SmallPtrSetImpl<Value *> &seen) {
  if (isa<Constant>(v))
    return true;
  if (isa<Argument>(v))
    return v->getType()->isPointerTy() && v->getType()->getPointerAddressSpace() == 2;
  if (v == index)
    return true;
  auto i = dyn_cast<Instruction>(v);
  if (!i || isa<PHINode>(i) || isa<CallInst>(i) || isa<FreezeInst>(i))
    return false;
  if (!seen.insert(v).second)
    return true;
  for (auto &op : i->operands())
    if (!uniform(op.get(), index, seen))
      return false;
  return true;
}

// A group with a single Z slice supplies its own depth bin. Only trust the
// declared shape for a direct grid position, never for a transformed index,
// e.g. an indirect dispatch offset or an arbitrary coordinate from a buffer.
inline bool gridPosition(Module &m, Function *f, Value *v) {
  auto arg = dyn_cast<Argument>(v);
  auto kernel = m.getNamedMetadata("air.kernel");
  if (!arg || arg->getParent() != f || !kernel || kernel->getNumOperands() != 1)
    return false;
  auto entry = kernel->getOperand(0);
  if (entry->getNumOperands() < 3)
    return false;
  auto fn = dyn_cast_or_null<ValueAsMetadata>(entry->getOperand(0));
  auto inputs = dyn_cast_or_null<MDNode>(entry->getOperand(2));
  if (!fn || fn->getValue() != f || !inputs)
    return false;
  for (auto &op : inputs->operands()) {
    auto node = dyn_cast_or_null<MDNode>(op.get());
    if (!node || node->getNumOperands() < 2)
      continue;
    auto id = mdconst::dyn_extract_or_null<ConstantInt>(node->getOperand(0));
    auto kind = dyn_cast_or_null<MDString>(node->getOperand(1));
    if (id && id->equalsInt(arg->getArgNo()) && kind && kind->getString() == "air.thread_position_in_grid")
      return true;
  }
  return false;
}

inline bool prune(Module &m, unsigned axes = 2, const uint32_t *groupSize = nullptr, bool *clustered = nullptr) {
  auto f = m.getFunction("cs_main");
  if (!f || f->empty() || f->arg_empty() || f->size() > 256 || !axes || axes > 3)
    return false;
  // Find a side-effect free distance test whose true edge is a plain
  // increment/continue. The rest of the loop and its first exit stay intact.
  DominatorTree dt(*f);
  BasicBlock *body = nullptr;
  CallInst *fma = nullptr;
  Value *radius = nullptr;
  unsigned writes = 0;
  for (auto &bb : *f) {
    for (auto &i : bb) {
      if (auto load = dyn_cast<LoadInst>(&i)) {
        if (!load->isSimple())
          return false;
      } else if (auto call = dyn_cast<CallInst>(&i)) {
        if (!call->getCalledFunction() || !call->getCalledFunction()->isDeclaration())
          return false;
        StringRef n = call->getCalledFunction()->getName();
        if (n == "air.write_texture_3d.v4f32") {
          ++writes;
        } else if (!n.startswith("air.") || n.contains("atomic") || n.contains("barrier") ||
                   n.contains("write") || n.contains("simd") || n.contains("threadgroup"))
          return false;
      } else if (i.mayHaveSideEffects())
        return false;
    }
    auto br = dyn_cast<BranchInst>(bb.getTerminator());
    auto cmp = br && br->isConditional() ? dyn_cast<FCmpInst>(br->getCondition()) : nullptr;
    if (!cmp || cmp->getPredicate() != FCmpInst::FCMP_OLT ||
        !named(cmp->getOperand(1), "air.dot.v3f32"))
      continue;
    auto square = dyn_cast<BinaryOperator>(cmp->getOperand(0));
    auto dot = cast<CallInst>(cmp->getOperand(1));
    if (!square || square->getOpcode() != Instruction::FMul || square->getOperand(0) != square->getOperand(1) ||
        dot->getArgOperand(0) != dot->getArgOperand(1) || !named(dot->getArgOperand(0), "air.fma.v3f32"))
      continue;
    if (body)
      return false;
    body = &bb;
    fma = cast<CallInst>(dot->getArgOperand(0));
    radius = square->getOperand(0);
  }
  if (!body || writes != 1 || !body->getSinglePredecessor() || fma->getParent() != body ||
      !radius->getType()->isFloatTy())
    return false;
  auto skip = cast<BranchInst>(body->getTerminator())->getSuccessor(0);
  auto head = body->getSinglePredecessor();
  if (skip->size() != 2 || skip->getSinglePredecessor() != body || skip->getSingleSuccessor() != head)
    return false;
  // Every original iteration must reach the header again. An early return
  // could make a speculative load read past the actually used entries.
  PostDominatorTree post(*f);
  if (!post.dominates(head, body))
    return false;
  auto br = dyn_cast<BranchInst>(head->getTerminator());
  auto cond = br && br->isConditional() ? dyn_cast<ICmpInst>(br->getCondition()) : nullptr;
  if (!cond || cond->getPredicate() != ICmpInst::ICMP_ULT || br->getSuccessor(0) != body || head->size() != 3)
    return false;
  auto i = dyn_cast<PHINode>(cond->getOperand(0));
  auto count = cond->getOperand(1);
  if (!i || !i->getType()->isIntegerTy(32) || i->getNumIncomingValues() != 2 || i->getParent() != head)
    return false;
  auto increment = [&](Value *v) {
    auto add = dyn_cast<BinaryOperator>(v);
    return add && add->getOpcode() == Instruction::Add && add->getOperand(0) == i &&
           add->getOperand(1) == ConstantInt::get(i->getType(), 1);
  };
  int skipped = i->getBasicBlockIndex(skip);
  if (skipped < 0 || !increment(i->getIncomingValue(skipped)))
    return false;
  auto outer = i->getIncomingBlock(1 - skipped);
  auto phi = dyn_cast<PHINode>(i->getIncomingValue(1 - skipped));
  if (!phi || phi->getParent() != outer || phi->getNumIncomingValues() != 2 || outer->getSingleSuccessor() != head)
    return false;
  int initial = phi->getIncomingValue(0) == ConstantInt::get(i->getType(), 0) ? 0 : 1;
  if (phi->getIncomingValue(initial) != ConstantInt::get(i->getType(), 0) ||
      !increment(phi->getIncomingValue(1 - initial)))
    return false;
  auto pre = phi->getIncomingBlock(initial);
  if (pre->getSingleSuccessor() != outer || !dt.dominates(pre, outer))
    return false;
  for (auto &ins : *outer)
    if (!isa<PHINode>(ins) && !isa<BranchInst>(ins))
      return false;
  SmallPtrSet<Value *, 32> seen;
  auto pos = fma->getArgOperand(0);
  auto scale = fma->getArgOperand(1);
  auto neg = fma->getArgOperand(2);
  auto coords = dyn_cast<BinaryOperator>(pos);
  if (!coords || coords->getOpcode() != Instruction::FAdd ||
      !named(coords->getOperand(0), "air.convert.f.v3f32.u.v3i32") ||
      !isa<Constant>(coords->getOperand(1)) || !dt.dominates(coords, pre->getTerminator()) ||
      !dt.dominates(scale, pre->getTerminator()) || !dt.dominates(count, pre->getTerminator()) ||
      !uniform(count, nullptr, seen) || !uniform(scale, nullptr, seen) ||
      !uniform(radius, i, seen) || !uniform(neg, i, seen))
    return false;
  auto offset = cast<Constant>(coords->getOperand(1));
  if (!offset->getSplatValue() || offset->getSplatValue() != ConstantFP::get(offset->getType()->getScalarType(), 0.5))
    return false;
  for (auto &bb : *f)
    if (dt.dominates(body, &bb))
      for (auto &inst : bb)
        if (named(&inst, "air.write_texture_3d.v4f32"))
          return false;
  for (auto &ins : *body) {
    if (isa<PHINode>(ins))
      return false;
    if (isa<CallInst>(ins) && !named(&ins, "air.fma.v3f32") && !named(&ins, "air.dot.v3f32"))
      return false;
    for (auto &operand : ins.operands()) {
      auto input = dyn_cast<Instruction>(operand.get());
      if (input && input != i && input->getParent() != body && !dt.dominates(input, pre->getTerminator()))
        return false;
    }
  }
  // The induction variable may not escape through the loop exit or be
  // observed by the caller. Only the body, its latch and the condition use it.
  SmallVector<Use *, 8> users;
  for (auto &u : i->uses()) {
    auto use = dyn_cast<Instruction>(u.getUser());
    if (!use || (use != cond && !dt.dominates(body, use->getParent())))
      return false;
    users.push_back(&u);
  }

  auto &ctx = m.getContext();
  auto test = BasicBlock::Create(ctx, "sphere.ranges", f, outer);
  auto join = BasicBlock::Create(ctx, "sphere.candidates", f, outer);
  pre->getTerminator()->eraseFromParent();
  IRBuilder<> b(pre);
  b.CreateCondBr(b.CreateIsNotNull(count), test, join);
  b.SetInsertPoint(test);
  auto simd = [&](StringRef n, Value *x) {
    auto sig = FunctionType::get(x->getType(), {x->getType()}, false);
    auto attr = AttributeList::get(ctx, {{~0U, Attribute::get(ctx, Attribute::Convergent)},
                                        {~0U, Attribute::get(ctx, Attribute::NoUnwind)},
                                        {~0U, Attribute::get(ctx, Attribute::WillReturn)}});
    return b.CreateCall(m.getOrInsertFunction(n, sig, attr), {x});
  };
  // Give each active lane one object to check for the entire SIMD group.
  // Lanes outside the original loop's domain inspect element zero only.
  auto lane = simd("air.simd_prefix_exclusive_sum.u.i32", b.getInt32(1));
  auto valid = b.CreateAnd(b.CreateICmpULT(lane, count), b.CreateICmpULT(lane, b.getInt32(32)));
  DenseMap<Value *, Value *> map;
  map[i] = b.CreateSelect(valid, lane, b.getInt32(0));
  auto mapped = [&](Value *v) { auto copy = map.lookup(v); return copy ? copy : v; };
  for (auto &ins : *body) {
    if (ins.isTerminator() || &ins == fma || named(&ins, "air.dot.v3f32") || isa<FCmpInst>(ins))
      continue;
    auto copy = ins.clone();
    for (unsigned k = 0; k < copy->getNumOperands(); ++k)
      copy->setOperand(k, mapped(copy->getOperand(k)));
    map[&ins] = b.Insert(copy);
  }
  auto u32 = b.getInt32Ty();
  auto f32 = b.getFloatTy();
  auto bits = [&](Value *x) { return b.CreateBitCast(x, u32); };
  auto absBits = [&](Value *x) { return b.CreateAnd(bits(x), b.getInt32(0x7fffffff)); };
  // uint3 converted to float plus 0.5 is strictly positive. Its bitwise
  // extrema are the floating point extrema. Membership never depends on
  // Apple's lane-to-coordinate mapping or inactive lanes at a grid edge.
  auto conversion = cast<CallInst>(coords->getOperand(0));
  auto tid = conversion->getArgOperand(0);
  bool cluster = axes == 2 && groupSize && groupSize[2] == 1 && groupSize[0] &&
                 groupSize[0] <= 32 && !(groupSize[0] & (groupSize[0] - 1)) && gridPosition(m, f, tid);
  Value *lo = pos, *hi = pos;
  if (cluster) {
    // The occupied cluster spans this group's X interval, just the active
    // rows in Y and exactly one depth in Z. Grid X starts at a multiple of
    // the group's power-of-two width. Bound it before converting to float.
    auto x = b.CreateExtractElement(tid, b.getInt32(0));
    auto mask = b.getInt32(groupSize[0] - 1);
    auto endpoint = [&](Value *xEnd) {
      auto corner = b.CreateInsertElement(tid, xEnd, b.getInt32(0));
      auto point = b.CreateCall(conversion->getCalledFunction(), {corner});
      return b.CreateFAdd(point, offset);
    };
    lo = endpoint(b.CreateAnd(x, b.CreateNot(mask)));
    hi = endpoint(b.CreateOr(x, mask));
  }
  Value *safe = b.CreateAnd(valid, b.CreateICmpULT(absBits(mapped(radius)), b.getInt32(0x49800000)));
  for (unsigned k = 0; k != 3; k++) {
    auto small = [&](Value *v) {
      return b.CreateICmpULT(absBits(b.CreateExtractElement(v, k)), b.getInt32(0x49800000));
    };
    safe = b.CreateAnd(safe, b.CreateAnd(small(scale), small(mapped(neg))));
    if (cluster ? k != 1 : k + axes < 3)
      continue;
    auto packed = bits(b.CreateExtractElement(pos, k));
    lo = b.CreateInsertElement(lo, b.CreateBitCast(simd("air.simd_min.u.i32", packed), f32), k);
    hi = b.CreateInsertElement(hi, b.CreateBitCast(simd("air.simd_max.u.i32", packed), f32), k);
  }
  auto d0 = b.CreateCall(fma->getCalledFunction(), {lo, scale, mapped(neg)});
  auto d1 = b.CreateCall(fma->getCalledFunction(), {hi, scale, mapped(neg)});
  // On each axis a common scale and center make the FMA monotone.
  // Retain the expanded radius and absolute floor of the slab test.
  // Bounded finite operands prevent an invalid or overflowing dot.
  auto limit = b.CreateFAdd(b.CreateFMul(b.CreateBitCast(absBits(mapped(radius)), f32), ConstantFP::get(f32, 1.125)),
                           ConstantFP::get(f32, 1.0e-7));
  Value *outside = b.getFalse();
  Value *nearest = Constant::getNullValue(pos->getType());
  for (unsigned k = cluster ? 0 : 3 - axes; k < 3; k++) {
    auto a = b.CreateExtractElement(d0, k);
    auto z = b.CreateExtractElement(d1, k);
    auto sign = b.CreateICmpSGE(b.CreateXor(bits(a), bits(z)), b.getInt32(0));
    if (cluster) {
      // Minimum point-to-box distance. Opposite signs place the center
      // inside the interval. Otherwise use its nearer endpoint, including
      // when the scale is negative. Keep all spheres touching the box.
      auto left = absBits(a), right = absBits(z);
      auto nearBits = b.CreateSelect(b.CreateICmpULT(left, right), left, right);
      auto distance = b.CreateBitCast(b.CreateSelect(sign, nearBits, b.getInt32(0)), f32);
      nearest = b.CreateInsertElement(nearest, distance, k);
    } else {
      auto far = [&](Value *v) { return b.CreateICmpUGT(absBits(v), bits(limit)); };
      outside = b.CreateOr(outside, b.CreateAnd(sign, b.CreateAnd(far(a), far(z))));
    }
  }
  if (cluster) {
    auto distance2 = b.CreateCall(m.getFunction("air.dot.v3f32"), {nearest, nearest});
    outside = b.CreateFCmpOGT(distance2, b.CreateFMul(limit, limit));
  }
  auto bit = b.CreateShl(b.getInt32(1), b.CreateAnd(lane, b.getInt32(31)));
  auto skipMask = simd("air.simd_or.u.i32", b.CreateSelect(b.CreateAnd(safe, outside), bit, b.getInt32(0)));
  auto allowed = b.CreateNot(skipMask);
  b.CreateBr(join);
  b.SetInsertPoint(join);
  auto candidates = b.CreatePHI(u32, 2);
  candidates->addIncoming(b.getInt32(~0u), pre);
  candidates->addIncoming(allowed, test);
  b.CreateBr(outer);
  for (auto &p : outer->phis())
    p.replaceIncomingBlockWith(pre, join);
  // Only clear bits proved outside. Any remaining entries above bit 31 are
  // visited normally, as are entries with no active lane to analyze them.
  b.SetInsertPoint(cond);
  auto tail = b.CreateShl(b.getInt32(~0u), b.CreateAnd(i, b.getInt32(31)));
  auto mask = b.CreateAnd(candidates, tail);
  auto ctz = m.getOrInsertFunction("air.ctz.i32", FunctionType::get(u32, {u32, b.getInt1Ty()}, false));
  auto next = b.CreateCall(ctz, {mask, b.getFalse()});
  auto pick = b.CreateSelect(b.CreateICmpULT(i, b.getInt32(32)), next, i);
  for (auto u : users)
    u->set(pick);
  if (verifyModule(m, &errs()))
    return false;
  if (clustered)
    *clustered = cluster;
  return true;
}
} // namespace mullion::spheres
