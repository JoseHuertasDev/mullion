#pragma once

#include "air_typed.hpp"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"

// A late split of a side-effect-free, acyclic VS. The producer runs the exact
// control flow and the consumer reads only the values at the frequency change.
namespace mullion::instance {
inline bool
split(llvm::Module &module, bool producer, unsigned index, unsigned words, llvm::raw_ostream &out) {
  using namespace llvm;
  auto vert = module.getNamedMetadata("air.vertex");
  if (!vert || vert->getNumOperands() != 1)
    return false;
  auto vertex = vert->getOperand(0);
  auto fn = dyn_cast<Function>(cast<ValueAsMetadata>(vertex->getOperand(0))->getValue());
  auto inputs = dyn_cast<MDNode>(vertex->getOperand(2));
  if (!fn || !inputs || fn->arg_size() != inputs->getNumOperands())
    return false;
  Argument *instance = nullptr, *base = nullptr, *table = nullptr, *root = nullptr;
  SmallPtrSet<Value *, 32> varying, per;
  for (auto &op : inputs->operands()) {
    auto node = cast<MDNode>(op.get());
    auto id = mdconst::extract<ConstantInt>(node->getOperand(0))->getZExtValue();
    auto arg = fn->getArg(id);
    auto kind = cast<MDString>(node->getOperand(1))->getString();
    if (kind == "air.vertex_id" || kind == "air.base_vertex")
      varying.insert(arg);
    else if (kind == "air.instance_id")
      instance = arg;
    else if (kind == "air.base_instance")
      base = arg;
    else if (kind == "air.buffer" || kind == "air.indirect_buffer") {
      for (unsigned j = 2; j + 1 < node->getNumOperands(); j++)
        if (auto label = dyn_cast<MDString>(node->getOperand(j).get()); label && label->getString() == "air.location_index") {
          auto which = mdconst::extract<ConstantInt>(node->getOperand(j + 1))->getZExtValue();
          if (which == 2)
            table = arg;
          else if (which == 0)
            root = arg;
          else if (which == index)
            return false;
          else
            varying.insert(arg);
          break;
        }
    } else
      return false;
  }
  if (!instance || !base || !root)
    return false;
  per.insert(instance);
  per.insert(base);
  ReturnInst *exit = nullptr;
  unsigned count = 0, samples = 0;
  auto isSample = [](const Instruction &i) {
    auto call = dyn_cast<CallInst>(&i);
    auto f = call ? call->getCalledFunction() : nullptr;
    return f && f->getName().starts_with("air.sample_texture_");
  };
  for (auto &i : instructions(fn)) {
    if (auto r = dyn_cast<ReturnInst>(&i)) {
      if (exit)
        return false;
      exit = r;
    } else if (auto call = dyn_cast<CallInst>(&i)) {
      auto f = call->getCalledFunction();
      if (!f || !call->onlyReadsMemory() || !call->doesNotThrow() || !call->hasFnAttr(Attribute::WillReturn))
        return false;
      auto n = f->getName();
      if (!n.starts_with("air.") || n.contains("simd") || n.contains("thread") || n.contains("barrier") ||
          n.contains("atomic") || n.contains("derivative"))
        return false;
      // A texture sample is a vertex-rate term even if its coordinates
      // happen to be uniform. Pin it and its dependents to that stage. A
      // sample-dependent branch is still rejected by the CFG walk below.
      if (isSample(i)) {
        varying.insert(&i);
        ++samples;
      } else if (n.contains("sample_"))
        return false;
    } else if ((i.isTerminator() && !isa<CondBrInst, UncondBrInst>(i)) || i.mayHaveSideEffects() ||
               isa<AllocaInst>(i) || i.isAtomic() || (isa<LoadInst>(i) && cast<LoadInst>(i).isVolatile()))
      return false;
    if (++count > 8192)
      return false;
  }
  if (!exit)
    return false;
  // Visit in CFG topological order. All control decisions must be independent
  // of the vertex. No speculation of a guarded read in the producer.
  SmallPtrSet<BasicBlock *, 32> seen;
  SmallVector<BasicBlock *> work{&fn->getEntryBlock()};
  while (!work.empty()) {
    auto bb = work.pop_back_val();
    if (seen.count(bb) || any_of(predecessors(bb), [&](auto pred) { return !seen.count(pred); }))
      continue;
    seen.insert(bb);
    for (auto &i : *bb) {
      if (varying.count(&i) || any_of(i.operands(), [&](const Use &u) { return varying.count(u.get()); })) {
        if (isa<CondBrInst, UncondBrInst>(i))
          return false;
        varying.insert(&i);
      } else if (isa<PHINode>(i) || any_of(i.operands(), [&](const Use &u) { return per.count(u.get()); }))
        per.insert(&i);
    }
    for (auto next : successors(bb))
      work.push_back(next);
  }
  if (seen.size() != fn->size() || per.size() < 128 || !varying.count(exit))
    return false;

  DominatorTree dom(*fn);
  struct Field {
    Instruction *source;
    unsigned word, size, broadcast;
    bool mask;
    BasicBlock *join = nullptr;
    SmallVector<std::pair<unsigned, unsigned>, 4> reuse = {};

    Type *payload() const {
      auto type = source->getType();
      return broadcast ? type->getScalarType() : type;
    }
  };
  SmallVector<Field, 32> fields;
  // Mesa's AGX preamble separates the cost of materializing a result
  // from the cost of rebuilding it. Treat scalar permutations as moves.
  DenseMap<Value *, std::pair<unsigned, unsigned>> slots;
  unsigned used = 0;
  for (auto &i : instructions(fn)) {
    if (!per.count(&i) || !any_of(i.users(), [&](auto *u) { return varying.count(u); }))
      continue;
    // Keep conditionally evaluated expressions in the vertex shader. Only
    // values available on every path can be exported from the producer.
    if (!dom.dominates(&i, exit))
      continue;
    auto ty = i.getType();
    auto element = ty->getScalarType();
    if (!element->isIntegerTy(32) && !element->isIntegerTy(1) && !element->isFloatTy())
      return false;
    if (isa<ScalableVectorType>(ty))
      return false;
    auto size = ty->isVectorTy() ? cast<FixedVectorType>(ty)->getNumElements() : 1u;
    // Choose a scalar import for a proven broadcast. Rebuild the shuffle
    // in the consumer instead of spending one word and load per lane.
    unsigned broadcast = 0;
    if (auto shuffle = dyn_cast<ShuffleVectorInst>(&i); shuffle && size > 1) {
      auto lanes = shuffle->getShuffleMask();
      if (lanes.front() >= 0 && all_of(lanes, [&](int x) { return x == lanes.front(); })) {
        broadcast = size;
        size = 1;
      }
    }
    Field field{&i, used, size, broadcast, element->isIntegerTy(1)};
    // A matrix and its transpose can share exactly the same payload.
    // Match SSA identity only, never arithmetic equivalence. Keep whole
    // vectors in memory unless *every* lane already has a location.
    auto cast = dyn_cast<BitCastInst>(&i);
    if (cast && size >= 2 && size <= 4 && element->isFloatTy() &&
        cast->getSrcTy() == FixedVectorType::get(Type::getInt32Ty(module.getContext()), size)) {
      SmallVector<Value *, 4> lanes;
      for (unsigned k = 0; k < size; ++k) {
        auto value = findScalarElement(cast->getOperand(0), k);
        if (!value || !isa<Instruction>(value))
          break;
        lanes.push_back(value);
      }
      if (lanes.size() == size) {
        if (all_of(lanes, [&](Value *v) { return slots.count(v); })) {
          for (auto v : lanes)
            field.reuse.push_back(slots.lookup(v));
          size = 0;
        } else {
          for (unsigned k = 0; k < size; ++k)
            slots.try_emplace(lanes[k], fields.size(), k);
        }
      }
    }
    if (used + size > words)
      return false;
    fields.push_back(std::move(field));
    used += size;
  }
  if (fields.empty())
    return false;

  // Spend remaining words on expensive uniform work inside one-arm
  // diamonds. Transport the exact predicate too: an untaken producer
  // arm can never supply a value to a taken arm in the vertex shader.
  SmallPtrSet<Instruction *, 16> sent;
  for (const auto &field : fields)
    sent.insert(field.source);
  for (auto &arm : *fn) {
    auto head = arm.getSinglePredecessor();
    auto join = arm.getSingleSuccessor();
    if (used == words || !head || !join || !join->hasNPredecessors(2) ||
        !dom.dominates(head, exit->getParent()))
      continue;
    auto br = dyn_cast<CondBrInst>(head->getTerminator());
    if (!br || (br->getSuccessor(0) != join && br->getSuccessor(1) != join))
      continue;
    auto guard = dyn_cast<Instruction>(br->getCondition());
    if (!guard || !per.count(guard))
      continue;
    SmallVector<Instruction *, 8> candidates;
    for (auto &i : arm) {
      auto shuffle = dyn_cast<ShuffleVectorInst>(&i);
      if (!shuffle || !per.count(&i) || !isa<FixedVectorType>(i.getType()) ||
          !i.getType()->getScalarType()->isFloatTy() ||
          !any_of(i.users(), [&](auto u) { return varying.count(u); }))
        continue;
      auto lanes = shuffle->getShuffleMask();
      if (lanes.front() >= 0 && all_of(lanes, [&](int x) { return x == lanes.front(); }))
        candidates.push_back(&i);
    }
    unsigned extra = candidates.size() + !sent.count(guard);
    if (candidates.empty() || extra > words - used)
      continue;
    // Score the shared DAG once. Shuffles and casts are free, arithmetic
    // has unit cost and a division is worth at least four simple ops.
    SmallPtrSet<Instruction *, 32> visited;
    auto pending = candidates;
    unsigned cost = 0;
    while (!pending.empty() && cost < 4 * extra) {
      auto i = pending.pop_back_val();
      if (!visited.insert(i).second)
        continue;
      if (isa<BinaryOperator>(i))
        cost += i->getOpcode() == Instruction::FDiv ? 4 : 1;
      for (auto &operand : i->operands())
        if (auto input = dyn_cast<Instruction>(operand.get()); input && input->getParent() == &arm && per.count(input))
          pending.push_back(input);
    }
    if (cost < 4 * extra)
      continue;
    if (sent.insert(guard).second)
      fields.push_back({guard, used++, 1, 0, true});
    for (auto i : candidates) {
      unsigned width = llvm::cast<FixedVectorType>(i->getType())->getNumElements();
      fields.push_back({i, used++, 1, width, false, join});
    }
  }

  auto &ctx = module.getContext();
  IRBuilder<> b(ctx);
  auto md = [&](unsigned n) -> Metadata * { return ConstantAsMetadata::get(b.getInt32(n)); };
  auto s = [&](StringRef t) -> Metadata * { return MDString::get(ctx, t); };
  auto bind = [&](unsigned arg, unsigned slot, unsigned space, unsigned bytes, const char *type, const char *name) {
    return MDNode::get(ctx, {md(arg), s("air.buffer"), s("air.location_index"), md(slot), md(0), s("air.read"),
                            s("air.address_space"), md(space), s("air.arg_type_size"), md(bytes),
                            s("air.arg_type_align_size"), md(bytes), s("air.arg_type_name"), s(type),
                            s("air.arg_name"), s(name)});
  };
  // AIR uses the pointed-to type to interpret air.struct_type_info. The vertex's LLVM arguments
  // are opaque pointers, so rebuilding the signature from them loses its argument-buffer structs.
  SmallVector<Type *> types;
  auto i32 = b.getInt32Ty(), i64 = b.getInt64Ty();
  if (producer)
    types = {air::typed::Pointer(i64, 1), i32};
  else {
    auto signature = air::typed::Signature(fn);
    if (!signature || air::typed::Lower(signature) != fn->getFunctionType())
      return false;
    types.append(signature->param_begin(), signature->param_end());
    types.push_back(air::typed::Pointer(i32, 2));
  }
  auto type = FunctionType::get(producer ? b.getVoidTy() : fn->getReturnType(), types, false);
  auto next = air::typed::CreateFunction(type, fn->getLinkage(), "split", module);
  next->takeName(fn);
  next->splice(next->begin(), fn);
  b.SetInsertPoint(&*next->getEntryBlock().getFirstInsertionPt());
  Value *data = nullptr;
  if (producer) {
    auto offset = b.CreateMul(next->getArg(1), b.getInt32(4));
    auto read = [&](unsigned q) {
      auto ptr = b.CreateGEP(i64, next->getArg(0), b.CreateAdd(offset, b.getInt32(q)));
      return b.CreateLoad(i64, ptr);
    };
    // A procedural VS can consume SV_InstanceID without an input layout.
    if (table)
      table->replaceAllUsesWith(b.CreateIntToPtr(read(0), table->getType()));
    root->replaceAllUsesWith(b.CreateIntToPtr(read(1), root->getType()));
    data = b.CreateIntToPtr(read(2), i32->getPointerTo(1));
    instance->replaceAllUsesWith(b.CreateTrunc(read(3), i32));
    base->replaceAllUsesWith(b.getInt32(0));
    // No values outside the live slice may execute even speculatively.
    for (auto &a : fn->args())
      if (!a.use_empty()) {
        if (!varying.count(&a))
          return false;
        a.replaceAllUsesWith(UndefValue::get(a.getType()));
      }
    b.SetInsertPoint(exit);
    for (const auto &field : fields) {
      if (!field.reuse.empty())
        continue;
      Type *storage = field.payload()->isVectorTy() ? (Type *)FixedVectorType::get(i32, field.size) : i32;
      Value *source = field.source;
      if (field.join) {
        auto arm = field.source->getParent();
        auto phi = PHINode::Create(source->getType(), 2, "preamble.arm", &field.join->front());
        phi->addIncoming(source, arm);
        phi->addIncoming(Constant::getNullValue(source->getType()), arm->getSinglePredecessor());
        source = phi;
      }
      if (field.broadcast)
        source = b.CreateExtractElement(source, b.getInt32(0));
      auto value = field.mask ? b.CreateZExt(source, storage) : b.CreateBitCast(source, storage);
      auto address = b.CreateGEP(i32, data, b.getInt32(field.word));
      b.CreateAlignedStore(value, b.CreateBitCast(address, storage->getPointerTo(1)), Align(4));
    }
    b.CreateRetVoid();
    exit->eraseFromParent();
    auto loc = MDNode::get(ctx, {md(1), s("air.thread_position_in_grid"), s("air.arg_type_name"), s("uint"),
                                 s("air.arg_name"), s("tid")});
    auto args = MDNode::get(ctx, {bind(0, 0, 1, 8, "ulong", "rows"), loc});
    auto kernel = MDNode::get(ctx, {ValueAsMetadata::get(next), MDNode::get(ctx, {}), args});
    module.eraseNamedMetadata(vert);
    module.getOrInsertNamedMetadata("air.kernel")->addOperand(kernel);
  } else {
    for (auto &a : fn->args())
      a.replaceAllUsesWith(next->getArg(a.getArgNo()));
    auto offset = b.CreateMul(next->getArg(instance->getArgNo()), b.getInt32(words));
    data = b.CreateGEP(i32, next->getArg(fn->arg_size()), offset);
    SmallVector<Value *, 32> imports;
    for (const auto &field : fields) {
      auto ty = field.payload();
      if (!field.reuse.empty()) {
        Value *vector = PoisonValue::get(ty);
        unsigned n = 0;
        for (auto [row, lane] : field.reuse) {
          auto scalar = b.CreateExtractElement(imports[row], b.getInt32(lane));
          vector = b.CreateInsertElement(vector, scalar, b.getInt32(n++));
        }
        imports.push_back(vector);
        field.source->replaceAllUsesWith(vector);
        continue;
      }
      Type *storage = ty->isVectorTy() ? (Type *)FixedVectorType::get(i32, field.size) : i32;
      auto address = b.CreateGEP(i32, data, b.getInt32(field.word));
      auto value = b.CreateAlignedLoad(storage, b.CreateBitCast(address, storage->getPointerTo(2)), Align(4));
      auto unpacked = field.mask ? b.CreateTrunc(value, ty) : b.CreateBitCast(value, ty);
      imports.push_back(field.broadcast ? b.CreateVectorSplat(field.broadcast, unpacked) : unpacked);
      field.source->replaceAllUsesWith(imports.back());
    }
    SmallVector<Metadata *> args;
    for (auto &op : inputs->operands())
      args.push_back(op.get());
    args.push_back(bind(fn->arg_size(), index, 2, 4, "uint", "perInstance"));
    vert->setOperand(0, MDNode::get(ctx, {ValueAsMetadata::get(next), vertex->getOperand(1).get(),
                                         MDNode::get(ctx, args)}));
  }
  fn->eraseFromParent();
  {
    LoopAnalysisManager lam;
    FunctionAnalysisManager fam;
    CGSCCAnalysisManager cgam;
    ModuleAnalysisManager mam;
    PassBuilder pb;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    FunctionPassManager fpm;
    fpm.addPass(ADCEPass());
    fpm.addPass(SimplifyCFGPass());
    fpm.addPass(ADCEPass());
    fpm.run(*next, fam);
  }
  // Do not publish a pair if the producer retained a sample or the
  // consumer did not preserve the original number of sample calls.
  if (samples && unsigned(llvm::count_if(instructions(next), isSample)) != (producer ? 0u : samples))
    return false;
  if (verifyModule(module, &out))
    return false;
  return true;
}
}
