// Exercise constant-buffer case selection on ordinary LLVM IR without a GPU.
#include "transforms/uniform_cases.hpp"
#include "llvm/IR/Verifier.h"
#include <cstdio>
#include <limits>

using namespace llvm;

enum class Variant {
  Ordered, Mixed, OtherStage, DeviceLoad, DynamicIndex, Volatile, DifferentKey,
  Unordered, Duplicate, PositiveZero, NegativeZero, Denormal, Infinity, Nan,
  Short, Cheap, Store, Texture, Convergent
};

static bool
test(Variant mode) {
  LLVMContext ctx;
  Module m("modes", ctx);
  if (mode != Variant::OtherStage)
    m.getOrInsertNamedMetadata("air.fragment");
  IRBuilder<> b(ctx);
  auto i32 = b.getInt32Ty();
  auto f32 = b.getFloatTy();
  auto buffer = i32->getPointerTo(mode == Variant::DeviceLoad ? 1 : 2);
  auto fn = Function::Create(FunctionType::get(i32, {buffer, i32, i32->getPointerTo()}, false),
                             Function::ExternalLinkage, "choose", m);
  auto entry = BasicBlock::Create(ctx, "entry", fn);
  auto join = BasicBlock::Create(ctx, "join", fn);
  unsigned count = mode == Variant::Short ? 6 : 12;
  b.SetInsertPoint(join);
  auto phi = b.CreatePHI(i32, count + 1);
  b.CreateRet(phi);
  b.SetInsertPoint(entry);
  Value *seed = fn->getArg(1);
  Value *index = mode == Variant::DynamicIndex ? seed : b.getInt32(3);
  auto ptr = b.CreateGEP(i32, fn->getArg(0), index);
  auto load = b.CreateLoad(i32, ptr, mode == Variant::Volatile);
  auto key = b.CreateBitCast(load, f32);
  auto other = b.CreateBitCast(seed, f32);
  Value *prior = seed;
  SmallVector<ConstantInt *, 12> labels;
  for (unsigned j = 0; j < count; ++j) {
    float label = (j % 2 ? -1.0f : 1.0f) * float(j + 1);
    if (j == 4) {
      switch (mode) {
      case Variant::Duplicate: label = 1; break;
      case Variant::PositiveZero: label = 0; break;
      case Variant::NegativeZero: label = -0.0f; break;
      case Variant::Denormal: label = std::numeric_limits<float>::denorm_min(); break;
      case Variant::Infinity: label = std::numeric_limits<float>::infinity(); break;
      case Variant::Nan: label = std::numeric_limits<float>::quiet_NaN(); break;
      case Variant::Store: b.CreateStore(seed, fn->getArg(2)); break;
      case Variant::Texture:
      case Variant::Convergent: {
        auto name = mode == Variant::Texture ? "air.sample_texture_2d_array.v4f32" : "air.fma.f32";
        auto callee = m.getOrInsertFunction(name, FunctionType::get(f32, {f32, f32, f32}, false));
        auto call = b.CreateCall(callee, {key, key, key});
        call->setOnlyReadsMemory();
        if (mode == Variant::Convergent)
          call->setConvergent();
        break;
      }
      default: break;
      }
    }
    auto tag = cast<ConstantFP>(ConstantFP::get(f32, label));
    labels.push_back(b.getInt32(tag->getValueAPF().bitcastToAPInt().getZExtValue()));
    bool invert = mode == Variant::Mixed && j % 2 == 0;
    auto pred = invert ? CmpInst::FCMP_UNE : CmpInst::FCMP_OEQ;
    if (j == 4 && mode == Variant::Unordered)
      pred = CmpInst::FCMP_UEQ;
    auto test = b.CreateFCmp(pred, j == 4 && mode == Variant::DifferentKey ? other : key, tag);
    Value *value = seed;
    for (unsigned k = 0; k < (mode == Variant::Cheap ? 1 : 10); ++k)
      value = b.CreateAdd(value, b.getInt32(j + 1));
    if (j)
      prior = invert ? b.CreateSelect(test, prior, value) : b.CreateSelect(test, value, prior);
    phi->addIncoming(j ? prior : value, b.GetInsertBlock());
    auto next = BasicBlock::Create(ctx, "next", fn);
    b.CreateCondBr(test, invert ? next : join, invert ? join : next);
    b.SetInsertPoint(next);
  }
  phi->addIncoming(prior, b.GetInsertBlock());
  b.CreateBr(join);
  if (verifyModule(m, &errs()))
    return false;
  unsigned cases = mullion::uniform_cases::convert(*fn);
  if (verifyModule(m, &errs()))
    return false;
  if (mode != Variant::Ordered && mode != Variant::Mixed)
    return cases == 0 && fn->size() == count + 2;
  auto branch = dyn_cast<BranchInst>(entry->getTerminator());
  if (cases != count || !branch || !branch->isConditional())
    return false;
  unsigned first = mode == Variant::Mixed;
  auto dispatch = dyn_cast<SwitchInst>(branch->getSuccessor(1 - first)->getTerminator());
  if (!dispatch || dispatch->getNumCases() != count - 1 ||
      phi->getIncomingValueForBlock(dispatch->getDefaultDest()) != seed)
    return false;
  // Each original test must still select its own arithmetic, with no
  // operations from the other cases left on the selected path.
  for (unsigned j = 0; j < count; ++j) {
    auto selected = dispatch->findCaseValue(labels[j]);
    if (j && selected == dispatch->case_default())
      return false;
    auto path = j ? selected->getCaseSuccessor() : branch->getSuccessor(first);
    Value *v = phi->getIncomingValueForBlock(path);
    for (unsigned k = 0; k < 10; ++k) {
      auto op = dyn_cast<BinaryOperator>(v);
      if (!op || op->getOpcode() != Instruction::Add || op->getOperand(1) != b.getInt32(j + 1))
        return false;
      v = op->getOperand(0);
    }
    if (v != seed)
      return false;
  }
  return true;
}

int
main() {
  for (auto variant : {Variant::Ordered, Variant::Mixed, Variant::OtherStage, Variant::DeviceLoad,
                       Variant::DynamicIndex, Variant::Volatile, Variant::DifferentKey, Variant::Unordered,
                       Variant::Duplicate, Variant::PositiveZero, Variant::NegativeZero, Variant::Denormal,
                       Variant::Infinity, Variant::Nan, Variant::Short, Variant::Cheap, Variant::Store,
                       Variant::Texture, Variant::Convergent})
    if (!test(variant)) {
      std::fprintf(stderr, "Failed uniform case %d\n", int(variant));
      return 1;
    }
  return 0;
}
