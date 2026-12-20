// Clamping a packed channel must retain the endpoint above one. Values
// with unknown sign, signed zero, NaN or infinity must take the old path.
#include "transforms/clarberg.hpp"
#include "llvm/IR/Verifier.h"
#include <cstdio>
using namespace llvm;

enum class Path { Remove, Saturate, NoChange };

static bool
check(float scale, float bias, Path expected, bool unknown = false) {
  LLVMContext ctx;
  Module m("intervals", ctx);
  IRBuilder<> b(ctx);
  auto t = b.getFloatTy();
  auto fn = Function::Create(FunctionType::get(t, {b.getInt32Ty(), t}, false),
                             Function::ExternalLinkage, "test", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  auto val = b.CreateUIToFP(b.CreateAnd(fn->getArg(0), b.getInt32(65535)), t);
  auto fma = m.getOrInsertFunction("air.fma.f32", FunctionType::get(t, {t, t, t}, false));
  auto x = b.CreateCall(fma, {val, ConstantFP::get(t, scale), ConstantFP::get(t, bias)});
  auto op = m.getOrInsertFunction("air.fast_fmin.f32", FunctionType::get(t, {t, t}, false));
  auto input = unknown ? static_cast<Value *>(fn->getArg(1)) : x;
  auto min = b.CreateCall(op, {input, ConstantFP::get(t, 1.0f)});
  min->setDoesNotAccessMemory();
  auto ret = b.CreateRet(min);
  auto n = mullion::clarberg::simplify(*fn);
  if (verifyModule(m, &errs()) || n != unsigned(expected != Path::NoChange))
    return false;
  auto y = ret->getReturnValue();
  if (expected == Path::NoChange)
    return y == min;
  if (expected == Path::Remove)
    return y == x;
  auto sat = dyn_cast<CallInst>(y);
  return sat && sat->getCalledFunction()->getName() == "air.fast_saturate.f32" && sat->getArgOperand(0) == x;
}

int main() {
  if (!check(0.5f / 65536, 0.25f, Path::Remove) ||
      !check(1.f / 65535, 0.4f / 65535, Path::Saturate) ||
      !check(-1.f, 1.f, Path::NoChange) ||
      !check(1.f, -0.0f, Path::NoChange) ||
      !check(1.f, __builtin_nanf(""), Path::NoChange) ||
      !check(__builtin_inff(), 1.f, Path::NoChange) ||
      !check(0.f, 1.f, Path::NoChange, true)) {
    std::fprintf(stderr, "Unexpected scalar interval rewrite\n");
    return 1;
  }
  return 0;
}
