// Clamping a packed channel must retain the endpoint above one. Values
// with unknown sign, signed zero, NaN or infinity must take the old path.
// Conversion-guard elimination must remove clamps/fcmp/select only when
// proven finite, poison-free, and strictly inside the integer range.
#include "transforms/clarberg.hpp"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Verifier.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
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

static AttributeList
readNoneAttrs(LLVMContext &ctx) {
  return AttributeList::get(ctx, {{~0U, Attribute::get(ctx, Attribute::ReadNone)},
                                  {~0U, Attribute::get(ctx, Attribute::NoUnwind)},
                                  {~0U, Attribute::get(ctx, Attribute::WillReturn)}});
}

static CallInst *
emitAirCall(Module &m, IRBuilder<> &b, StringRef name, Type *retTy, ArrayRef<Value *> args) {
  SmallVector<Type *, 4> argTys;
  for (Value *a : args)
    argTys.push_back(a->getType());
  auto fn = m.getOrInsertFunction(name, FunctionType::get(retTy, argTys, false), readNoneAttrs(m.getContext()));
  auto *call = b.CreateCall(fn, args);
  call->setDoesNotAccessMemory();
  return call;
}

// Replicate AIRBuilder::CreateConvertToInteger(val, sign, bits) for scalar float.
static Value *
emitGuardedConvert(Module &m, IRBuilder<> &b, Value *val, bool isSigned, uint32_t bits, bool canonicalUno = true) {
  auto &ctx = m.getContext();
  Type *f32 = b.getFloatTy();
  Type *dstTy = IntegerType::get(ctx, bits);
  double low = isSigned ? -std::ldexp(1.0, int(bits - 1)) : 0.0;
  double high = std::ldexp(1.0, int(isSigned ? bits - 1 : bits));
  APFloat topF = mullion::clarberg::detail::beforeFloat(high);
  Value *c1 = emitAirCall(m, b, "air.fmax.f32", f32, {val, ConstantFP::get(f32, low)});
  Value *c2 = emitAirCall(m, b, "air.fmin.f32", f32, {c1, ConstantFP::get(ctx, topF)});
  std::string convName = std::string("air.convert.") + (isSigned ? "s" : "u") + ".i" + std::to_string(bits) + ".f.f32";
  Value *conv = emitAirCall(m, b, convName, dstTy, {c2});
  Value *most = ConstantInt::get(dstTy, isSigned ? APInt::getSignedMaxValue(bits) : APInt::getMaxValue(bits));
  Value *ge = b.CreateFCmpOGE(val, ConstantFP::get(f32, high));
  Value *res = b.CreateSelect(ge, most, conv);
  if (isSigned) {
    Value *uno = canonicalUno ? b.CreateFCmpUNO(val, ConstantFP::get(f32, 0.0)) : b.CreateFCmpUNO(val, val);
    res = b.CreateSelect(uno, Constant::getNullValue(dstTy), res);
  }
  return res;
}

struct GuardCounts {
  unsigned fmax = 0, fmin = 0, conv = 0, fcmp = 0, select = 0, sitofp = 0, uitofp = 0;
};

static GuardCounts
countOps(Function &f) {
  GuardCounts g;
  for (Instruction &inst : instructions(f)) {
    if (isa<FCmpInst>(inst))
      ++g.fcmp;
    else if (isa<SelectInst>(inst))
      ++g.select;
    else if (isa<SIToFPInst>(inst))
      ++g.sitofp;
    else if (isa<UIToFPInst>(inst))
      ++g.uitofp;
    else if (auto *c = dyn_cast<CallInst>(&inst); c && c->getCalledFunction()) {
      auto n = c->getCalledFunction()->getName();
      if (n == "air.fmax.f32")
        ++g.fmax;
      else if (n == "air.fmin.f32")
        ++g.fmin;
      else if (n.startswith("air.convert.u.i") || n.startswith("air.convert.s.i"))
        ++g.conv;
    }
  }
  return g;
}

struct Expect {
  unsigned fmax, fmin, conv, fcmp, sitofp, uitofp;
};

static bool
runCase(const char *label, bool isSigned, uint32_t bits,
        const std::function<Value *(Module &, IRBuilder<> &, Function &)> &makeInput, Expect expect,
        bool pushShl = false) {
  LLVMContext ctx;
  Module m(label, ctx);
  IRBuilder<> b(ctx);
  Type *f32 = b.getFloatTy();
  Type *i32 = b.getInt32Ty();
  Type *i16 = b.getInt16Ty();
  Type *dstTy = IntegerType::get(ctx, bits);
  auto *fn = Function::Create(FunctionType::get(dstTy, {i32, i16, f32, f32, b.getInt1Ty()}, false),
                              Function::ExternalLinkage, "test", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  Value *val = makeInput(m, b, *fn);
  Value *res = nullptr;
  if (pushShl && !isSigned && bits == 32) {
    // InstCombine-folded consumer shape seen in BC6H: select(fcmp oge, -32, shl(conv, 5))
    APFloat topF = mullion::clarberg::detail::beforeFloat(std::ldexp(1.0, 32));
    Value *c1 = emitAirCall(m, b, "air.fmax.f32", f32, {val, ConstantFP::get(f32, 0.0)});
    Value *c2 = emitAirCall(m, b, "air.fmin.f32", f32, {c1, ConstantFP::get(ctx, topF)});
    Value *conv = emitAirCall(m, b, "air.convert.u.i32.f.f32", i32, {c2});
    Value *ge = b.CreateFCmpOGE(val, ConstantFP::get(f32, std::ldexp(1.0, 32)));
    Value *shifted = b.CreateShl(conv, b.getInt32(5));
    res = b.CreateSelect(ge, b.getInt32(uint32_t(-32)), shifted);
  } else {
    res = emitGuardedConvert(m, b, val, isSigned, bits);
  }
  b.CreateRet(res);

  mullion::clarberg::simplifyConversionGuards(*fn);
  if (verifyModule(m, &errs())) {
    std::fprintf(stderr, "[%s] verifyModule failed\n", label);
    return false;
  }
  // Must be idempotent on a second pass.
  if (mullion::clarberg::simplifyConversionGuards(*fn) != 0) {
    std::fprintf(stderr, "[%s] second pass was not idempotent\n", label);
    return false;
  }
  GuardCounts after = countOps(*fn);
  if (after.fmax != expect.fmax || after.fmin != expect.fmin || after.conv != expect.conv ||
      after.fcmp != expect.fcmp || after.sitofp != expect.sitofp || after.uitofp != expect.uitofp) {
    std::fprintf(stderr,
                 "[%s] mismatch: got (fmax=%u fmin=%u conv=%u fcmp=%u sitofp=%u uitofp=%u) "
                 "expected (fmax=%u fmin=%u conv=%u fcmp=%u sitofp=%u uitofp=%u)\n",
                 label, after.fmax, after.fmin, after.conv, after.fcmp, after.sitofp, after.uitofp,
                 expect.fmax, expect.fmin, expect.conv, expect.fcmp, expect.sitofp, expect.uitofp);
    return false;
  }
  return true;
}

static bool
testMultiUseClampPreserved() {
  // If an air.fmax guard also feeds a float consumer (e.g. bitcast), only the
  // conversion argument may bypass it; the air.fmax itself must remain untouched.
  LLVMContext ctx;
  Module m("multi_use", ctx);
  IRBuilder<> b(ctx);
  Type *f32 = b.getFloatTy();
  Type *i32 = b.getInt32Ty();
  auto *fn = Function::Create(FunctionType::get(i32, {b.getInt16Ty()}, false), Function::ExternalLinkage, "test", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  Value *u = b.CreateUIToFP(fn->getArg(0), f32);
  FastMathFlags fmf;
  fmf.setNoSignedZeros();
  b.setFastMathFlags(fmf);
  Value *scaled = b.CreateFMul(u, ConstantFP::get(f32, 0.5f));
  b.clearFastMathFlags();
  APFloat topF = mullion::clarberg::detail::beforeFloat(std::ldexp(1.0, 32));
  Value *c1 = emitAirCall(m, b, "air.fmax.f32", f32, {scaled, ConstantFP::get(f32, 0.0)});
  Value *c2 = emitAirCall(m, b, "air.fmin.f32", f32, {c1, ConstantFP::get(ctx, topF)});
  Value *conv = emitAirCall(m, b, "air.convert.u.i32.f.f32", i32, {c2});
  Value *bits = b.CreateBitCast(c1, i32);
  b.CreateRet(b.CreateXor(conv, bits));

  unsigned changes = mullion::clarberg::simplifyConversionGuards(*fn);
  GuardCounts after = countOps(*fn);
  if (verifyModule(m, &errs()) || changes == 0 || after.fmax != 1 || after.fmin != 0 || after.conv != 1) {
    std::fprintf(stderr, "[multi_use] unexpected counts changes=%u fmax=%u fmin=%u conv=%u\n", changes, after.fmax,
                 after.fmin, after.conv);
    return false;
  }
  return true;
}

static bool
testLicmCrossBlockDominance() {
  // Producers hoisted to a loop preheader (as LICM does) must still be proven
  // inside the loop body and exit block while preserving SSA dominance & CFG.
  LLVMContext ctx;
  Module m("licm_cross_block", ctx);
  IRBuilder<> b(ctx);
  Type *f32 = b.getFloatTy();
  Type *i32 = b.getInt32Ty();
  Type *i16 = b.getInt16Ty();
  auto *fn = Function::Create(FunctionType::get(i32, {i16, i16, i32}, false), Function::ExternalLinkage, "test", m);
  auto *pre = BasicBlock::Create(ctx, "preheader", fn);
  auto *loop = BasicBlock::Create(ctx, "loop", fn);
  auto *exit = BasicBlock::Create(ctx, "exit", fn);

  b.SetInsertPoint(pre);
  FastMathFlags fmf;
  fmf.setAllowReassoc();
  fmf.setNoSignedZeros();
  fmf.setAllowReciprocal();
  fmf.setAllowContract();
  fmf.setApproxFunc();
  b.setFastMathFlags(fmf);
  Value *a = b.CreateFMul(b.CreateUIToFP(fn->getArg(0), f32), ConstantFP::get(f32, 0.004032258f));
  Value *d = b.CreateFMul(b.CreateUIToFP(fn->getArg(1), f32), ConstantFP::get(f32, 0.004032258f));
  b.clearFastMathFlags();
  Value *fa = emitAirCall(m, b, "air.fast_floor.f32", f32, {a});
  Value *fd = emitAirCall(m, b, "air.fast_floor.f32", f32, {d});
  b.CreateBr(loop);

  b.SetInsertPoint(loop);
  PHINode *iv = b.CreatePHI(i32, 2);
  PHINode *acc = b.CreatePHI(i32, 2);
  iv->addIncoming(b.getInt32(0), pre);
  acc->addIncoming(b.getInt32(0), pre);
  b.setFastMathFlags(fmf);
  Value *diff = b.CreateFSub(fa, fd);
  b.clearFastMathFlags();
  Value *lo = emitAirCall(m, b, "air.fast_fmax.f32", f32, {diff, ConstantFP::get(f32, -31.0f)});
  Value *cl = emitAirCall(m, b, "air.fast_fmin.f32", f32, {lo, ConstantFP::get(f32, 31.0f)});
  Value *s = emitGuardedConvert(m, b, cl, true, 32);
  Value *nextAcc = b.CreateAdd(acc, s);
  Value *nextIv = b.CreateAdd(iv, b.getInt32(1));
  iv->addIncoming(nextIv, loop);
  acc->addIncoming(nextAcc, loop);
  b.CreateCondBr(b.CreateICmpEQ(nextIv, fn->getArg(2)), exit, loop);

  b.SetInsertPoint(exit);
  Value *packed = b.CreateOr(b.CreateAnd(nextAcc, b.getInt32(31)),
                             b.CreateAnd(b.CreateLShr(nextAcc, b.getInt32(26)), b.getInt32(32)));
  Value *asFloat = b.CreateSIToFP(packed, f32);
  Value *u = emitGuardedConvert(m, b, asFloat, false, 32);
  b.CreateRet(u);

  unsigned changes = mullion::clarberg::simplifyConversionGuards(*fn);
  GuardCounts after = countOps(*fn);
  if (verifyModule(m, &errs()) || changes == 0 || after.fmax != 0 || after.fmin != 0 || after.fcmp != 0 ||
      after.select != 0 || after.conv != 1 || after.sitofp != 0) {
    std::fprintf(stderr, "[licm_cross_block] unexpected result changes=%u fmax=%u fmin=%u fcmp=%u sel=%u conv=%u\n",
                 changes, after.fmax, after.fmin, after.fcmp, after.select, after.conv);
    return false;
  }
  return true;
}

static bool
testSignedZeroFpOpUnchanged() {
  // Ensure existing clarberg::simplify still refuses -0.0 on FP ops.
  LLVMContext ctx;
  Module m("neg_zero_fp", ctx);
  IRBuilder<> b(ctx);
  Type *f32 = b.getFloatTy();
  auto *fn = Function::Create(FunctionType::get(f32, {}, false), Function::ExternalLinkage, "test", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  Value *nz = ConstantFP::get(f32, -0.0f);
  Value *abs = emitAirCall(m, b, "air.fast_fabs.f32", f32, {nz});
  b.CreateRet(abs);
  if (mullion::clarberg::simplify(*fn) != 0 || verifyModule(m, &errs())) {
    std::fprintf(stderr, "[neg_zero_fp] unexpectedly folded fabs(-0.0)\n");
    return false;
  }
  return true;
}

int main() {
  // 1. Original Clarberg pixel interval tests (must remain identical).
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

  FastMathFlags bc6hFmf;
  bc6hFmf.setAllowReassoc();
  bc6hFmf.setNoSignedZeros();
  bc6hFmf.setAllowReciprocal();
  bc6hFmf.setAllowContract();
  bc6hFmf.setApproxFunc();

  // 2. Proven-safe BC6H patterns (must eliminate all guards).
  // Expect layout: {fmax, fmin, conv, fcmp, sitofp, uitofp}
  bool ok = true;
  // Group C: signed i32 delta clamp from floor(uitofp i16 * c) - floor(uitofp i16 * c)
  ok &= runCase("bc6h_groupC_signed_delta", true, 32,
                [&](Module &m, IRBuilder<> &b, Function &fn) -> Value * {
                  Type *f32 = b.getFloatTy();
                  b.setFastMathFlags(bc6hFmf);
                  Value *m1 = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), f32), ConstantFP::get(f32, 0.004032258f));
                  Value *m2 = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), f32), ConstantFP::get(f32, 0.004032258f));
                  b.clearFastMathFlags();
                  Value *f1 = emitAirCall(m, b, "air.fast_floor.f32", f32, {m1});
                  Value *f2 = emitAirCall(m, b, "air.fast_floor.f32", f32, {m2});
                  b.setFastMathFlags(bc6hFmf);
                  Value *d = b.CreateFSub(f1, f2);
                  b.clearFastMathFlags();
                  Value *lo = emitAirCall(m, b, "air.fast_fmax.f32", f32, {d, ConstantFP::get(f32, -31.0f)});
                  return emitAirCall(m, b, "air.fast_fmin.f32", f32, {lo, ConstantFP::get(f32, 31.0f)});
                },
                Expect{0, 0, 1, 0, 0, 2});

  // Group D: select(fmul(uitofp i16, c), fmul(uitofp i16, c)) with InstCombine-pushed shl
  ok &= runCase("bc6h_groupD_select_scaled_u16", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Type *f32 = b.getFloatTy();
                  b.setFastMathFlags(bc6hFmf);
                  Value *a = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), f32), ConstantFP::get(f32, 0.032258064f));
                  Value *c = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), f32), ConstantFP::get(f32, 0.032258064f));
                  b.clearFastMathFlags();
                  return b.CreateSelect(fn.getArg(4), a, c);
                },
                Expect{0, 0, 1, 0, 0, 2}, true);

  // Group E: air.fast_floor.f32(fmul(uitofp i16, c)) -> u32
  ok &= runCase("bc6h_groupE_floor_scaled_u16", false, 32,
                [&](Module &m, IRBuilder<> &b, Function &fn) -> Value * {
                  Type *f32 = b.getFloatTy();
                  b.setFastMathFlags(bc6hFmf);
                  Value *a = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), f32), ConstantFP::get(f32, 0.016129032f));
                  b.clearFastMathFlags();
                  return emitAirCall(m, b, "air.fast_floor.f32", f32, {a});
                },
                Expect{0, 0, 1, 0, 0, 1}, true);

  // Group F: sitofp i32 of 6-bit packed int [0, 63] -> u32 (lossless round-trip!)
  ok &= runCase("bc6h_groupF_sitofp_packed6", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Value *x = fn.getArg(0);
                  Value *lo = b.CreateAnd(x, b.getInt32(31));
                  Value *hi = b.CreateAnd(b.CreateLShr(x, b.getInt32(26)), b.getInt32(32));
                  return b.CreateSIToFP(b.CreateOr(hi, lo), b.getFloatTy());
                },
                Expect{0, 0, 0, 0, 0, 0});

  // Exact lossless round-trip boundary: [0, 2^24] folds; [0, 2^24 + 1] removes guards but keeps convert!
  ok &= runCase("roundtrip_exact_2p24", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Value *v = b.CreateSelect(fn.getArg(4), b.getInt32(0), b.getInt32(16777216));
                  return b.CreateUIToFP(v, b.getFloatTy());
                },
                Expect{0, 0, 0, 0, 0, 0});
  ok &= runCase("roundtrip_lossy_2p24_plus1", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Value *v = b.CreateAnd(fn.getArg(0), b.getInt32(0x1ffffff)); // [0, 33554431]
                  return b.CreateUIToFP(v, b.getFloatTy());
                },
                Expect{0, 0, 1, 0, 0, 1});

  // Dynamic select wrapper so IRBuilder does not constant-fold fcmp before our pass runs.
  auto dynRange = [](IRBuilder<> &b, Function &fn, APFloat lo, APFloat hi) -> Value * {
    return b.CreateSelect(fn.getArg(4), ConstantFP::get(b.getContext(), lo), ConstantFP::get(b.getContext(), hi));
  };

  // Exact numeric boundaries (non-constant selects): Top accepted, Above rejected; Low accepted, BelowLow rejected.
  ok &= runCase("u32_exact_top", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), mullion::clarberg::detail::beforeFloat(std::ldexp(1.0, 32)));
                },
                Expect{0, 0, 1, 0, 0, 0});
  ok &= runCase("u32_exact_above_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), APFloat(float(std::ldexp(1.0, 32))));
                },
                Expect{1, 1, 1, 1, 0, 0});
  ok &= runCase("s32_exact_low_to_top", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(float(-std::ldexp(1.0, 31))),
                                  mullion::clarberg::detail::beforeFloat(std::ldexp(1.0, 31)));
                },
                Expect{0, 0, 1, 0, 0, 0});
  ok &= runCase("s32_below_low_keeps_clamps", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  // Below -2^31: finite (< 2^31, not NaN), so clamps MUST stay; oge/uno are proven false.
                  return dynRange(b, fn, APFloat(float(-std::ldexp(1.0, 31) - 256.0)), APFloat(0.0f));
                },
                Expect{1, 1, 1, 0, 0, 0});
  ok &= runCase("s32_exact_above_keeps_clamps_and_oge", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  // Reaches 2^31: finite (not NaN), so clamps and fcmp oge MUST stay; only fcmp uno folds.
                  return dynRange(b, fn, APFloat(0.0f), APFloat(float(std::ldexp(1.0, 31))));
                },
                Expect{1, 1, 1, 1, 0, 0});

  // 16-bit and 64-bit conversions
  ok &= runCase("u16_in_range", false, 16,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), mullion::clarberg::detail::beforeFloat(65536.0));
                },
                Expect{0, 0, 1, 0, 0, 0});
  ok &= runCase("u16_above_rejected", false, 16,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), APFloat(65536.0f));
                },
                Expect{1, 1, 1, 1, 0, 0});
  ok &= runCase("s64_in_range", true, 64,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateSIToFP(fn.getArg(0), b.getFloatTy());
                },
                Expect{0, 0, 1, 0, 1, 0});

  // Signed zero: -0.0f converts to 0 identically for both signed and unsigned integer conversions.
  ok &= runCase("u32_neg_zero_safe", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(-0.0f), APFloat(10.0f));
                },
                Expect{0, 0, 1, 0, 0, 0});
  ok &= runCase("s32_neg_zero_safe", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(-0.0f), APFloat(10.0f));
                },
                Expect{0, 0, 1, 0, 0, 0});

  // 3. Edge-case rejections (MUST keep clamps!).
  // Negative subnormal -1.4e-45f for unsigned -> clamps MUST stay (< 0.0); oge 2^32 is proven false.
  ok &= runCase("u32_neg_subnormal_keeps_clamps", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(-std::numeric_limits<float>::denorm_min()), APFloat(1.0f));
                },
                Expect{1, 1, 1, 0, 0, 0});
  // Positive subnormal +1.4e-45f for unsigned -> in [0, Top], truncates to 0 both with & without FTZ.
  ok &= runCase("u32_pos_subnormal_safe", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(std::numeric_limits<float>::denorm_min()), APFloat(1.0f));
                },
                Expect{0, 0, 1, 0, 0, 0});
  // NaN, +Inf, -Inf (via dynamic select so IRBuilder keeps fcmp) -> ALL guards MUST stay!
  ok &= runCase("u32_nan_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), APFloat::getQNaN(APFloat::IEEEsingle()));
                },
                Expect{1, 1, 1, 1, 0, 0});
  ok &= runCase("s32_nan_rejected", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), APFloat::getQNaN(APFloat::IEEEsingle()));
                },
                Expect{1, 1, 1, 2, 0, 0});
  ok &= runCase("u32_pos_inf_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat(0.0f), APFloat::getInf(APFloat::IEEEsingle(), false));
                },
                Expect{1, 1, 1, 1, 0, 0});
  ok &= runCase("s32_neg_inf_rejected", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return dynRange(b, fn, APFloat::getInf(APFloat::IEEEsingle(), true), APFloat(0.0f));
                },
                Expect{1, 1, 1, 2, 0, 0});
  // Poison & Undef (in select arm so IRBuilder keeps fcmp) -> ALL guards MUST stay!
  ok &= runCase("u32_poison_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateSelect(fn.getArg(4), PoisonValue::get(b.getFloatTy()), ConstantFP::get(b.getFloatTy(), 1.0f));
                },
                Expect{1, 1, 1, 1, 0, 0});
  ok &= runCase("s32_undef_rejected", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateSelect(fn.getArg(4), UndefValue::get(b.getFloatTy()), ConstantFP::get(b.getFloatTy(), 1.0f));
                },
                Expect{1, 1, 1, 2, 0, 0});
  // nnan / ninf flags -> rejected (can generate poison)
  ok &= runCase("u32_nnan_flag_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  FastMathFlags fmf;
                  fmf.setNoNaNs();
                  b.setFastMathFlags(fmf);
                  Value *v = b.CreateFMul(b.CreateUIToFP(fn.getArg(1), b.getFloatTy()), ConstantFP::get(b.getFloatTy(), 0.5f));
                  b.clearFastMathFlags();
                  return v;
                },
                Expect{1, 1, 1, 1, 0, 1});
  // nsw / exact integer flags -> rejected (can generate poison)
  ok &= runCase("u32_int_exact_lshr_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Value *sh = b.CreateLShr(fn.getArg(0), b.getInt32(26), "", /*isExact=*/true);
                  return b.CreateUIToFP(sh, b.getFloatTy());
                },
                Expect{1, 1, 1, 1, 0, 1});
  // BC6H Group B counterexample: fast_fmin(fast_fmax(fdiv(a, b), 0), 7) -> ALL guards MUST stay (0/0 = NaN!)
  ok &= runCase("bc6h_groupB_fdiv_fast_clamp_rejected", false, 32,
                [&](Module &m, IRBuilder<> &b, Function &fn) -> Value * {
                  Type *f32 = b.getFloatTy();
                  Value *q = b.CreateFDiv(fn.getArg(2), fn.getArg(3));
                  Value *lo = emitAirCall(m, b, "air.fast_fmax.f32", f32, {q, ConstantFP::get(f32, 0.0f)});
                  return emitAirCall(m, b, "air.fast_fmin.f32", f32, {lo, ConstantFP::get(f32, 7.0f)});
                },
                Expect{1, 1, 1, 1, 0, 0});
  // Nested reassoc cancellation counterexample with non-constant inputs -> ALL guards MUST stay!
  ok &= runCase("nested_reassoc_cancellation_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  Type *f32 = b.getFloatTy();
                  Value *bit = b.CreateUIToFP(b.CreateAnd(fn.getArg(0), b.getInt32(1)), f32);
                  FastMathFlags fmf;
                  fmf.setAllowReassoc();
                  b.setFastMathFlags(fmf);
                  Value *big = b.CreateFMul(bit, ConstantFP::get(f32, 16777216.0f));
                  Value *s1 = b.CreateFAdd(big, ConstantFP::get(f32, -16777216.0f));
                  Value *s2 = b.CreateFAdd(s1, ConstantFP::get(f32, 0.5f));
                  b.clearFastMathFlags();
                  return s2;
                },
                Expect{1, 1, 1, 1, 0, 1});
  // ftou(sitofp(possibly negative i32)) -> clamps MUST stay; fcmp oge 2^32 is provably false (<= 2^31 < 2^32).
  ok &= runCase("u32_sitofp_possibly_negative_keeps_clamps", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateSIToFP(fn.getArg(0), b.getFloatTy());
                },
                Expect{1, 1, 1, 0, 1, 0});
  // ftoi(sitofp(unmasked i32)) -> INT32_MAX rounds to 2^31 (Above!) -> clamps & oge MUST stay; only uno folds.
  ok &= runCase("s32_sitofp_full_i32_keeps_clamps_and_oge", true, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateSIToFP(fn.getArg(0), b.getFloatTy());
                },
                Expect{1, 1, 1, 1, 1, 0});
  // ftou(uitofp(unmasked i32)) -> UINT32_MAX rounds to 2^32 (Above!) -> ALL guards MUST stay!
  ok &= runCase("u32_uitofp_full_i32_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateUIToFP(fn.getArg(0), b.getFloatTy());
                },
                Expect{1, 1, 1, 1, 0, 1});
  // Overflowing fmul -> Inf -> ALL guards MUST stay!
  ok &= runCase("u32_fmul_overflow_rejected", false, 32,
                [&](Module &, IRBuilder<> &b, Function &fn) -> Value * {
                  return b.CreateFMul(b.CreateUIToFP(fn.getArg(1), b.getFloatTy()), ConstantFP::get(b.getFloatTy(), 1e36f));
                },
                Expect{1, 1, 1, 1, 0, 1});
  // Unknown float argument -> ALL guards MUST stay!
  ok &= runCase("u32_unknown_arg_rejected", false, 32,
                [&](Module &, IRBuilder<> &, Function &fn) -> Value * { return fn.getArg(2); },
                Expect{1, 1, 1, 1, 0, 0});

  ok &= testMultiUseClampPreserved();
  ok &= testLicmCrossBlockDominance();
  ok &= testSignedZeroFpOpUnchanged();

  if (!ok) {
    std::fprintf(stderr, "Conversion guard tests failed\n");
    return 1;
  }
  return 0;
}
