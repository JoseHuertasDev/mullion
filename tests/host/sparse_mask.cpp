// A masked sum using only synthetic AIR. Whole groups can skip explicit level
// samples, but never the integer texture reads needed for the decision.
#include "transforms/sparse_mask.hpp"
#include "llvm/IR/Verifier.h"
#include <cstdio>

using namespace llvm;
enum class Variant { Masked, Implicit, ImplicitUser, UnknownFactor, Shared, Store, MissingStage };

static bool
test(Variant mode) {
  LLVMContext ctx;
  Module m("test", ctx);
  IRBuilder<> b(ctx);
  if (mode != Variant::MissingStage)
    m.getOrInsertNamedMetadata("air.fragment");
  auto f32 = b.getFloatTy();
  auto i32 = b.getInt32Ty();
  auto fn = Function::Create(FunctionType::get(f32, {f32, i32->getPointerTo()}, false),
                             Function::ExternalLinkage, "draw", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  auto read = [&](StringRef name, Type *type, ArrayRef<Value *> args) {
    SmallVector<Type *> types;
    for (auto v : args)
      types.push_back(v->getType());
    auto callee = m.getOrInsertFunction(name, FunctionType::get(type, types, false));
    cast<Function>(callee.getCallee())->setOnlyReadsMemory();
    return b.CreateCall(callee, args);
  };
  auto texture = [&](Value *pos, bool explicit_lod) {
    auto rgba = StructType::get(ctx, {FixedVectorType::get(f32, 4), b.getInt8Ty()});
    auto z = b.getInt32(0);
    auto sample = read("air.sample_texture_2d_array.v4f32", rgba,
                       {z, z, pos, z, b.getTrue(), z, b.getInt1(explicit_lod), pos, pos, z});
    return b.CreateExtractElement(b.CreateExtractValue(sample, 0), b.getInt32(0));
  };
  auto uint4 = StructType::get(ctx, {FixedVectorType::get(i32, 4), b.getInt8Ty()});
  auto zero = ConstantFP::get(f32, 0.0);
  auto bound = mode == Variant::UnknownFactor ? ConstantFP::getNaN(f32) : ConstantFP::get(f32, 1.0);
  Value *sum = texture(fn->getArg(0), false);
  for (unsigned i = 0; i < 12; ++i) {
    auto block = read("air.read_texture_2d_array.u.v4i32", uint4, {b.getInt32(i)});
    auto lane = b.CreateExtractElement(b.CreateExtractValue(block, 0), b.getInt32(1));
    auto amount = read("air.convert.f.f32.u.i32", f32, {lane});
    auto sample = texture(b.CreateFAdd(fn->getArg(0), ConstantFP::get(f32, i)), mode != Variant::Implicit);
    auto factor = b.CreateSelect(b.CreateFCmpOGT(sample, zero), bound, zero);
    auto product = b.CreateFMul(factor, amount);
    sum = b.CreateFAdd(sum, product);
    if (mode == Variant::Shared)
      sum = b.CreateFAdd(sum, sample);
  }
  if (mode == Variant::ImplicitUser)
    sum = texture(sum, false);
  if (mode == Variant::Store)
    b.CreateStore(b.getInt32(1), fn->getArg(1));
  b.CreateRet(sum);
  unsigned count = mullion::sparse::guard(*fn);
  if (verifyModule(m, &errs()))
    return false;
  if (mode != Variant::Masked)
    return count == 0 && fn->size() == 1;
  if (count != 12 || fn->size() != 3 || !m.getFunction("air.simd_any"))
    return false;
  for (auto &bb : *fn)
    for (auto &i : bb)
      if (auto c = dyn_cast<CallInst>(&i)) {
        auto name = c->getCalledFunction()->getName();
        if (name == "air.sample_texture_2d_array.v4f32" && mullion::sparse::explicit_sample(c)) {
          if (bb.getName() != "mask.active")
            return false;
        } else if (name != "air.convert.f.f32.u.i32" && &bb != &fn->getEntryBlock())
          return false;
      }
  return true;
}

enum class TileCase { Empty, Escaping, Unbounded, BadCutoff, UntrustedId, NonzeroFallback, Packed, PackedNaN, SharedNaN, FloatVector, FloatMinusZero };

static bool
test_tile(TileCase mode) {
  LLVMContext ctx;
  Module m("tile", ctx);
  IRBuilder<> b(ctx);
  m.getOrInsertNamedMetadata("air.fragment");
  auto f32 = b.getFloatTy();
  auto i32 = b.getInt32Ty();
  auto rgb = FixedVectorType::get(i32, 3);
  auto fn = Function::Create(FunctionType::get(rgb, {f32, f32->getPointerTo(2)}, false),
                             Function::ExternalLinkage, "tile", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  auto read = [&](StringRef name, Type *type, ArrayRef<Value *> args) {
    SmallVector<Type *> types;
    for (auto v : args)
      types.push_back(v->getType());
    auto callee = m.getOrInsertFunction(name, FunctionType::get(type, types, false));
    cast<Function>(callee.getCallee())->setOnlyReadsMemory();
    return b.CreateCall(callee, args);
  };
  auto rgba = StructType::get(ctx, {FixedVectorType::get(f32, 4), b.getInt8Ty()});
  auto uint4 = StructType::get(ctx, {FixedVectorType::get(i32, 4), b.getInt8Ty()});
  auto zero = ConstantFP::get(f32, 0.0);
  auto one = ConstantFP::get(f32, 1.0);
  auto z = b.getInt32(0);
  auto blank = Constant::getNullValue(rgb);
  Value *sum = blank;
  for (unsigned j = 0; j < 2; ++j) {
    Value *peak = nullptr;
    for (unsigned k = 0; k < 6; ++k) {
      auto tap = b.getInt32(j * 6 + k);
      auto block = read("air.read_texture_2d_array.u.v4i32", uint4, {tap});
      auto lane = b.CreateExtractElement(b.CreateExtractValue(block, 0), b.getInt32(1));
      auto amount = read("air.convert.f.f32.u.i32", f32, {lane});
      auto sample = read("air.sample_texture_2d_array.v4f32", rgba,
                         {z, z, tap, z, b.getTrue(), z, b.getTrue(), zero, zero, z});
      auto depth = b.CreateExtractElement(b.CreateExtractValue(sample, 0), z);
      auto cmp = b.CreateFCmpOGT(depth, zero);
      auto product = b.CreateFMul(b.CreateSelect(cmp, one, zero), amount);
      Value *gate = b.CreateSelect(b.CreateFCmpOGT(fn->getArg(0), zero), one, zero);
      if (mode == TileCase::Unbounded)
        gate = fn->getArg(0);
      if (mode == TileCase::Packed || mode == TileCase::PackedNaN || mode == TileCase::SharedNaN) {
        auto bit = b.getInt32(mode == TileCase::Packed ? 0x3f800000 : 0x7fc00000);
        auto predicate = mode == TileCase::PackedNaN ? b.CreateFCmpOGT(fn->getArg(0), zero) : cmp;
        auto bits = b.CreateSelect(predicate, ConstantVector::get({bit, bit}), ConstantVector::get({z, z}));
        gate = b.CreateExtractElement(b.CreateBitCast(bits, FixedVectorType::get(f32, 2)), z);
      }
      if (mode == TileCase::FloatVector || mode == TileCase::FloatMinusZero) {
        auto c = mode == TileCase::FloatVector ? one : ConstantFP::get(f32, -0.0);
        auto vec = b.CreateSelect(b.CreateVectorSplat(2, cmp), ConstantVector::get({c, c}),
                                  ConstantVector::get({zero, zero}));
        gate = b.CreateExtractElement(vec, b.getInt32(1));
      }
      auto value = b.CreateFMul(product, gate);
      if (mode == TileCase::Escaping && j == 0 && k == 0)
        sum = b.CreateInsertElement(sum, b.CreateBitCast(product, i32), z);
      peak = peak ? read("air.fast_fmax.f32", f32, {peak, value}) : value;
    }
    Value *ref = b.CreateLoad(f32, b.CreateGEP(f32, fn->getArg(1), b.getInt32(j)));
    if (mode == TileCase::UntrustedId)
      ref = fn->getArg(0);
    auto abs = read("air.fast_fabs.f32", f32, {b.CreateFSub(peak, ref)});
    auto miss = b.CreateFCmpOGT(abs, mode == TileCase::BadCutoff ? one : zero);
    auto insert = b.CreateInsertElement(PoisonValue::get(rgb), b.CreateSExt(miss, i32), z);
    auto mask = b.CreateShuffleVector(b.CreateICmpEQ(insert, blank), ArrayRef<int>({0, 0, 0}));
    auto tint = b.CreateVectorSplat(3, b.CreateBitCast(fn->getArg(0), i32));
    auto output = b.CreateSelect(mask, tint, mode == TileCase::NonzeroFallback ? tint : blank);
    sum = b.CreateAdd(output, sum);
  }
  b.CreateRet(sum);
  // A NaN or -0 gate prevents widening the cut. If its predicate uses the
  // same depth sample, no reads are exclusive to the scalar cut either.
  if (mode == TileCase::SharedNaN || mode == TileCase::FloatMinusZero)
    return !mullion::sparse::guard(*fn) && fn->size() == 1 && !verifyModule(m, &errs());
  if (mullion::sparse::guard(*fn) != 12 || verifyModule(m, &errs()))
    return false;
  unsigned scalar = 0, vector = 0;
  for (auto &bb : *fn)
    for (auto &phi : bb.phis()) {
      scalar += phi.getType() == f32;
      vector += phi.getType() == rgb;
    }
  bool accepted = mode == TileCase::Empty || mode == TileCase::Packed || mode == TileCase::FloatVector;
  return accepted ? vector == 2 && !scalar : scalar == 12 && !vector;
}

enum class WeightCase { Disabled, Mask, TwoMasks, Unmasked, Nonbinary, PoisonBias, MinusZero, Color, NoNSZ, PartialColor, OtherUse, Derivative };

static bool
test_weights(WeightCase mode) {
  LLVMContext ctx;
  Module m("weights", ctx);
  IRBuilder<> b(ctx);
  m.getOrInsertNamedMetadata("air.fragment");
  auto f32 = b.getFloatTy();
  auto i32 = b.getInt32Ty();
  auto rgb = FixedVectorType::get(f32, 3);
  auto fp = f32->getPointerTo(2);
  auto fn = Function::Create(FunctionType::get(f32, {f32, i32, fp}, false),
                             Function::ExternalLinkage, "filter", m);
  b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
  auto read = [&](StringRef name, Type *type, ArrayRef<Value *> args) {
    SmallVector<Type *> types;
    for (auto v : args)
      types.push_back(v->getType());
    auto callee = m.getOrInsertFunction(name, FunctionType::get(type, types, false));
    cast<Function>(callee.getCallee())->setOnlyReadsMemory();
    return b.CreateCall(callee, args);
  };
  auto texture = [&](Value *x, bool level) {
    auto rgba = StructType::get(ctx, {FixedVectorType::get(f32, 4), b.getInt8Ty()});
    auto z = b.getInt32(0);
    auto sample = read("air.sample_texture_2d_array.v4f32", rgba, {z, z, x, z, b.getTrue(), z, b.getInt1(level), x, x, z});
    return b.CreateExtractElement(b.CreateExtractValue(sample, 0), b.getInt32(0));
  };
  auto load = [&](unsigned slot) { return b.CreateLoad(f32, b.CreateGEP(f32, fn->getArg(2), b.getInt32(slot))); };
  auto splat = [&](Value *x) {
    auto v = b.CreateInsertElement(UndefValue::get(rgb), x, b.getInt32(0));
    return b.CreateShuffleVector(v, PoisonValue::get(rgb), ArrayRef<int>{0, 0, 0});
  };
  auto zero = ConstantFP::get(f32, 0.0);
  auto one = ConstantFP::get(f32, 1.0);
  auto off = mode == WeightCase::MinusZero ? ConstantFP::get(f32, -0.0) : zero;
  auto mask = b.CreateSelect(b.CreateICmpEQ(fn->getArg(1), b.getInt32(0)), off, one);
  auto other = b.CreateSelect(b.CreateICmpEQ(fn->getArg(1), b.getInt32(1)), zero, one);
  Value *sum = nullptr;
  for (unsigned i = 0; i < 20; ++i) {
    auto value = texture(b.CreateFAdd(fn->getArg(0), ConstantFP::get(f32, i)), true);
    auto gate = i == 7 && mode == WeightCase::TwoMasks ? other : mask;
    if (i == 3 && mode == WeightCase::Unmasked)
      gate = one;
    if (sum)
      sum = read("air.fma.f32", f32, {value, gate, sum});
    else
      sum = b.CreateFMul(value, gate);
  }
  bool color = mode >= WeightCase::Color;
  if (!color) {
    auto factor = mode == WeightCase::Nonbinary ? load(0) : other;
    auto absolute = read("air.fast_fabs.f32", f32, {sum});
    Value *bias = load(1);
    if (mode == WeightCase::PoisonBias)
      bias = PoisonValue::get(f32);
    sum = b.CreateFMul(b.CreateFAdd(absolute, bias), factor);
  }
  auto amount = read("air.fast_saturate.f32", f32, {sum});
  if (mode != WeightCase::NoNSZ)
    amount->setHasNoSignedZeros(true);
  Value *result = amount;
  if (color) {
    Value *coeffs = UndefValue::get(rgb);
    for (unsigned i = 0; i < (mode == WeightCase::PartialColor ? 2 : 3); ++i)
      coeffs = b.CreateInsertElement(coeffs, load(i), b.getInt32(i));
    auto product = b.CreateFMul(splat(amount), coeffs);
    auto value = read("air.fma.v3f32", rgb, {product, splat(load(4)), Constant::getNullValue(rgb)});
    result = b.CreateExtractElement(value, b.getInt32(0));
    if (mode == WeightCase::OtherUse)
      result = b.CreateFAdd(result, amount);
    if (mode == WeightCase::Derivative)
      result = texture(result, false);
  }
  b.CreateRet(result);
  unsigned n = mullion::sparse::guard(*fn, true, mode != WeightCase::Disabled);
  if (verifyModule(m, &errs()))
    return false;
  bool accept = mode == WeightCase::Color || mode == WeightCase::Mask;
  return n == (accept ? 20u : 0u) && fn->size() == (accept ? 3u : 1u);
}

// Exercise the guard directly on binary32 encodings. Entries with either
// sign of infinity or NaN must take the original path, including when only
// one component in a vector of color coefficients is exceptional.
static bool
test_conditions() {
  using mullion::sparse::Condition;
  LLVMContext ctx;
  IRBuilder<> b(ctx);
  auto scalar = [&](uint32_t bits) { return ConstantExpr::getBitCast(b.getInt32(bits), b.getFloatTy()); };
  auto matches = [&](Condition guard, bool expected) {
    auto v = dyn_cast<ConstantInt>(guard.failed(b));
    return v && v->isOne() == expected;
  };
  auto one = scalar(0x3f800000u);
  for (auto bits : {0u, 0x80000000u, 1u, 0x80000001u, 0x3f800000u, 0xbf800000u,
                    0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u,
                    0xffc00000u, 0x7f800001u, 0xff800001u}) {
    auto x = scalar(bits);
    bool exceptional = (bits & 0x7f800000u) == 0x7f800000u;
    bool positive = bits != 0 && !(bits & 0x80000000u);
    if (!matches({Condition::Nonpositive, x}, positive || exceptional) ||
        !matches({Condition::Zero, x}, bits != 0))
      return false;
    uint32_t magnitude = bits & 0x7fffffffu;
    if (!matches({Condition::Reference, x}, exceptional || magnitude < 0x3f800000u))
      return false;
    for (unsigned lane = 0; lane < 3; ++lane) {
      Constant *coeff[3] = {one, one, one};
      coeff[lane] = x;
      if (!matches({Condition::Finite, ConstantVector::get(coeff)}, exceptional))
        return false;
    }
  }
  return true;
}

int
main() {
  if (!test_conditions()) {
    std::fprintf(stderr, "Failed mask guard classification\n");
    return 1;
  }
  for (auto mode : {TileCase::Empty, TileCase::Escaping, TileCase::Unbounded, TileCase::BadCutoff,
                    TileCase::UntrustedId, TileCase::NonzeroFallback, TileCase::Packed, TileCase::PackedNaN,
                    TileCase::SharedNaN, TileCase::FloatVector, TileCase::FloatMinusZero})
    if (!test_tile(mode)) {
      std::fprintf(stderr, "Failed tile elimination case %d\n", int(mode));
      return 1;
    }
  for (auto mode : {WeightCase::Disabled, WeightCase::Mask, WeightCase::TwoMasks, WeightCase::Unmasked,
                    WeightCase::Nonbinary, WeightCase::PoisonBias, WeightCase::MinusZero,
                    WeightCase::Color, WeightCase::NoNSZ, WeightCase::PartialColor,
                    WeightCase::OtherUse, WeightCase::Derivative})
    if (!test_weights(mode)) {
      std::fprintf(stderr, "Failed mask weight case %d\n", int(mode));
      return 1;
    }
  for (auto mode : {Variant::Masked, Variant::Implicit, Variant::ImplicitUser, Variant::UnknownFactor, Variant::Shared,
                    Variant::Store, Variant::MissingStage})
    if (!test(mode)) {
      std::fprintf(stderr, "Failed sparse mask case %d\n", int(mode));
      return 1;
    }
  return 0;
}
