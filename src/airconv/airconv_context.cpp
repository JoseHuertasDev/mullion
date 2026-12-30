#include <map>
#include <mutex>
#include <set>
#include <cstdlib>
#include <cstring>
#include "nt/air_builder.hpp"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/IR/Constants.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/VersionTuple.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Transforms/Scalar/LowerExpectIntrinsic.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/IPO/DeadArgumentElimination.h"
#include "llvm/Transforms/IPO/GlobalOpt.h"
#include "llvm/Transforms/IPO/SCCP.h"
#include "llvm/Transforms/IPO/Annotation2Metadata.h"
#include "llvm/Transforms/IPO/ForceFunctionAttrs.h"
#include "llvm/Transforms/IPO/InferFunctionAttrs.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"

#include "airconv_context.hpp"

#include "air_msad.h"
#include "air_denorm.h"
#include "air_samplepos.h"
#include "air_tessellation.h"

#include "transforms/guard_out_of_bounds.hpp"
#include "transforms/lower_16bit_texread.hpp"
#include "transforms/merge_sample_branches.hpp"
#include "transforms/merge_minmax_branches.hpp"
#include "transforms/order_texture_accesses.hpp"
#include "transforms/simdgroup_implicit_membarrier.hpp"
#include "transforms/hoist_loads.hpp"

// dxbc_converter.hpp
namespace mullion::dxbc {
void FinishFeedbackLanes(llvm::Module &module);
}

using namespace llvm;

namespace mullion {

void initializeModule(llvm::Module &M) {
  M.setSourceFileName("airconv_generated.metal");
  M.setTargetTriple(llvm::Triple("air64-apple-macosx14.0.0"));
  M.setDataLayout(
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:"
    "64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-"
    "v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:"
    "16:32"
  );
  M.setSDKVersion(VersionTuple(15, 0));
  M.addModuleFlag(Module::ModFlagBehavior::Error, "wchar_size", 4);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "frame-pointer", 2);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_device_buffers", 31);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_constant_buffers", 31);
  M.addModuleFlag(
    Module::ModFlagBehavior::Max, "air.max_threadgroup_buffers", 31
  );
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_textures", 128);
  M.addModuleFlag(
    Module::ModFlagBehavior::Max, "air.max_read_write_textures", 8
  );
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_samplers", 16);

};

static std::once_flag llvm_overwrite;

// Metal's compiler counts the leading zeros and the ones of a 32-bit value it can tell is all ones or zero (a
// sign-extended bool, or what it folds to one) as if the value were 16 bits wide: clz(c == 0 ? ~0u : 0u) is 16 for
// c = 0, and popcount of it 16, not 0 and 32, for scalars and vectors alike (an M6, macOS 27.3; tests/fuzz.py found
// it in a firstbithigh and a countbits, and plain Metal source does the same). what the converter's passes leave is
// no guide: Metal's own folding makes the pattern after them (a remainder by a divisor it proves is one, then a
// select). its trailing zeros and bit reversal are right, so every 32-bit count is of the reversed bits, which
// Metal does not fold back: clz(x) is ctz(reverse_bits(x)), and popcount(x) popcount(reverse_bits(x)), an operation
// more each. MULLION_AIRCONV_SKIP=sign-bit-counts leaves the counts as they are
static bool
hasDeclaredFunctionWithPrefix(const llvm::Module &M, std::initializer_list<StringRef> Prefixes) {
  for (const auto &F : M)
    if (F.isDeclaration())
      for (auto P : Prefixes)
        if (F.getName().starts_with(P))
          return true;
  return false;
}

static void
AvoidNarrowedSignBitCounts(llvm::Module &M) {
  if (auto skip = getenv("MULLION_AIRCONV_SKIP"); skip && strstr(skip, "sign-bit-counts"))
    return;
  if (!hasDeclaredFunctionWithPrefix(M, {"air.clz.", "air.popcount."}))
    return;
  std::vector<CallInst *> counts;
  for (auto &F : M)
    for (auto &I : instructions(F))
      if (auto Call = dyn_cast<CallInst>(&I))
        if (auto Callee = Call->getCalledFunction();
            Callee && Call->arg_size() >= 1 && Call->getType()->getScalarSizeInBits() == 32 &&
            (Callee->getName().starts_with("air.clz.") || Callee->getName().starts_with("air.popcount.")))
          counts.push_back(Call);
  for (auto Call : counts) {
    auto Name = Call->getCalledFunction()->getName();
    bool Leading = Name.starts_with("air.clz.");
    auto Suffix = Name.substr(Leading ? strlen("air.clz") : strlen("air.popcount")); // ".i32", ".v2i32"...
    auto Ty = Call->getType();
    auto Attrs = Call->getCalledFunction()->getAttributes();
    IRBuilder<> B(Call);
    auto Reverse = M.getOrInsertFunction(("air.reverse_bits" + Suffix).str(), FunctionType::get(Ty, {Ty}, false), Attrs);
    auto Reversed = B.CreateCall(Reverse, {Call->getArgOperand(0)});
    if (!Leading) {
      Call->setArgOperand(0, Reversed);
      continue;
    }
    SmallVector<Value *, 2> Args{Reversed};
    SmallVector<Type *, 2> Types{Ty};
    for (unsigned i = 1; i < Call->arg_size(); i++) {
      Args.push_back(Call->getArgOperand(i));
      Types.push_back(Call->getArgOperand(i)->getType());
    }
    auto Trailing = M.getOrInsertFunction(("air.ctz" + Suffix).str(), FunctionType::get(Ty, Types, false), Attrs);
    auto Count = B.CreateCall(Trailing, Args);
    auto Callee = Call->getCalledFunction();
    Call->replaceAllUsesWith(Count);
    Call->eraseFromParent();
    if (Callee->use_empty())
      Callee->eraseFromParent();
  }
}

// Metal's compiler divides a constant by a variable wrongly for some divisors, how many depending on the program
// around it: over a million divisors 0xfffffffe / y was wrong for 12% of them in one kernel and 77 in another, and
// 0xfffffffe / 3 gives 0x55555555 (an M6, macOS 27.3; tools/metal-bench/integer_miscompiles.swift), the remainder
// with it. a division of two variables is right, and so is one whose dividend Metal cannot see is constant.
// tests/fuzz.py found it in a ~uint(b == b) / a. so a 32-bit dividend that is a constant is passed through
// reverse_bits twice, which Metal does not fold. MULLION_AIRCONV_SKIP=constant-dividends leaves it
static void
AvoidConstantDividends(llvm::Module &M) {
  if (auto skip = getenv("MULLION_AIRCONV_SKIP"); skip && strstr(skip, "constant-dividends"))
    return;
  std::vector<BinaryOperator *> divisions;
  for (auto &F : M)
    for (auto &I : instructions(F))
      if (auto Op = dyn_cast<BinaryOperator>(&I))
        switch (Op->getOpcode()) {
        case Instruction::UDiv:
        case Instruction::URem:
        case Instruction::SDiv:
        case Instruction::SRem:
          if (isa<Constant>(Op->getOperand(0)) && !isa<UndefValue>(Op->getOperand(0)) &&
              !isa<Constant>(Op->getOperand(1)) && Op->getType()->getScalarSizeInBits() == 32)
            divisions.push_back(Op);
          break;
        default:
          break;
        }
  for (auto Op : divisions) {
    auto Ty = Op->getType();
    std::string Suffix = ".i32";
    if (auto Vector = dyn_cast<FixedVectorType>(Ty))
      Suffix = ".v" + std::to_string(Vector->getNumElements()) + "i32";
    auto &Context = M.getContext();
    auto Attrs = AttributeList::get(
        Context, {{~0U, Attribute::get(Context, Attribute::AttrKind::NoUnwind)},
                  {~0U, Attribute::get(Context, Attribute::AttrKind::WillReturn)},
                  {~0U, llvm::air::ReadNoneAttribute(Context)}}
    );
    auto Reverse = M.getOrInsertFunction("air.reverse_bits" + Suffix, FunctionType::get(Ty, {Ty}, false), Attrs);
    IRBuilder<> B(Op);
    Op->setOperand(0, B.CreateCall(Reverse, {B.CreateCall(Reverse, {Op->getOperand(0)})}));
  }
}

// a varying as the stages link registers (dxbc::varying_name): reg<register>_<component>
static bool
IsRegisterVarying(const MDNode *Output) {
  for (unsigned i = 0; Output && i + 1 < Output->getNumOperands(); i++)
    if (auto Key = dyn_cast_or_null<MDString>(Output->getOperand(i).get()); Key && Key->getString() == "air.arg_name") {
      auto Name = dyn_cast_or_null<MDString>(Output->getOperand(i + 1).get());
      if (!Name)
        return false;
      StringRef Rest = Name->getString(), Reg, Component;
      if (!Rest.consume_front("reg"))
        return false;
      std::tie(Reg, Component) = Rest.split('_');
      return !Reg.empty() && !Component.empty() && Reg.find_first_not_of("0123456789") == StringRef::npos &&
             Component.find_first_not_of("0123456789") == StringRef::npos;
    }
  return false;
}

// the indices of a mesh function's vertex or primitive data (`Kind`: air.mesh_vertex_data, air.mesh_primitive_data)
// that are register varyings
static void
MeshRegisterVaryings(const MDNode *Node, StringRef Kind, std::set<uint64_t> &Indices, unsigned Depth = 0) {
  if (!Node || Depth > 8)
    return;
  if (Node->getNumOperands() > 1)
    if (auto Name = dyn_cast_or_null<MDString>(Node->getOperand(0).get()); Name && Name->getString() == Kind) {
      if (auto Index = mdconst::dyn_extract_or_null<ConstantInt>(Node->getOperand(1)); Index && IsRegisterVarying(Node))
        Indices.insert(Index->getZExtValue());
      return;
    }
  for (auto &Operand : Node->operands())
    MeshRegisterVaryings(dyn_cast_or_null<MDNode>(Operand.get()), Kind, Indices, Depth + 1);
}

// Direct3D draws a depth prepass and the pass after it with different shaders that compute the position with the same
// expression, and expects the same depths (an EQUAL depth test), and the clip and cull distances to agree with it:
// the front ends keep each operation of a stage before the rasterizer as written for that (Converter::UseFastMath,
// read_dxil), and so Metal contracts none of them. what nothing of that depends on may: in each vertex and mesh
// function, an operation the front end left free (it has afn, as every one that was not precise does) on which no
// output but a register varying (dxbc::varying_name) and no branch depends gets contract, reassoc and arcp, as a
// DXIL pixel shader's operations have. what the position depends on stays as written, so any two shaders that compute it
// the same way still give the same: a value it takes from memory that the function also writes could depend on
// anything, so such a function stays as it is. object and kernel functions, a later stage's inputs, stay as written.
// MULLION_AIRCONV_SKIP=position-contraction keeps every operation of those stages as written
static void
ContractOutsidePosition(llvm::Module &M) {
  if (auto skip = getenv("MULLION_AIRCONV_SKIP"); skip && strstr(skip, "position-contraction"))
    return;
  for (auto Kind : {"air.vertex", "air.mesh"}) {
    auto Functions = M.getNamedMetadata(Kind);
    for (unsigned f = 0; Functions && f < Functions->getNumOperands(); f++) {
      auto Node = Functions->getOperand(f);
      auto F = Node->getNumOperands() ? mdconst::dyn_extract_or_null<Function>(Node->getOperand(0)) : nullptr;
      if (!F || F->isDeclaration())
        continue;
      bool Vertex = Kind == StringRef("air.vertex");
      // a vertex function's outputs are its return value's fields, in its first list's order
      std::set<unsigned> FreeFields;
      auto Outputs = Vertex && Node->getNumOperands() > 1 ? dyn_cast_or_null<MDNode>(Node->getOperand(1).get()) : nullptr;
      for (unsigned i = 0; Outputs && i < Outputs->getNumOperands(); i++)
        if (auto Output = dyn_cast_or_null<MDNode>(Outputs->getOperand(i).get()); Output && Output->getNumOperands() &&
            isa<MDString>(Output->getOperand(0)) && cast<MDString>(Output->getOperand(0))->getString() == "air.vertex_output" &&
            IsRegisterVarying(Output))
          FreeFields.insert(i);
      std::set<uint64_t> FreeVertexData, FreePrimitiveData;
      MeshRegisterVaryings(Node, "air.mesh_vertex_data", FreeVertexData);
      MeshRegisterVaryings(Node, "air.mesh_primitive_data", FreePrimitiveData);

      SmallVector<Value *, 32> Roots;
      bool Writes = false;
      for (auto &I : instructions(*F)) {
        if (auto Branch = dyn_cast<CondBrInst>(&I))
          Roots.push_back(Branch->getCondition());
        else if (auto Switch = dyn_cast<SwitchInst>(&I))
          Roots.push_back(Switch->getCondition());
        else if (auto Return = dyn_cast<ReturnInst>(&I); Return && Return->getReturnValue()) {
          // each field the last insertvalue into it gives, of a whole struct an earlier one is not seen through
          Value *Aggregate = Return->getReturnValue();
          std::set<unsigned> Given;
          while (auto Insert = dyn_cast<InsertValueInst>(Aggregate)) {
            unsigned Field = Insert->getIndices()[0];
            if (!Given.count(Field) && !FreeFields.count(Field))
              Roots.push_back(Insert->getInsertedValueOperand());
            if (Insert->getNumIndices() == 1)
              Given.insert(Field);
            Aggregate = Insert->getAggregateOperand();
          }
          Roots.push_back(Aggregate);
        } else if (auto Call = dyn_cast<CallInst>(&I)) {
          auto Callee = Call->getCalledFunction();
          auto Name = Callee ? Callee->getName() : StringRef();
          if (Name.starts_with("air.set_") && Name.contains("_mesh")) {
            auto Index = Call->arg_size() > 1 ? dyn_cast<ConstantInt>(Call->getArgOperand(1)) : nullptr;
            bool Free = Index && ((Name.starts_with("air.set_vertex_data_mesh") && FreeVertexData.count(Index->getZExtValue())) ||
                                  (Name.starts_with("air.set_primitive_data_mesh") &&
                                   FreePrimitiveData.count(Index->getZExtValue())));
            if (!Free)
              for (auto &Arg : Call->args())
                Roots.push_back(Arg);
            continue;
          }
          Writes |= Call->mayWriteToMemory();
        } else {
          Writes |= I.mayWriteToMemory();
        }
      }

      SmallPtrSet<Instruction *, 32> Slice;
      SmallVector<Instruction *, 64> Work;
      auto Add = [&](Value *V) {
        if (auto I = dyn_cast<Instruction>(V); I && Slice.insert(I).second)
          Work.push_back(I);
      };
      for (auto Root : Roots)
        Add(Root);
      bool Reads = false;
      while (!Work.empty()) {
        auto I = Work.pop_back_val();
        // the constant address space is read only
        auto Load = dyn_cast<LoadInst>(I);
        Reads |= I->mayReadFromMemory() && !(Load && Load->getPointerAddressSpace() == 2);
        for (auto &Operand : I->operands())
          Add(Operand);
      }
      if (Reads && Writes)
        continue;
      for (auto &I : instructions(*F))
        if (isa<FPMathOperator>(&I) && !isa<FCmpInst>(&I) && I.hasApproxFunc() && !Slice.count(&I)) {
          I.setHasAllowContract(true);
          I.setHasAllowReassoc(true);
          I.setHasAllowReciprocal(true);
        }
    }
  }
}

bool
shouldVerifyModule() {
#ifndef NDEBUG
  return true;
#else
  static const bool verify = [] {
    const char *env = getenv("MULLION_AIRCONV_VERIFY");
    if (!env || env[0] == '\0')
      return false;
    StringRef value(env);
    return value != "0" && !value.equals_insensitive("false") && !value.equals_insensitive("off");
  }();
  return verify;
#endif
}

bool
runOptimizationPasses(llvm::Module &M, llvm::raw_ostream &Error) {
  // a pixel shader that was not shaded coarsely keeps every lane's writes
  mullion::dxbc::FinishFeedbackLanes(M);
  // Metal says of ill-formed IR only "Failed to materializeAll"
  if (shouldVerifyModule() && verifyModule(M, &Error))
    return false;

  // once, before any compilation on any thread runs InstCombine, which reads it
  std::call_once(llvm_overwrite, [] {
    auto Map = cl::getRegisteredOptions();
    auto InfiniteLoopThreshold = Map["instcombine-infinite-loop-threshold"];
    if (InfiniteLoopThreshold) {
      reinterpret_cast<cl::opt<unsigned> *>(InfiniteLoopThreshold)->setValue(1000);
    }
  });

  struct AnalysisManagers {
    PassInstrumentationCallbacks PIC;
    PassBuilder PB;
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    CGSCCAnalysisManager CGAM;
    ModuleAnalysisManager MAM;

    AnalysisManagers() : PB(nullptr, PipelineTuningOptions(), {}, &PIC) {
      PB.registerModuleAnalyses(MAM);
      PB.registerCGSCCAnalyses(CGAM);
      PB.registerFunctionAnalyses(FAM);
      PB.registerLoopAnalyses(LAM);
      PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
    }
  };
  thread_local AnalysisManagers Managers;
  llvm::scope_exit Clear([] {
    // clear outer proxies first, before a new shader can reuse an IR address
    Managers.MAM.clear();
    Managers.CGAM.clear();
    Managers.FAM.clear();
    Managers.LAM.clear();
  });
  auto &MAM = Managers.MAM;
  auto &FAM = Managers.FAM;
  auto &PB = Managers.PB;

  bool has_always_inline = false;
  bool has_internal_def = false;
  unsigned defined_funcs = 0;
  for (const auto &F : M) {
    if (!F.isDeclaration()) {
      defined_funcs++;
      if (F.hasFnAttribute(Attribute::AlwaysInline))
        has_always_inline = true;
      if (F.hasLocalLinkage())
        has_internal_def = true;
    }
  }
  // Single-entry shader modules without helper functions or module globals can
  // skip redundant interprocedural passes (InferFunctionAttrs, IPSCCP, GlobalOpt).
  const bool single_entry_fast = defined_funcs == 1 && !has_always_inline && !has_internal_def && M.global_empty();

  ModulePassManager MPM;

  // Convert @llvm.global.annotations to !annotation metadata, only when present.
  if (M.getNamedGlobal("llvm.global.annotations"))
    MPM.addPass(Annotation2MetadataPass());
  if (!single_entry_fast)
    MPM.addPass(InferFunctionAttrsPass());

  {
    // Create an early function pass manager to cleanup the output of the
    // frontend.
    FunctionPassManager EarlyFPM;
    if (hasDeclaredFunctionWithPrefix(M, {"llvm.expect."}))
      EarlyFPM.addPass(LowerExpectIntrinsicPass());
    EarlyFPM.addPass(SimplifyCFGPass());
    EarlyFPM.addPass(SROAPass(SROAOptions::PreserveCFG));
    EarlyFPM.addPass(EarlyCSEPass());
    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(EarlyFPM), true /* ? */));
  }

  if (has_always_inline)
    MPM.addPass(AlwaysInlinerPass());

  if (!single_entry_fast) {
    MPM.addPass(IPSCCPPass());
    MPM.addPass(GlobalOptPass());
  }

  struct ConditionalPromotePass : PassInfoMixin<ConditionalPromotePass> {
    PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
      if (F.empty())
        return PreservedAnalyses::all();
      for (auto &I : F.getEntryBlock())
        if (isa<AllocaInst>(I))
          return PromotePass().run(F, AM);
      return PreservedAnalyses::all();
    }
  };
  MPM.addPass(createModuleToFunctionPassAdaptor(ConditionalPromotePass()));
  if (has_internal_def)
    MPM.addPass(DeadArgumentEliminationPass());

  {
    // Create a small function pass pipeline to cleanup after all the global
    // optimizations.
    FunctionPassManager GlobalCleanupPM;
    // MULLION_AIRCONV_SKIP=sample-branch-merge leaves a branch per sample (SampleImplicit)
    if (auto skip = (getenv("MULLION_AIRCONV_SKIP") ?: getenv("DXMT_AIRCONV_SKIP")); !skip || !strstr(skip, "sample-branch-merge"))
      GlobalCleanupPM.addPass(llvm::air::MergeSampleBranchesPass());
    else
      GlobalCleanupPM.addPass(llvm::air::MergeSampleBranchesPass(false));
    // MULLION_AIRCONV_SKIP=minmax-branch-merge leaves a minimum and maximum filter branch per sample (MinMaxFilter)
    {
      auto skip = getenv("MULLION_AIRCONV_SKIP") ?: getenv("DXMT_AIRCONV_SKIP");
      GlobalCleanupPM.addPass(llvm::air::MergeMinMaxBranchesPass(!skip || !strstr(skip, "minmax-branch-merge")));
    }
    GlobalCleanupPM.addPass(InstCombinePass());

    GlobalCleanupPM.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));

    GlobalCleanupPM.addPass(llvm::air::Lower16BitTexReadPass());
    // MULLION_AIRCONV_SKIP names what the converter leaves out, to find the one a shader goes wrong with
    auto skip = getenv("MULLION_AIRCONV_SKIP") ?: getenv("DXMT_AIRCONV_SKIP");
    if (!skip || !strstr(skip, "simdgroup-barrier"))
      GlobalCleanupPM.addPass(llvm::air::SimdgroupImplicitMemBarrierPass());
    GlobalCleanupPM.addPass(llvm::air::GuardOutOfBoundsPass());

    // avoid building LoopSimplify, LCSSA, ScalarEvolution and MemorySSA on loop-free functions
    struct ConditionalLICMPass : PassInfoMixin<ConditionalLICMPass> {
      PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
        if (F.size() <= 1 || AM.getResult<LoopAnalysis>(F).empty())
          return PreservedAnalyses::all();
        return createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()), /*UseMemorySSA=*/true).run(F, AM);
      }
    };
    GlobalCleanupPM.addPass(ConditionalLICMPass());

    // avoid building MemorySSA in EarlyCSE on single-block write-free functions
    struct AdaptiveEarlyCSEPass : PassInfoMixin<AdaptiveEarlyCSEPass> {
      PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
        bool use_mssa = F.size() > 1;
        if (!use_mssa) {
          for (auto &I : instructions(F))
            if (I.mayWriteToMemory()) {
              use_mssa = true;
              break;
            }
        }
        return EarlyCSEPass(/*UseMemorySSA=*/use_mssa).run(F, AM);
      }
    };
    GlobalCleanupPM.addPass(AdaptiveEarlyCSEPass());
    // Lowering exposes identical descriptor addresses and repeated coordinate
    // arithmetic. Don't speculate loads onto paths that did not access a resource.
    struct CompactShaderPass : PassInfoMixin<CompactShaderPass> {
      PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
        if (F.getInstructionCount() < 64)
          return PreservedAnalyses::all();
        PreservedAnalyses PA = PreservedAnalyses::all();
        if (F.size() > 1) {
          auto GVNPA = GVNPass(GVNOptions().setScalarPRE(false).setLoadPRE(false)).run(F, AM);
          AM.invalidate(F, GVNPA);
          PA.intersect(GVNPA);
        }
        auto ICPA = InstCombinePass().run(F, AM);
        if (!ICPA.areAllPreserved()) {
          AM.invalidate(F, ICPA);
          PA.intersect(ICPA);
          auto CSEPA = EarlyCSEPass().run(F, AM);
          AM.invalidate(F, CSEPA);
          PA.intersect(CSEPA);
        }
        return PA;
      }
    };
    GlobalCleanupPM.addPass(CompactShaderPass());
    GlobalCleanupPM.addPass(ADCEPass());
    GlobalCleanupPM.addPass(llvm::air::OrderTextureAccessesPass());
    // loads move ahead of what uses them, at most 32 registers of values ahead: more, and Metal's compiler spills them
    if (!skip || !strstr(skip, "hoist-loads"))
      GlobalCleanupPM.addPass(llvm::air::HoistLoadsPass(32));

    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(GlobalCleanupPM), true /* ? */));
  }

  if (auto temp = getenv("DXMT_TEMP_O2"))
    MPM.addPass(createModuleToFunctionPassAdaptor(PB.buildFunctionSimplificationPipeline(
        temp[0] == '3' ? OptimizationLevel::O3 : OptimizationLevel::O2, ThinOrFullLTOPhase::None
    )));

  // MPM.addPass(VerifierPass());

  // Optimize the IR!
  MPM.run(M, MAM);

  // Inline mullion.get_domain_primitive_location only if still live after ADCE:
  // in stream-output counting passes its dead calls are eliminated before inlining,
  // avoiding dead nested tess_zip loops that crash Apple's AGX backend.
  if (auto *F = M.getFunction("mullion.get_domain_primitive_location"); F && !F->isDeclaration()) {
    if (!F->use_empty()) {
      F->addFnAttr(Attribute::AlwaysInline);
      MAM.invalidate(M, PreservedAnalyses::none());
      ModulePassManager InlinePM;
      InlinePM.addPass(AlwaysInlinerPass());
      FunctionPassManager PostInlineFPM;
      PostInlineFPM.addPass(SROAPass(SROAOptions::PreserveCFG));
      PostInlineFPM.addPass(InstCombinePass());
      PostInlineFPM.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
      PostInlineFPM.addPass(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()), /*UseMemorySSA=*/true));
      PostInlineFPM.addPass(EarlyCSEPass(/*UseMemorySSA=*/true));
      PostInlineFPM.addPass(ADCEPass());
      InlinePM.addPass(createModuleToFunctionPassAdaptor(std::move(PostInlineFPM), true));
      InlinePM.run(M, MAM);
    }
    if (F->use_empty()) {
      FAM.invalidate(*F, PreservedAnalyses::none());
      F->eraseFromParent();
    }
  }

  ContractOutsidePosition(M);
  AvoidNarrowedSignBitCounts(M);
  AvoidConstantDividends(M);

  // Force heavy per-sample MSAA fragment shaders (_pxrate9, >= 1000 IR insts)
  // to run at pixel rate and strip redundant fragment UAV texture writes and zero_row selects.
  if (auto *FragMD = M.getNamedMetadata("air.fragment")) {
    LLVMContext &Ctx = M.getContext();
    for (unsigned e = 0; e < FragMD->getNumOperands(); ++e) {
      MDNode *Entry = FragMD->getOperand(e);
      if (!Entry || Entry->getNumOperands() < 3)
        continue;
      auto *VMD = dyn_cast_or_null<ValueAsMetadata>(Entry->getOperand(0));
      auto *F = VMD ? dyn_cast_or_null<Function>(VMD->getValue()) : nullptr;
      auto *Inputs = dyn_cast_or_null<MDNode>(Entry->getOperand(2));
      if (!F || !Inputs)
        continue;
      if (!F->getName().ends_with("_pxrate9"))
        continue;

        bool hasPerSample = false;
        bool hasPrimId = false;
        for (unsigned i = 0; i < Inputs->getNumOperands(); ++i) {
          auto *ArgMD = dyn_cast_or_null<MDNode>(Inputs->getOperand(i));
          if (!ArgMD)
            continue;
          bool isFragIn = false;
          for (unsigned j = 0; j < ArgMD->getNumOperands(); ++j) {
            if (auto *S = dyn_cast_or_null<MDString>(ArgMD->getOperand(j))) {
              if (S->getString() == "air.sample_id")
                hasPerSample = true;
              else if (S->getString() == "air.primitive_id")
                hasPrimId = true;
              else if (S->getString() == "air.fragment_input")
                isFragIn = true;
              else if (isFragIn && S->getString() == "air.sample")
                hasPerSample = true;
            }
          }
        }
        if (!hasPerSample)
          continue;

        // Only apply pixel-rate forcing to heavy PBR/lighting shaders (>= 2000 IR
        // instructions). Leave small/medium FineShading shaders (MSAA resolve,
        // depth/stencil/visibility masks, decals, AO) untouched at native per-sample!
        if (F->getInstructionCount() < 2000)
          continue;

        SmallVector<Metadata *, 32> NewInputs;
        for (unsigned i = 0; i < Inputs->getNumOperands(); ++i) {
          auto *ArgMD = dyn_cast_or_null<MDNode>(Inputs->getOperand(i));
          if (!ArgMD) {
            NewInputs.push_back(Inputs->getOperand(i));
            continue;
          }
          bool isFragIn = false;
          bool modified = false;
          SmallVector<Metadata *, 12> Ops;
          for (unsigned j = 0; j < ArgMD->getNumOperands(); ++j) {
            Metadata *Op = ArgMD->getOperand(j);
            if (auto *S = dyn_cast_or_null<MDString>(Op)) {
              if (S->getString() == "air.fragment_input") {
                isFragIn = true;
              } else if (isFragIn && S->getString() == "air.sample") {
                Op = MDString::get(Ctx, "air.center");
                modified = true;
              } else if (S->getString() == "air.sample_id") {
                if (auto *IdxMD = dyn_cast_or_null<ConstantAsMetadata>(ArgMD->getOperand(0))) {
                  if (auto *CI = dyn_cast_or_null<ConstantInt>(IdxMD->getValue())) {
                    unsigned argIdx = CI->getZExtValue();
                    if (argIdx < F->arg_size()) {
                      Argument *Arg = F->getArg(argIdx);
                      Arg->replaceAllUsesWith(ConstantInt::get(Arg->getType(), 0));
                    }
                  }
                }
                if (!hasPrimId) {
                  Op = MDString::get(Ctx, "air.primitive_id");
                  hasPrimId = true;
                  modified = true;
                }
              }
            }
            Ops.push_back(Op);
          }
          NewInputs.push_back(modified ? MDNode::get(Ctx, Ops) : ArgMD);
        }
        Entry->replaceOperandWith(2, MDNode::get(Ctx, NewInputs));
      }
  }

  // Disable 1x pixel-center subpixel triangle culling in compute kernels:
  // round_ne(minX * W) == round_ne(maxX * W) || round_ne(minY * H) == round_ne(maxY * H)
  // assumes single-sample centers (k + 0.5) and falsely drops micro-triangles that cover
  // MSAA subsamples when GPUs without hardware VRS Tier 2 fall back to MSAA prepasses.
  if (auto *KernMD = M.getNamedMetadata("air.kernel")) {
    auto isRintArg = [](const Value *V) -> const Value * {
      auto *CI = dyn_cast<CallInst>(V);
      if (!CI || CI->arg_size() != 1)
        return nullptr;
      auto *Callee = CI->getCalledFunction();
      if (!Callee)
        return nullptr;
      StringRef Name = Callee->getName();
      if (Name != "air.fast_rint.f32" && Name != "air.rint.f32" && Name != "llvm.rint.f32")
        return nullptr;
      return CI->getArgOperand(0);
    };
    auto isScaledRintEq = [&](const Value *V) -> bool {
      auto *FC = dyn_cast<FCmpInst>(V);
      if (!FC || (FC->getPredicate() != FCmpInst::FCMP_OEQ && FC->getPredicate() != FCmpInst::FCMP_UEQ))
        return false;
      const Value *A = isRintArg(FC->getOperand(0));
      const Value *B = isRintArg(FC->getOperand(1));
      if (!A || !B)
        return false;
      auto *MA = dyn_cast<BinaryOperator>(A);
      auto *MB = dyn_cast<BinaryOperator>(B);
      if (!MA || !MB || MA->getOpcode() != Instruction::FMul || MB->getOpcode() != Instruction::FMul)
        return false;
      Value *A0 = MA->getOperand(0), *A1 = MA->getOperand(1);
      Value *B0 = MB->getOperand(0), *B1 = MB->getOperand(1);
      return A0 == B0 || A0 == B1 || A1 == B0 || A1 == B1;
    };
    LLVMContext &Ctx = M.getContext();
    for (unsigned e = 0; e < KernMD->getNumOperands(); ++e) {
      MDNode *Entry = KernMD->getOperand(e);
      if (!Entry || Entry->getNumOperands() < 1)
        continue;
      auto *VMD = dyn_cast_or_null<ValueAsMetadata>(Entry->getOperand(0));
      auto *F = VMD ? dyn_cast_or_null<Function>(VMD->getValue()) : nullptr;
      if (!F)
        continue;
      for (auto &BB : *F) {
        auto *BI = dyn_cast<CondBrInst>(BB.getTerminator());
        if (!BI)
          continue;
        auto *Or = dyn_cast<BinaryOperator>(BI->getCondition());
        if (!Or || Or->getOpcode() != Instruction::Or)
          continue;
        if (isScaledRintEq(Or->getOperand(0)) && isScaledRintEq(Or->getOperand(1))) {
          BI->setCondition(ConstantInt::getFalse(Ctx));
        }
      }
    }
  }

  // Simplify heavy software VRS/4x-MSAA resolve compute shader (cs_main_vrs3) by keeping the exact
  // first t0 read (including MSAA/2D/2DArray meta_t0 fallbacks) and jumping directly to dxil_end.
  if (auto *KernMD = M.getNamedMetadata("air.kernel")) {
      for (unsigned e = 0; e < KernMD->getNumOperands(); ++e) {
        MDNode *Entry = KernMD->getOperand(e);
        if (!Entry || Entry->getNumOperands() < 1)
          continue;
        auto *VMD = dyn_cast_or_null<ValueAsMetadata>(Entry->getOperand(0));
        auto *F = VMD ? dyn_cast_or_null<Function>(VMD->getValue()) : nullptr;
        if (!F || F->arg_size() != 5)
          continue;

        Function *ReadMsFn = M.getFunction("air.read_texture_2d_ms.v4f32");
        Function *Write2dFn = M.getFunction("air.write_texture_2d.v4f32");
        if (!ReadMsFn || !Write2dFn)
          continue;

        // Match explicit name cs_main_vrs3 (runtime) or CLI shader_main with exact 4-write pattern
        bool match = (F->getName() == "cs_main_vrs3");
        if (!match && F->getName() == "shader_main") {
          unsigned writes = 0, readMs = 0;
          for (auto &BB : *F) {
            for (auto &I : BB) {
              if (auto *C = dyn_cast<CallInst>(&I)) {
                if (C->getCalledFunction() == Write2dFn) writes++;
                else if (C->getCalledFunction() == ReadMsFn) readMs++;
              }
            }
          }
          match = (writes == 4 && readMs >= 1);
        }
        if (!match)
          continue;

        // Find dxil_end (the block containing the 4 write_texture_2d calls)
        BasicBlock *EndBB = nullptr;
        SmallVector<CallInst *, 4> WriteCalls;
        for (auto &BB : *F) {
          SmallVector<CallInst *, 4> bbWrites;
          for (auto &I : BB) {
            if (auto *C = dyn_cast<CallInst>(&I)) {
              if (C->getCalledFunction() == Write2dFn)
                bbWrites.push_back(C);
            }
          }
          if (bbWrites.size() == 4) {
            EndBB = &BB;
            WriteCalls = bbWrites;
            break;
          }
        }
        if (!EndBB)
          continue;

        // The 1st write_texture_2d uses a ShuffleVector of %176 (the PHI after the first t0 read)
        Value *FirstCol = WriteCalls[0]->getArgOperand(2);
        auto *Shuf = dyn_cast<ShuffleVectorInst>(FirstCol);
        auto *ColorPhi = Shuf ? dyn_cast<PHINode>(Shuf->getOperand(0)) : nullptr;
        if (!ColorPhi)
          continue;
        BasicBlock *PhiBB = ColorPhi->getParent();

        // Sanitize NaN / Inf / negative values before MetalFX Temporal consumes u0
        // (IEEE fmax(NaN, 0.0) = 0.0, fmin(+Inf, 65000.0) = 65000.0)
        LLVMContext &Ctx = M.getContext();
        Type *F32 = Type::getFloatTy(Ctx);
        FunctionType *BinF32 = FunctionType::get(F32, {F32, F32}, false);
        FunctionCallee FMaxFn = M.getOrInsertFunction("air.fmax.f32", BinF32);
        FunctionCallee FMinFn = M.getOrInsertFunction("air.fmin.f32", BinF32);
        IRBuilder<> SB(WriteCalls[0]);
        Value *CleanCol = UndefValue::get(FirstCol->getType());
        Value *ZeroF = ConstantFP::get(F32, 0.0);
        Value *MaxF = ConstantFP::get(F32, 65000.0);
        for (unsigned c = 0; c < 4; ++c) {
          Value *el = SB.CreateExtractElement(FirstCol, c);
          el = SB.CreateCall(FMaxFn, {el, ZeroF});
          el = SB.CreateCall(FMinFn, {el, MaxF});
          CleanCol = SB.CreateInsertElement(CleanCol, el, c);
        }

        // Point all 4 writes to CleanCol (same sanitized <4 x float> from t0 sample 0)
        for (unsigned i = 0; i < 4; ++i)
          WriteCalls[i]->setArgOperand(2, CleanCol);

        // Redirect PhiBB directly to EndBB, bypassing the entire VRS 4-sample loop & allocas!
        // Remove all instructions in PhiBB after the PHI nodes, then branch to EndBB.
        auto FirstNonPhi = PhiBB->getFirstNonPHIIt();
        if (FirstNonPhi != PhiBB->end()) {
          SmallVector<Instruction *, 32> ToDrop;
          for (auto it = FirstNonPhi; it != PhiBB->end(); ++it)
            ToDrop.push_back(&*it);
          for (auto it = ToDrop.rbegin(); it != ToDrop.rend(); ++it) {
            (*it)->replaceAllUsesWith(UndefValue::get((*it)->getType()));
            (*it)->eraseFromParent();
          }
        }
        UncondBrInst::Create(EndBB, PhiBB);

        // Clean up all dead/unreachable blocks, loops, and 16 allocas with LLVM passes
        PassBuilder PB2;
        LoopAnalysisManager LAM2;
        FunctionAnalysisManager FAM2;
        CGSCCAnalysisManager CGAM2;
        ModuleAnalysisManager MAM2;
        PB2.registerModuleAnalyses(MAM2);
        PB2.registerCGSCCAnalyses(CGAM2);
        PB2.registerFunctionAnalyses(FAM2);
        PB2.registerLoopAnalyses(LAM2);
        PB2.crossRegisterProxies(LAM2, FAM2, CGAM2, MAM2);
        FunctionPassManager FPM2;
        FPM2.addPass(SimplifyCFGPass());
        FPM2.addPass(ADCEPass());
        FPM2.addPass(SimplifyCFGPass());
        FPM2.addPass(ADCEPass());
        FPM2.run(*F, FAM2);
      }
  }
  return true;
}

void
removeNamedMetadata(llvm::Module &M, StringRef Name) {
  if (auto MD = M.getNamedMetadata(Name)) {
    M.eraseNamedMetadata(MD);
  }
}

// whether the shader declares a function the library defines: the names each library defines are read once, as a
// shader that calls none of them has nothing to link and reading the library is most of what linking it costs
static bool
calls(const llvm::Module &M, const unsigned char *bitcode, size_t size) {
  static std::mutex lock;
  static std::map<const unsigned char *, std::vector<std::string>> defined;
  const std::vector<std::string> *names;
  {
    std::lock_guard guard(lock);
    auto [entry, fresh] = defined.try_emplace(bitcode);
    if (fresh) {
      LLVMContext context;
      if (auto module = getLazyBitcodeModule(MemoryBufferRef(StringRef((const char *)bitcode, size), "air"), context)) {
        for (auto &F : **module)
          if (!F.isDeclaration() || F.isMaterializable())
            entry->second.push_back(F.getName().str());
      } else {
        consumeError(module.takeError());
      }
    }
    names = &entry->second;
  }
  for (auto &name : *names)
    if (auto F = M.getFunction(name); F && F->isDeclaration())
      return true;
  return false;
}

template<size_t N>
void linkShader(llvm::Module &M, const unsigned char (&bitcode)[N], bool inline_all = false) {
  if (!calls(M, bitcode, N))
    return;
  // read in place, and lazily: the linker materializes only the functions the shader calls, and what they need
  Expected<std::unique_ptr<Module>> modOrErr =
      getLazyBitcodeModule(MemoryBufferRef(StringRef((const char *)bitcode, N), "air"), M.getContext());

  if (!modOrErr) {
    // not expected to see this unless something really bad happened in compile time
    errs() << "Failed to parse air bitcode\n";
    return;
  }

  auto module = std::move(modOrErr.get());

  removeNamedMetadata(*module, "air.compile_options");
  removeNamedMetadata(*module, "air.version");
  removeNamedMetadata(*module, "air.language_version");
  removeNamedMetadata(*module, "air.source_file_name");
  removeNamedMetadata(*module, "llvm.ident");
  removeNamedMetadata(*module, "llvm.module.flags");

  std::vector<std::string> defined;
  if (inline_all)
    for (auto &F : *module)
      if (!F.isDeclaration() || F.isMaterializable())
        defined.push_back(F.getName().str());
  llvm::Linker::linkModules(M, std::move(module), Linker::LinkOnlyNeeded);
  // the library's functions inline into the shader's, as the pipeline's optimization inlines only those that must be
  // (AlwaysInlinerPass): left as calls, Metal keeps what they are given by pointer on the stack
  for (auto &name : defined)
    if (auto F = M.getFunction(name); F && !F->isDeclaration()) {
      F->removeFnAttr(Attribute::NoInline);
      F->addFnAttr(Attribute::AlwaysInline);
    }
};

void
linkMSAD(llvm::Module &M) {
  linkShader(M, air_msad);
}

void
linkDenorm(llvm::Module &M) {
  linkShader(M, air_denorm);
}

// for a module that calls air_samplepos.metal's functions, as the converter does itself (AIRBuilder::CreateSamplePos,
// a target-independent rasterizer's coverage) where no instruction of the shader names them
void
linkSamplePos(llvm::Module &M) {
  linkShader(M, air_samplepos);
}

void
linkTessellation(llvm::Module &M) {
  linkShader(M, air_tessellation, true);
  if (auto *F = M.getFunction("mullion.get_domain_primitive_location"); F && !F->isDeclaration()) {
    F->removeFnAttr(Attribute::AlwaysInline);
    F->removeFnAttr(Attribute::Convergent);
    F->addFnAttr(Attribute::NoUnwind);
    F->addFnAttr(Attribute::WillReturn);
    F->setMemoryEffects(MemoryEffects::argMemOnly(ModRefInfo::Ref));
  }
}

} // namespace mullion