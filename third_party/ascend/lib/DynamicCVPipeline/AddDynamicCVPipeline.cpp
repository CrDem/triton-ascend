/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/WalkResult.h"
#include "llvm/Support/Debug.h"
#include <atomic>
#include <cstdint>
#include <optional>
#include <thread>

#include "ascend/include/DynamicCVPipeline/AddControlFlowCondition.h"
#include "ascend/include/DynamicCVPipeline/AllocMultiCache.h"
#include "ascend/include/DynamicCVPipeline/AnalyzeDataFlow.h"
#include "ascend/include/DynamicCVPipeline/Common/BufferCountManager.h"
#include "ascend/include/DynamicCVPipeline/Common/LoopScheduleAttrs.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/EstimateCVPipelineCost.h"
#include "ascend/include/DynamicCVPipeline/Passes.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/Passes.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlockPass.h"
#include "ascend/include/DynamicCVPipeline/PreCheckAvailable.h"
#include "ascend/include/DynamicCVPipeline/ProtectTcbReuse.h"
#include "ascend/include/DynamicCVPipeline/RemoveAttributes.h"
#include "ascend/include/DynamicCVPipeline/SeparateMemoryFromComputePass.h"
#include "ascend/include/DynamicCVPipeline/SplitDataflowPass.h"
#include "ascend/include/DynamicCVPipeline/StandardizeOp.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include "DynamicCVPipeline/Common/FallbackHelper.h"
#include "DynamicCVPipeline/Common/TcbPoolUtils.h"

static constexpr const char *DEBUG_TYPE = "add-dynamic-cv-pipeline";
static constexpr unsigned MAX_RETRY_TIMES = 2;
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(X) LLVM_DEBUG(DBGS() << (X) << "\n")

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_ADDDYNAMICCVPIPELINE
#include "ascend/include/DynamicCVPipeline/Passes.h.inc"
} // namespace triton
} // namespace mlir

namespace {

static std::optional<int64_t> getErrorCode(ModuleOp moduleOp) {
  auto errCodeAttr =
      moduleOp->getAttrOfType<IntegerAttr>(CVPipeline::ERRCODE_ATTR);
  return errCodeAttr ? std::optional<int64_t>(errCodeAttr.getInt())
                     : std::nullopt;
}

//===----------------------------------------------------------------------===//
// Variant search
//===----------------------------------------------------------------------===//
// The pipeline is deterministic apart from one decision: the order the
// operations are linearised in, which ReorderOpsByBlockId makes and which
// ssbuffer.reorder_seed selects. Everything downstream -- where the blocks fall,
// where the barriers land, how deep the software pipeline gets -- follows from
// it, so running the pipeline once per seed and keeping the cheapest result is
// a search over genuinely different IR rather than over cosmetic orderings.
//
// The cost of the search is one full pipeline run per candidate, so it is off
// unless asked for. Candidates that fail are simply skipped: a variant that
// trips a downstream assumption sets the fallback attribute, and the search
// treats that as an infinitely expensive candidate rather than as an error.

constexpr const char *kVariantCountEnvVar = "TRITON_ASCEND_CV_VARIANTS";

/// Two totals this close to each other are treated as the same number.
///
/// The estimate is the larger of two bounds, and the resource bound does not
/// depend on how operations were grouped -- so once a candidate reaches it,
/// every other candidate that also reaches it scores identically, and the
/// search has nothing left to compare. Exact equality is the common case;
/// near-equality happens because the fusion factor rounds per block, and one
/// run had a candidate win by a single cycle out of half a billion. Neither is
/// a finding, so both are called a tie and decided on the second bound.
///
/// 0.0001 is deliberately tight. Widening it starts trading a real difference
/// in the leading bound for a difference in the trailing one, which is the
/// wrong way round.
constexpr int64_t kTieRelativeDenominator = 10000;

bool totalsAreTied(int64_t a, int64_t b) {
  const int64_t diff = a > b ? a - b : b - a;
  const int64_t scale = a > b ? a : b;
  return diff * kTieRelativeDenominator <= scale;
}

constexpr const char *kUBSlackEnvVar = "TRITON_ASCEND_CV_UB_SLACK_BYTES";

/// How much more Unified Buffer a candidate may hold live than the untouched
/// pipeline does, before the search discards it.
///
/// The search has no other way to know that a candidate cannot be built:
/// overrunning UB is diagnosed by the binary compiler, in a separate process,
/// after the whole of this compilation has finished. So an unbuildable
/// candidate looks perfectly healthy here and gets picked -- and it is the good
/// candidates that overrun, because the overlap they win is paid for by
/// materialising the values that cross each new block boundary. Estimate and
/// footprint are the same variable measured twice.
///
/// Measured against the baseline rather than against the capacity, and that is
/// the whole point. The absolute figure this model computes is not the one the
/// binary compiler enforces -- it multi-buffers again on top, aligns to banks,
/// adds temporaries later -- but every one of those applies to the baseline
/// too, so they cancel in a difference. What is left is the increment, which is
/// exactly the buffers the new cuts created, and that this model does know.
/// The baseline compiles by construction: it is what the pipeline emits with
/// none of this, and the search spends its first attempt on it.
///
/// Unset, it is derived rather than defaulted: the room a candidate may spend
/// is exactly what the baseline leaves unused, `capacity - peak(baseline)`,
/// both halves of which the estimate publishes. That is automatic on any
/// kernel -- a baseline that already fills the buffer yields zero and admits
/// nothing, which is the right answer and is what flash attention at 128x128
/// gives. Set, it overrides: 0 admits only candidates holding no more than the
/// baseline, 65536 lets one more score tile through.
constexpr const char *kStageSlackEnvVar = "TRITON_ASCEND_CV_STAGE_SLACK";

/// How much larger a software-pipeline buffer factor a candidate may carry than
/// the untouched pipeline does.
///
/// This guards the requiredBuffers factor of ssbuffer.iter_extension, not the
/// stage count -- the two are different numbers and only this one predicts a
/// module that will not build. When a producer and its consumer sit more stages
/// apart than there are buffers between them, the binary compiler refuses the
/// module for reading a buffer before its first write, and measured, the
/// untouched pipeline runs at 1 while every candidate refused for that reason
/// had gone to 2.
///
/// The stage count is deliberately NOT guarded. It costs time rather than
/// correctness -- a pipeline of N stages spends N iterations filling and
/// draining -- and the estimate charges that directly, so a candidate that buys
/// shorter dependency chains by adding stages pays for them in its own score.
/// Forbidding depth outright would also forbid the case where a long enough
/// loop amortises it, which is a real one on other kernels.
///
/// Defaults to zero, which is not a tuned value but the structural rule: the
/// factor is a small integer the pipeline chose, and a candidate that needs a
/// larger one has asked for a transformation the toolchain then refuses.
/// Nothing here scales with the kernel, so there is nothing to fit per kernel.
/// The variable only widens it.
std::optional<int64_t> getStageSlack() {
  static const std::optional<int64_t> slack = []() -> std::optional<int64_t> {
    const char *env = std::getenv(kStageSlackEnvVar);
    if (!env) {
      return std::nullopt;
    }
    int64_t value = 0;
    if (llvm::StringRef(env).getAsInteger(10, value) || value < 0) {
      llvm::errs() << "[" << DEBUG_TYPE << "] " << kStageSlackEnvVar << "='"
                   << env << "' is not a count; ignoring\n";
      return std::nullopt;
    }
    return value;
  }();
  return slack;
}

std::optional<int64_t> getUBSlackBytes() {
  static const std::optional<int64_t> slack = []() -> std::optional<int64_t> {
    const char *env = std::getenv(kUBSlackEnvVar);
    if (!env) {
      return std::nullopt;
    }
    int64_t value = 0;
    if (llvm::StringRef(env).getAsInteger(10, value) || value < 0) {
      llvm::errs() << "[" << DEBUG_TYPE << "] " << kUBSlackEnvVar << "='" << env
                   << "' is not a byte count; ignoring\n";
      return std::nullopt;
    }
    return value;
  }();
  return slack;
}

/// How far above the capacity the peak estimate is still taken at face value,
/// as a percentage of the capacity.
///
/// Below this the estimate is treated as describing the device: a candidate is
/// rejected on its peak alone, and the inventory only breaks ties. Above it the
/// peak is known to be wrong -- the baseline builds, so an estimate that puts
/// the baseline several times over the device is describing something else --
/// and the search additionally refuses to grow the inventory, which is the one
/// figure that is exact.
///
/// Twenty percent is a guess, and the variable exists because it is a guess. It
/// is also the dial to reach for when the search stops finding anything: raise
/// it and the inventory rule stops applying.
constexpr const char *kUBTrustPctEnvVar = "TRITON_ASCEND_CV_UB_TRUST_PCT";

int64_t getUBTrustPercent() {
  static const int64_t pct = [] {
    const char *env = std::getenv(kUBTrustPctEnvVar);
    if (!env) {
      return int64_t{20};
    }
    int64_t value = 0;
    if (llvm::StringRef(env).getAsInteger(10, value) || value < 0) {
      llvm::errs() << "[" << DEBUG_TYPE << "] " << kUBTrustPctEnvVar << "='"
                   << env << "' is not a percentage; using 20\n";
      return int64_t{20};
    }
    return value;
  }();
  return pct;
}

/// How many orderings to try. One or fewer means the ordinary single
/// compilation, which is what every build that does not ask for a search gets.
int getVariantCount() {
  const char *env = std::getenv(kVariantCountEnvVar);
  if (!env) {
    return 1;
  }
  int value = 0;
  if (llvm::StringRef(env).getAsInteger(10, value) || value < 1) {
    llvm::errs() << "[" << DEBUG_TYPE << "] " << kVariantCountEnvVar << "='"
                 << env << "' is not a positive number; ignored\n";
    return 1;
  }
  return value;
}

/// How many candidates the search scores at once.
///
/// The candidates are independent, so scoring them at once trades memory for
/// the sum of their run times. One, the default, is the historical serial
/// search, and it stays the path a search is debugged on: with one worker a
/// failure is the one the pipeline ran, and the report comes out in seed
/// order with nothing to replay. A number is a ceiling, not a request -- the
/// search caps it at the number of candidates, since an idle worker is a
/// worker that only costs to start.
constexpr const char *kVariantThreadsEnvVar = "TRITON_ASCEND_CV_VARIANT_THREADS";

int getVariantThreadCount() {
  const char *env = std::getenv(kVariantThreadsEnvVar);
  if (!env) {
    return 1;
  }
  int value = 0;
  if (llvm::StringRef(env).getAsInteger(10, value) || value < 1) {
    llvm::errs() << "[" << DEBUG_TYPE << "] " << kVariantThreadsEnvVar << "='"
                 << env << "' is not a positive number; ignored\n";
    return 1;
  }
  return value;
}

void restoreModuleFromBackup(ModuleOp moduleOp, ModuleOp moduleBackup) {
  Operation *moduleOperation = moduleOp.getOperation();
  Operation *backupOperation = moduleBackup.getOperation();

  moduleOperation->setLoc(backupOperation->getLoc());
  moduleOperation->setAttrs(backupOperation->getAttrs());
  if (moduleOperation->getPropertiesStorageSize() != 0) {
    moduleOperation->copyProperties(backupOperation->getPropertiesStorage());
  }
  moduleOp.getBodyRegion().takeBody(moduleBackup.getBodyRegion());
}

static inline void addPasses(OpPassManager &pm, bool outerMainLoop) {
  pm.addPass(createPreCheckAvailablePass());
  pm.addPass(createStandardizeOpPass());
  if (outerMainLoop)
    pm.addPass(createNormalizeOuterLoopPass(/*discoverMainLoop=*/true));
  pm.addPass(createPlanComputeBlockPass());
  pm.addPass(createComputeBlockOptPass());
  pm.addPass(createSplitDataflowPass());
  pm.addPass(createAnalyzeDataFlowPass());
  pm.addPass(createProtectTcbReusePass());
  pm.addPass(createAllocMultiCachePass());
  pm.addPass(createAddControlFlowConditionPass());
  pm.addPass(createSeparateMemoryFromComputePass());
  // Must precede createRemoveSsbufAttrPass(): the estimate is driven by the
  // ssbuffer.* attributes that pass strips.
  pm.addPass(createEstimateCVPipelineCostPass());
  pm.addPass(createRemoveSsbufAttrPass());
}

/// The result of one candidate: its score, or the reason it was not scored.
/// Everything here is a plain number, which is what makes the result safe to
/// hand back from a worker to the thread that ranks it.
struct VariantScore {
  int64_t seed = 0;
  bool accepted = false;
  int64_t cost = 0;
  int64_t second = 0;
  int64_t ubBytes = 0;
  /// The peak taken for one core at a time. These are what the guard reads:
  /// the binary compiler checks each core's function against its own Unified
  /// Buffer budget, so a candidate that fits on average and overruns on one
  /// core overruns.
  int64_t ubCube = 0;
  int64_t ubVector = 0;
  /// Most copies of any one buffer the pipeline needs at once. Diagnostic, but
  /// the one worth reading when two candidates differ: it is what reordering
  /// moves, and the footprint is proportional to it.
  int64_t ubCopies = 1;
  /// One aligned copy of every allocation, summed: what the IR actually holds.
  /// Exact, unlike the peaks, which is why it is the figure the last regime
  /// guards on and the one that breaks a tie between equal estimates.
  int64_t ubInventory = 0;
  int64_t ubCapacity = 0;
  int64_t depth = 0;
  int64_t stages = 0;
  /// Fingerprint of the IR this candidate produced; 0 when it produced none.
  uint64_t irHash = 0;
  int errCode = 0;
};

/// A fingerprint of the IR a trial produced, so that two seeds landing on the
/// same ordering can be told apart from two different orderings the estimate
/// happens to score alike.
///
/// Those two are the reasons a search finds nothing, and they call for
/// opposite work -- fix the generator, or teach the model what it is missing
/// -- so the report has to say which one happened. Without a fingerprint it
/// cannot: identical scores are what both look like from outside.
///
/// Taken over the module's body rather than the module operation, so that the
/// attributes the estimate leaves on the module stay out of it. Those are a
/// function of the IR, not part of it, and folding a score into the
/// fingerprint of the thing being scored would make the two counts agree by
/// construction.
///
/// Generic form, because an operation's pretty form can change without the
/// operation changing. Debug locations are off, as they are by default: two
/// orderings of the same operations carry the same locations in a different
/// place, which is not a difference in the IR.
///
/// Compared only against other fingerprints from the same search, so 64 bits
/// are ample and the value need not be stable across runs or builds.
uint64_t fingerprintIR(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  const OpPrintingFlags flags = OpPrintingFlags().printGenericOpForm();
  for (Operation &op : module.getBody()->getOperations()) {
    op.print(os, flags);
    os << '\n';
  }
  os.flush();
  return static_cast<uint64_t>(llvm::hash_value(llvm::StringRef(text)));
}

/// Load into the context everything a trial's PassManager would register on
/// its own, before the search fans out into threads.
///
/// PassManager::run starts by appending the pipeline's dependent dialects to
/// the context's registry and loading whichever of them are missing. That is
/// the one place a trial writes to state the other trials are reading: the
/// registry is not behind the context's locks, and neither is the table of
/// loaded dialects it feeds. The pipeline is fixed, so one pre-load of
/// everything it declares is enough; after it, each trial's PassManager finds
/// the registry already a superset of its own needs and leaves both
/// structures alone, and what the trials share is only the context's locked
/// state.
void prepareVariantSearchDialects(MLIRContext *context, bool outerMainLoop) {
  OpPassManager searchPM(ModuleOp::getOperationName());
  addPasses(searchPM, outerMainLoop);
  DialectRegistry dependentDialects;
  searchPM.getDependentDialects(dependentDialects);
  context->appendDialectRegistry(dependentDialects);
  for (StringRef name : dependentDialects.getDialectNames()) {
    context->getOrLoadDialect(name);
  }
}

/// Run the whole pipeline once for one seed, on a private copy of the
/// untouched input, and read back whatever the estimate wrote.
///
/// The trial is the unit the search parallelises: it clones, it builds the
/// pipeline, it scores, and it discards. The IR it works on never leaves the
/// thread that runs it, and the caller's module is never touched, which is
/// what makes several of them legal at once. The measurement is the one the
/// serial search took by hand: the total, the bound that decided ties, and
/// the two figures the baseline guards are written against.
VariantScore runVariantTrial(MLIRContext *context, ModuleOp moduleBackup,
                            bool outerMainLoop, int64_t seed, bool quiet) {
  VariantScore score;
  score.seed = seed;

  OpBuilder builder(context);
  ModuleOp attempt(moduleBackup->clone());
  attempt->setAttr(CVPipeline::kReorderSeed, builder.getI64IntegerAttr(seed));
  if (quiet) {
    // One marker for every pass in the trial, the estimate included: whatever
    // verbosity the environment asks for, a candidate being scored says
    // nothing. Only the clone carries it, so the compile of the winner that
    // follows the search reports as usual.
    attempt->setAttr(CVPipeline::kQuietTrial, builder.getUnitAttr());
  }

  PassManager trial(context, attempt.getOperationName());
  addPasses(trial, outerMainLoop);
  const bool ran =
      succeeded(trial.run(attempt.getOperation())) &&
      !CVPipeline::hasFallbackAttr(attempt);
  if (!ran) {
    auto codeAttr =
        attempt->getAttrOfType<IntegerAttr>(CVPipeline::ERRCODE_ATTR);
    // -1: the pipeline declined without saying why.
    score.errCode = codeAttr ? static_cast<int>(codeAttr.getInt()) : -1;
  } else {
    auto costAttr = attempt->getAttrOfType<IntegerAttr>(
        mlir::triton::kCVPipelineEstimatedCycles);
    if (!costAttr) {
      // -2: it compiled, but produced no estimate to rank it by.
      score.errCode = -2;
    } else {
      score.accepted = true;
      score.cost = costAttr.getInt();
      auto resourceAttr = attempt->getAttrOfType<IntegerAttr>(
          mlir::triton::kCVPipelineCostResource);
      auto recurrenceAttr = attempt->getAttrOfType<IntegerAttr>(
          mlir::triton::kCVPipelineCostRecurrence);
      // Falling back to the total itself makes every tie compare equal,
      // which is exactly the behaviour before the second bound existed.
      score.second =
          resourceAttr && recurrenceAttr
              ? std::min(resourceAttr.getInt(), recurrenceAttr.getInt())
              : score.cost;
      if (auto ubAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBPeak)) {
        score.ubBytes = ubAttr.getInt();
      }
      if (auto cubeAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBPeakCube)) {
        score.ubCube = cubeAttr.getInt();
      }
      if (auto vectorAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBPeakVector)) {
        score.ubVector = vectorAttr.getInt();
      }
      if (auto copiesAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBCopies)) {
        score.ubCopies = copiesAttr.getInt();
      }
      if (auto inventoryAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBBytes)) {
        score.ubInventory = inventoryAttr.getInt();
      }
      if (auto stageAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostPipelineStages)) {
        score.stages = stageAttr.getInt();
      }
      if (auto capAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostUBCapacity)) {
        score.ubCapacity = capAttr.getInt();
      }
      if (auto depthAttr = attempt->getAttrOfType<IntegerAttr>(
              mlir::triton::kCVPipelineCostPipelineDepth)) {
        score.depth = depthAttr.getInt();
      }
      // Taken here, on the thread that owns the clone and before the clone
      // goes: the fingerprint has to travel back as a number, like every
      // other field, because the IR it describes does not outlive this call.
      score.irHash = fingerprintIR(attempt);
    }
  }
  // The clone is the trial's, and its one reference is here: dropping it
  // releases the whole tree the pipeline built inside it.
  attempt->destroy();
  return score;
}

/// Publishes what the search decided onto the module, as the pass returns.
///
/// A destructor rather than four calls because this pass has three exits --
/// the unsupported-target check, the success return inside the retry loop, and
/// falling off the end after a fallback -- and an outcome that is recorded on
/// two of them is worse than useless: a missing row and a wrong row read the
/// same from a table. Being last also matters on its own. The fallback path
/// ends with restoreModuleFromBackup, which assigns the module's whole
/// attribute dictionary from a backup taken before any of this ran, so
/// anything written earlier is silently dropped; a destructor is the one place
/// guaranteed to be after it.
///
/// The fields are written as they are decided. Left alone, they describe a
/// compilation that was never asked to choose anything, which is what an
/// ordinary build is.
class SearchReport {
public:
  explicit SearchReport(ModuleOp module) : module(module) {}

  ~SearchReport() {
    OpBuilder builder(module.getContext());
    module->setAttr(CVPipeline::SEED_ATTR, builder.getI64IntegerAttr(seed));
    module->setAttr(CVPipeline::SEARCH_STATUS_ATTR,
                    builder.getI64IntegerAttr(status));
    module->setAttr(CVPipeline::VARIANTS_USABLE_ATTR,
                    builder.getI64IntegerAttr(usable));
    module->setAttr(CVPipeline::VARIANTS_TOTAL_ATTR,
                    builder.getI64IntegerAttr(total));
  }

  SearchReport(const SearchReport &) = delete;
  SearchReport &operator=(const SearchReport &) = delete;

  int64_t seed = -1;
  int64_t status = CVPipeline::SEARCH_NOT_REQUESTED;
  int64_t usable = 0;
  int64_t total = 0;

private:
  ModuleOp module;
};

} // namespace

// must collect all sub-passes since they now are not added to pipeline
void AddDynamicCVPipelinePass::getDependentDialects(
    DialectRegistry &registry) const {
  Base::getDependentDialects(registry);
  OpPassManager tempPM(ModuleOp::getOperationName());
  // StandardizeOp registers the dialects needed by NormalizeOuterLoop.
  addPasses(tempPM, /*outerMainLoop=*/false);
  tempPM.getDependentDialects(registry);
}

AddDynamicCVPipelinePass::AddDynamicCVPipelinePass(
    const AddDynamicCVPipelineOptions &options)
    : AddDynamicCVPipelineBase(options) {}

void AddDynamicCVPipelinePass::runOnOperation() {
  auto moduleOp = getOperation();
  OpBuilder builder(moduleOp.getContext());
  compileOn91095Flag = this->compileOn91095;
  const bool enableOuterMainLoop =
      static_cast<bool>(moduleOp->removeAttr(CVPipeline::kEnableOuterMainLoop));

  LDBG("Enter pass");
  moduleOp->removeAttr(CVPipeline::ERRCODE_ATTR);

  // Records the seed decision on the way out, whichever way out that is.
  SearchReport report(moduleOp);
  // Every line this pass prints carries it, so that a run over a suite of
  // kernels can be read: the search is the one part of the pipeline that
  // prints a conclusion, and a conclusion with no subject is unusable in a
  // log holding several hundred of them.
  const llvm::StringRef kernelName = CVPipeline::getKernelName(moduleOp);

  if (!compileOn91095Flag) {
    report.status = CVPipeline::SEARCH_UNSUPPORTED_TARGET;
    llvm::errs() << "Add-dynamic-cv-pipeline is only supported on 91095 now.\n";
    return;
  }
  ModuleOp moduleBackup(moduleOp->clone());

  // Try several orderings and keep the cheapest, when asked to. The winning
  // seed is compiled once more at the end with the estimate allowed to speak,
  // so the module that survives and the report that describes it are the same
  // compilation rather than two that happen to agree.
  //
  // The candidates are independent: each trial starts from the untouched
  // input and publishes only its score, so several of them may run at once
  // and the wall clock is the slowest candidate instead of the sum of them
  // all. The only state a trial shares with the others is the context -- the
  // IR it works on never leaves the thread that runs it -- and the dialect
  // pre-load below takes care of the one place a trial would still write to
  // it.
  const int variantCount = getVariantCount();

  // A caller that already knows which ordering it wants says so, and no search
  // runs -- not even if one was asked for. That is the point of the option: a
  // seed read from a table has to be compiled, not re-derived, or a replay is
  // not a replay. It is an option rather than an environment variable because
  // it names one compilation; the environment is process-wide and would leak
  // the seed of one kernel into the next.
  //
  // The attribute is set even for seed 0, although zero and absent mean the
  // same thing to the pass that reads it. Present-and-zero also shuts out
  // TRITON_ASCEND_REORDER_SEED, which absent would not, so "the table says
  // this kernel wants the untouched pipeline" survives a stray variable in the
  // environment.
  if (this->reorderSeed >= 0) {
    report.seed = this->reorderSeed;
    report.status = CVPipeline::SEARCH_SEED_SUPPLIED;
    moduleOp->setAttr(CVPipeline::kReorderSeed,
                      builder.getI64IntegerAttr(this->reorderSeed));
    llvm::errs() << "[" << DEBUG_TYPE << "] " << kernelName
                 << ": compiling the ordering supplied by the caller, seed "
                 << this->reorderSeed << "; no search";
    if (variantCount > 1) {
      llvm::errs() << ", although " << kVariantCountEnvVar << "="
                   << variantCount << " asked for one";
    }
    llvm::errs() << "\n";
  } else if (variantCount > 1) {
    prepareVariantSearchDialects(&getContext(), enableOuterMainLoop);

    // How many trials to score at once, capped at the number of candidates.
    //
    // Threads need the caller's context to have multithreading on, and this
    // pass cannot turn it on: MLIR refuses the change from inside a
    // multi-threaded execution context, which is where a pass runs. So the
    // flag is set where the context is built -- triton-opt has it on, and the
    // Python binding turns it on when kVariantCountEnvVar asks for a search.
    const int requestedThreads = getVariantThreadCount();
    const int threadCount = getContext().isMultithreadingEnabled()
                                ? std::min(requestedThreads, variantCount)
                                : 1;
    if (requestedThreads > 1 && threadCount == 1) {
      llvm::errs() << "[" << DEBUG_TYPE
                   << "]   scoring one candidate at a time: this MLIRContext"
                      " has multithreading off, so "
                   << kVariantCountEnvVar
                   << " was not set when it was built\n";
    }
    llvm::errs() << "[" << DEBUG_TYPE << "] " << kernelName
                 << ": variant search: trying " << variantCount
                 << " operation orderings";
    if (threadCount > 1) {
      llvm::errs() << " on " << threadCount << " thread(s)";
    }
    llvm::errs() << "\n";

    const std::optional<int64_t> ubSlack = getUBSlackBytes();
    const std::optional<int64_t> stageSlack = getStageSlack();
    SmallVector<VariantScore> scores(variantCount);

    {
      // Nothing a trial prints is worth reading: it describes IR that is
      // about to be discarded. Each clone is marked so that our passes report
      // nothing about it; what they raise through MLIR instead -- a pass
      // declining an ordering does it with an emitError -- arrives here.
      //
      // Installed before the workers start and removed after they join, so no
      // worker ever touches the context's handler list, and scoped to the
      // search, so the compile of the winner that follows reports normally.
      //
      // This used to point file descriptors 1 and 2 at /dev/null instead.
      // That silenced the whole process rather than this pipeline, and it
      // could not be made safe: any other save-and-restore overlapping the
      // window -- the CANN runtime, the profiler -- leaves the descriptors on
      // /dev/null for good, which loses the rest of the run's output and the
      // test results with it.
      //
      // quiet-variant-trials=false keeps it off, which is what a trial that
      // dies calls for: that is exactly when its diagnostics are worth
      // reading.
      std::optional<ScopedDiagnosticHandler> hush;
      if (this->quietVariantTrials) {
        hush.emplace(&getContext(),
                     [](Diagnostic &) { return llvm::success(); });
      }
      if (threadCount > 1) {
        // The workers are plain std::thread rather than a borrow from the
        // context's pool: that pool is sized for the machine, and how many
        // candidates are scored at once is a property of the search. (The
        // standalone llvm::ThreadPool has been removed from recent LLVM, so
        // the search carries its own tiny pool: a counter, a vector of
        // threads, and a join.)
        std::atomic<int64_t> nextSeed(0);
        SmallVector<std::thread> workers;
        workers.reserve(threadCount);
        for (int worker = 0; worker < threadCount; ++worker) {
          workers.emplace_back([&] {
            for (;;) {
              const int64_t seed = nextSeed.fetch_add(1);
              if (seed >= variantCount) {
                break;
              }
              scores[seed] =
                  runVariantTrial(&getContext(), moduleBackup,
                                  enableOuterMainLoop, seed,
                                  this->quietVariantTrials);
            }
          });
        }
        for (auto &worker : workers) {
          worker.join();
        }
      } else {
        for (int64_t seed = 0; seed < variantCount; ++seed) {
          scores[seed] =
              runVariantTrial(&getContext(), moduleBackup, enableOuterMainLoop,
                              seed, this->quietVariantTrials);
        }
      }
    }

    // The ranking is a function of the scores alone, so it runs here, in
    // seed order, no matter in which order the trials came back. The two
    // baseline guards are applied in this replay rather than inside the
    // trials: the baseline is seed 0's own numbers, which do not exist until
    // seed 0 is back, and in a parallel search the other trials are long
    // finished by then. Seed 0 always passes its own baseline, so the replay
    // makes exactly the comparisons the serial search made.
    int64_t bestSeed = -1;
    int64_t bestCost = 0;
    // The bound the total did not come from, for the winner. Used only to
    // separate candidates whose totals tie.
    int64_t bestSecond = 0;
    // Third key, after the total and the bound that separates equal totals.
    // Two candidates the model cannot tell apart are not equally safe: the one
    // holding fewer bytes gives the allocator less to place, and on flash
    // attention that was the whole difference between the ordering that builds
    // and the one that overruns -- both tied on the total, and the winner won
    // on a bound the report itself called not the constraint. Ordering by this
    // rejects nothing: it only chooses among candidates already equal on
    // everything the estimate claims to measure.
    int64_t bestInventory = 0;
    int64_t worstCost = 0;
    int64_t usable = 0;
    // How often the second bound was what decided. A search that never used it
    // was ordered by the total alone; one that used it often is running against
    // a wall the total cannot see past, which is worth knowing before trusting
    // the winner.
    int64_t tieBreaks = 0;
    // Counted apart from the above: a tie the second bound settled and a tie
    // the held bytes settled say different things about the model, and adding
    // them together would hide which of the two is doing the work.
    int64_t inventoryBreaks = 0;
    // How many different scores the candidates got. One means every ordering
    // that ranked looked identical to the estimate, which says where to look
    // next -- but not, on its own, where: either the generator is producing
    // one ordering under many seeds, or the estimate cannot see what separates
    // the orderings it was handed.
    //
    // Keyed on the pair, not on the total: since the second bound decides
    // ties, two candidates with the same total are no longer the same
    // candidate, and counting totals alone under-reports how much the search
    // can actually tell apart.
    llvm::DenseSet<std::pair<int64_t, int64_t>> distinctCosts;
    // How many different IRs those scores were taken on, which is what
    // separates the two cases above and so is the number to read first: a
    // search over one ordering is a generator that degenerated, while a
    // search over many orderings that all score alike is a model with nothing
    // to say about them.
    //
    // Counted over the same candidates as distinctCosts, so the two numbers
    // printed side by side are comparable: a candidate a baseline guard threw
    // out is in neither, and the rejection lines below account for it
    // instead.
    llvm::DenseSet<uint64_t> distinctIRs;
    // Candidates whose total was indistinguishable from the best so far. The
    // difference between "no ties happened" and "ties happened and none of
    // them was an improvement" is not visible from the winner alone, and the
    // two mean opposite things about whether the second bound is earning its
    // keep.
    int64_t tiedCandidates = 0;
    // Every accepted candidate, so that a winner rejected further down the
    // toolchain -- by the binary compiler running out of Unified Buffer, say,
    // which no pass here can foresee -- leaves the next choices on record
    // instead of sending the search back to the start.
    // Ordered by the first two, so the trailing fields are carried along rather
    // than compared: seed is unique and stages is a diagnostic.
    SmallVector<
        std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>>
        ranked;
    // Set by seed 0, the untouched pipeline. Candidates are judged against it.
    std::optional<int64_t> baselineDepth;
    // What a candidate's Unified Buffer figures may not exceed.
    //
    // Two figures, because they fail in opposite directions. The per-core peak
    // is modelled: live ranges are widened to whole blocks, views are followed,
    // buffers later passes fold away are counted, and copies in flight are
    // predicted from a staging decision taken long after this pass. The
    // inventory -- one aligned copy of every allocation -- is exact.
    //
    // So how much the peak is worth depends on how far it has already strayed,
    // and the guard has three regimes:
    //
    //   1. the baseline fits the device. The estimate is then describing
    //      something recognisable, and the rule is the device's own limit: a
    //      candidate may spend everything the baseline left unused and no
    //      more. The inventory only breaks ties.
    //   2. the baseline is over the capacity, but by less than
    //      TRITON_ASCEND_CV_UB_TRUST_PCT. Close enough to read as "this kernel
    //      fills the buffer", so the rule is the baseline's own peak: no
    //      candidate may hold more live than the untouched pipeline does.
    //   3. the baseline is far over. The baseline builds, so the peak is not
    //      describing this device at all and a limit derived from it means
    //      little in either direction. Here the exact figure earns its keep:
    //      on top of the peak rule, a candidate may not hold more
    //      allocations' worth of bytes than the baseline. That is the test
    //      that separates an ordering which builds from one that overruns on
    //      flash attention, where both peaks were byte-identical.
    //
    // The third regime is the strict one and it is deliberately the narrow
    // one: it applies only where the peak has already been shown to be
    // unusable. Raising TRITON_ASCEND_CV_UB_TRUST_PCT turns it off, which is
    // the thing to do when the search stops finding anything -- a candidate
    // that fails to build costs one compilation, and the report lists the
    // runners-up to try instead.
    //
    // TRITON_ASCEND_CV_UB_SLACK_BYTES moves whichever limits are in force.
    int64_t ubLimit = 0;
    int64_t ubInventoryLimit = 0; // zero: the inventory is not guarded
    int ubRegime = 0;             // zero: no capacity, so neither is
    if (scores[0].accepted) {
      baselineDepth = scores[0].depth;
      const int64_t baselinePeak =
          std::max(scores[0].ubCube, scores[0].ubVector);
      const int64_t capacity = scores[0].ubCapacity;
      const int64_t slack = ubSlack.value_or(0);
      if (capacity > 0) {
        const int64_t trusted = capacity + capacity * getUBTrustPercent() / 100;
        if (baselinePeak <= capacity) {
          ubRegime = 1;
          ubLimit = capacity + slack;
        } else if (baselinePeak <= trusted) {
          ubRegime = 2;
          ubLimit = baselinePeak + slack;
        } else {
          ubRegime = 3;
          ubLimit = baselinePeak + slack;
          ubInventoryLimit = scores[0].ubInventory + slack;
        }
      }
    }

    // Why the rejected candidates were rejected, counted by error code. A
    // search that keeps nothing is otherwise indistinguishable from one that
    // was never asked to do anything.
    SmallVector<std::pair<int, int64_t>> failures;
    auto countFailure = [&](int code) {
      for (auto &entry : failures) {
        if (entry.first == code) {
          ++entry.second;
          return;
        }
      }
      failures.push_back({code, 1});
    };

    for (int64_t seed = 0; seed < variantCount; ++seed) {
      VariantScore &score = scores[seed];

      // -3: it compiled and scored, but the Unified Buffer it needs does not
      // fit the device. Counted as a rejection rather than ranked, so the
      // summary shows how much of the search this threw away -- and if that is
      // most of it, the answer for this kernel is that the partition axis has
      // no room, which is worth seeing rather than inferring from a winner
      // that will not build.
      //
      // Seed 0 is exempt. It is the ordering the pipeline falls back to and it
      // demonstrably builds, so an estimate that puts it over the capacity is
      // wrong about the baseline rather than right about the device; throwing
      // it out would leave the search preferring a candidate to an ordering
      // that works. The line below says so when it happens, because then every
      // rejection here is suspect too.
      if (score.accepted && seed != 0 && ubLimit > 0 &&
          std::max(score.ubCube, score.ubVector) > ubLimit) {
        score.accepted = false;
        score.errCode = -3;
      }
      // -5: it holds more allocations' worth of Unified Buffer than the
      // untouched pipeline. Only in the third regime, where the peak above has
      // already been shown not to describe this device, and the exact figure is
      // all that is left to judge by.
      if (score.accepted && seed != 0 && ubInventoryLimit > 0 &&
          score.ubInventory > ubInventoryLimit) {
        score.accepted = false;
        score.errCode = -5;
      }
      // -4: the software pipeline was cut into more stages than the
      // baseline's, which the binary compiler refuses as a prologue that
      // reads a buffer before its first write.
      if (score.accepted && baselineDepth &&
          score.depth > *baselineDepth + stageSlack.value_or(0)) {
        score.accepted = false;
        score.errCode = -4;
      }

      if (!score.accepted) {
        countFailure(score.errCode);
        continue;
      }

      ++usable;
      if (seed == 0) {
        llvm::errs() << "[" << DEBUG_TYPE
                     << "]   baseline: unified buffer " << score.ubInventory
                     << " byte(s) held in " << score.ubCapacity
                     << "-byte per-core capacity, peak " << score.ubCube
                     << " on Cube and " << score.ubVector
                     << " on Vector, deepest multi-buffering x"
                     << score.ubCopies << "; buffer factor " << score.depth
                     << ", " << score.stages << " pipeline stage(s)."
                     << " Candidates may spend " << stageSlack.value_or(0)
                     << " more buffer factor(s); the stage count is not"
                        " guarded, since the fill and drain it costs are"
                        " charged in the estimate\n";
        // Which rule is in force, and why. Without this the rejections below
        // are unreadable: the same error code means "over the device" in one
        // regime and "over the untouched pipeline" in another.
        llvm::errs() << "[" << DEBUG_TYPE << "]   unified buffer guard: ";
        if (ubRegime == 0) {
          llvm::errs() << "off, the hardware profile names no capacity\n";
        } else if (ubRegime == 1) {
          llvm::errs() << "the baseline fits the device, so a candidate may"
                          " hold up to "
                       << ubLimit << " byte(s) live per core\n";
        } else if (ubRegime == 2) {
          llvm::errs() << "the baseline is over the capacity but within "
                       << getUBTrustPercent()
                       << "%, so a candidate may hold no more live than it"
                          " does, "
                       << ubLimit << " byte(s) per core\n";
        } else {
          llvm::errs() << "the estimate puts the baseline more than "
                       << getUBTrustPercent()
                       << "% over the capacity, so the peak does not describe"
                          " this device and the exact figure is guarded too:"
                          " a candidate may hold no more than "
                       << ubInventoryLimit << " byte(s) in total, and no more"
                                              " than "
                       << ubLimit << " byte(s) live per core. "
                       << kUBTrustPctEnvVar
                       << " raises the threshold and turns this off\n";
        }
      }
      distinctCosts.insert({score.cost, score.second});
      distinctIRs.insert(score.irHash);
      ranked.push_back({score.cost, score.second, score.ubInventory,
                        score.ubBytes, seed, score.stages});
      if (worstCost < score.cost) {
        worstCost = score.cost;
      }
      // Order by the total, and by the other bound only when the totals cannot
      // be told apart. The two bounds are not interchangeable -- the total is
      // still what the model claims the kernel costs -- so this never lets a
      // candidate with a worse total win.
      bool improves = bestSeed < 0;
      bool byTieBreak = false;
      bool byInventory = false;
      if (!improves) {
        if (totalsAreTied(score.cost, bestCost)) {
          ++tiedCandidates;
          if (totalsAreTied(score.second, bestSecond)) {
            improves = score.ubInventory < bestInventory;
            byInventory = improves;
          } else {
            improves = score.second < bestSecond;
            byTieBreak = improves;
          }
        } else {
          improves = score.cost < bestCost;
        }
      }
      if (improves) {
        bestSeed = seed;
        bestCost = score.cost;
        bestSecond = score.second;
        bestInventory = score.ubInventory;
        if (byTieBreak) {
          ++tieBreaks;
        } else if (byInventory) {
          ++inventoryBreaks;
        }
        llvm::errs() << "[" << DEBUG_TYPE << "]   seed " << seed << ": "
                     << bestCost << " cycles";
        if (byTieBreak) {
          llvm::errs() << " (tied on the total; won on the other bound at "
                       << bestSecond << ")";
        } else if (byInventory) {
          llvm::errs() << " (tied on both bounds; holds less unified buffer, "
                       << bestInventory << " byte(s))";
        }
        llvm::errs() << " (best so far)\n";
      }
    }

    // What the search concluded, for the seed table. Recorded here rather than
    // where the attribute is set below, because "none usable" is also a
    // conclusion and that branch sets no attribute.
    report.usable = usable;
    report.total = variantCount;
    report.seed = bestSeed;
    report.status = bestSeed < 0 ? CVPipeline::SEARCH_NONE_USABLE
                                 : (bestSeed == 0 ? CVPipeline::SEARCH_BASELINE_BEST
                                                  : CVPipeline::SEARCH_SEED_FOUND);

    llvm::errs() << "[" << DEBUG_TYPE << "] " << kernelName
                 << ": variant search: " << usable << " of " << variantCount
                 << " ordering(s) compiled";
    if (bestSeed >= 0) {
      llvm::errs() << ", keeping seed " << bestSeed << " at " << bestCost
                   << " cycles\n";
      llvm::errs() << "[" << DEBUG_TYPE << "]   " << distinctIRs.size()
                   << " distinct IR(s) scoring " << distinctCosts.size()
                   << " distinct estimate(s), worst " << worstCost
                   << " cycles; seed 0 is the untouched pipeline\n";
      // Only worth saying when the search had something to tell apart and did
      // not: with one candidate there is nothing to compare, and with several
      // scores the search did its job and the numbers already speak.
      if (usable > 1 && distinctCosts.size() == 1) {
        llvm::errs() << "[" << DEBUG_TYPE << "]   ";
        if (distinctIRs.size() == 1) {
          llvm::errs() << "every ranked ordering produced the same IR: the"
                          " seeds are collapsing onto one ordering, so there"
                          " was nothing here for the estimate to rank\n";
        } else {
          llvm::errs() << distinctIRs.size()
                       << " orderings differ in the IR but not in the"
                          " estimate: what separates them is something the"
                          " model does not charge for\n";
        }
      }
      if (tiedCandidates > 0) {
        llvm::errs() << "[" << DEBUG_TYPE << "]   " << tiedCandidates
                     << " candidate(s) tied with the best on the total, "
                     << tieBreaks << " of which won on the second bound and "
                     << inventoryBreaks
                     << " on holding less unified buffer";
        if (tieBreaks == 0 && inventoryBreaks == 0) {
          llvm::errs() << " -- so the ties were real and none of them had more"
                          " room than the incumbent, which is what to expect"
                          " when the best candidate already has the shortest"
                          " dependency chain";
        }
        llvm::errs() << "\n";
      }
      // Ordered the same way the search ordered them, so the runner-up is a
      // seed and not a re-run. Worth having because a winner can still be
      // refused by the binary compiler for something no pass here models --
      // Unified Buffer capacity being the case that has actually bitten.
      // One seed per distinct score. Many seeds reach the same pair -- 118 of
      // 200 tied on one run -- and listing five of those is five names for one
      // candidate, which is useless precisely when the list is needed: the
      // winner having been refused downstream, what is wanted is a *different*
      // candidate to try, not another spelling of the same one.
      llvm::sort(ranked);
      llvm::errs() << "[" << DEBUG_TYPE
                   << "]   best distinct score(s), in case the winner is"
                      " refused downstream:";
      int64_t shown = 0;
      for (size_t i = 0; i < ranked.size() && shown < 5; ++i) {
        if (i > 0 && std::get<0>(ranked[i]) == std::get<0>(ranked[i - 1]) &&
            std::get<1>(ranked[i]) == std::get<1>(ranked[i - 1])) {
          continue;
        }
        llvm::errs() << " " << std::get<4>(ranked[i]) << "("
                     << std::get<0>(ranked[i]) << "/" << std::get<1>(ranked[i])
                     << "/" << std::get<2>(ranked[i]) << "B held/"
                     << std::get<3>(ranked[i]) << "B peak/"
                     << std::get<5>(ranked[i]) << "st)";
        ++shown;
      }
      llvm::errs() << "  [seed(total/second bound/unified buffer held/peak"
                      " per core/pipeline stages)]\n";
    } else {
      llvm::errs() << ", none usable; compiling without a variant\n";
    }
    for (const auto &entry : failures) {
      llvm::errs() << "[" << DEBUG_TYPE << "]   rejected " << entry.second
                   << " with ";
      if (entry.first == -1) {
        llvm::errs() << "a pipeline failure and no error code\n";
      } else if (entry.first == -2) {
        llvm::errs() << "no estimate produced\n";
      } else if (entry.first == -3) {
        llvm::errs() << "a unified buffer peak above the " << ubLimit
                     << "-byte per-core limit\n";
      } else if (entry.first == -5) {
        llvm::errs() << "more unified buffer held than the baseline's "
                     << ubInventoryLimit << " byte(s), which is guarded"
                        " because the peak estimate for this kernel is too far"
                        " above the capacity to judge by\n";
      } else if (entry.first == -4) {
        llvm::errs() << "a larger software-pipeline buffer factor than the"
                        " baseline's "
                     << baselineDepth.value_or(0)
                     << ", which the binary compiler refuses as a prologue that"
                        " reads a buffer before its first write\n";
      } else {
        llvm::errs() << "error code " << entry.first << "\n";
      }
    }
    if (bestSeed < 0) {
      llvm::errs() << "[" << DEBUG_TYPE
                   << "]   reproduce one of them with"
                      " TRITON_ASCEND_REORDER_SEED=0 and no"
                      " TRITON_ASCEND_CV_VARIANTS to see the failure itself\n";
    }

    // Reset to the input and compile the winner for real, with the estimate
    // allowed to report. A search that found nothing leaves the seed unset,
    // which is the ordinary path.
    ModuleOp fresh(moduleBackup->clone());
    restoreModuleFromBackup(moduleOp, fresh);
    fresh->destroy();
    if (bestSeed >= 0) {
      moduleOp->setAttr(CVPipeline::kReorderSeed,
                        builder.getI64IntegerAttr(bestSeed));
    }
  } else {
    // Nothing named an ordering: no table supplied one, and no search was
    // asked for. The pipeline therefore compiles its own grouping, which is
    // the same thing seed 0 names everywhere else here -- so that is what the
    // report says.
    //
    // It used to leave the field at -1, which reads as "no idea what was
    // compiled" rather than "the baseline", and sent a -1 into the seed table
    // where a replay then treats it as no usable seed. The status attribute
    // still says SEARCH_NOT_REQUESTED, so the two halves of the answer stay
    // separable: the seed is what was compiled, the status is who chose it.
    report.seed = 0;
  }

  ScopedDiagnosticHandler handler(&getContext(), [&](Diagnostic &diag) {
    LLVM_DEBUG({
      // In debug mode, continue to other handlers, i.e. print to stderr
      return llvm::failure();
    });

    // otherwise prohibit any other handler
    return llvm::success();
  });

  std::optional<int64_t> lastErrCode = std::nullopt;
  bool tuplePreloadFailed = false;
  for (unsigned attempt = 0; attempt < MAX_RETRY_TIMES; ++attempt) {
    // restore() consumes the saved region bodies. Each attempt needs its own
    // snapshot, taken before changing buffer counts for the retry.
    CVPipeline::FallbackHelper fallback(moduleOp);
    if (attempt > 0) {
      BufferCountManager bufferCountManager(moduleOp);
      bufferCountManager.setBufferCount(BufferCountManager::DepType::IntraCore,
                                        2);
      bufferCountManager.setBufferCount(BufferCountManager::DepType::InterCore,
                                        1);
    }

    // Do not reuse pass instances or partially transformed IR on retry.
    PassManager pm(&getContext(), moduleOp.getOperationName());
    addPasses(pm, enableOuterMainLoop);

    // run passes in separate pm, instead of the pipeline to suppress reproducer
    auto result = pm.run(moduleOp);
    auto errCode = getErrorCode(moduleOp);
    if (succeeded(result) && !errCode.has_value() &&
        !CVPipeline::hasFallbackAttr(moduleOp)) {
      moduleBackup->destroy();
    }
    if (succeeded(result) && !errCode.has_value()) {
      if (tuplePreloadFailed) {
        CVPipeline::setFallbackAttr(moduleOp,
                                    CVPipeline::ERRCODE_TUPLE_PRELOAD_FAILED);
      }
      if (CVPipeline::canEnableDynamicPlan(moduleOp)) {
        moduleOp->setAttr("hivm.dynamic_plan", builder.getBoolAttr(true));
        if (CVPipeline::canEnableLoadBufferPool(moduleOp)) {
          moduleOp->setAttr("hivm.load_buffer_pool", builder.getBoolAttr(true));
        }
      }
      LDBG("Process successfully");
      return;
    }

    if (errCode == CVPipeline::ERRCODE_TUPLE_PRELOAD_FAILED) {
      if (attempt + 1 < MAX_RETRY_TIMES) {
        LDBG("Tuple-buffer failed; Retrying with tuple preload disabled.");
        tuplePreloadFailed = true;
        fallback.restore();
        moduleOp->removeAttr(CVPipeline::ERRCODE_ATTR);
        continue;
      }
      // Consume repeated retry requests instead of leaking code 3 to callers.
      errCode = CVPipeline::ERRCODE_FAILED;
    }

    lastErrCode = errCode;
    break;
  }

  int finalErrCode =
      lastErrCode ? static_cast<int>(*lastErrCode) : CVPipeline::ERRCODE_FAILED;
  if (!lastErrCode.has_value()) {
    moduleOp->emitWarning() << "[" << DEBUG_TYPE << "] "
                            << "Unexpected pass failure (no fallback attr "
                               "set); fallback to compilation without "
                               "dynamic CV pipeline.";
  } else if (*lastErrCode == CVPipeline::ERRCODE_IGNORED) {
    // This is an expected fallback: do not attach the full module IR.
    mlir::emitWarning(moduleOp->getLoc())
        << "[" << DEBUG_TYPE << "] "
        << "Kernel not applicable for dynamic CV pipeline "
           "(no matmul / already scope-optimized / unsupported "
           "pattern); falling back to standard compilation.";
  } else {
    moduleOp->emitWarning()
        << "[" << DEBUG_TYPE << "] " << "Pass failed (errcode=" << *lastErrCode
        << "); "
           "falling back to compilation without "
           "dynamic CV pipeline.";
  }

  restoreModuleFromBackup(moduleOp, moduleBackup);
  moduleBackup->destroy();
  moduleOp->setAttr(CVPipeline::ERRCODE_ATTR,
                    builder.getI32IntegerAttr(finalErrCode));
  LDBG("Process successfully");
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createAddDynamicCVPipelinePass(
    const AddDynamicCVPipelineOptions &options) {
  return std::make_unique<AddDynamicCVPipelinePass>(options);
}
