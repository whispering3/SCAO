# Changelog

All notable changes to SCAO are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [0.3.0] — 2026-12-26

### Added
- **`normalize_factors` (experimental, default off)**: rescales each debiased
  curvature spectrum to unit mean eigenvalue before `S**(-1/4)`, making the
  preconditioner invariant to a global gradient rescaling and removing the
  layer-size coupling of the effective learning rate. It changes the
  effective step size and has no published benchmark yet; ablate before use.
- **`CITATION.cff` and `NOTICE`**: machine-readable citation metadata with
  the existing Zenodo DOI, and the copyright notice moved out of `LICENSE`.

### Fixed
- **Curvature EMA bias correction**: the dense EMAs start at `1e-4 * I`, but
  the debias divided by `(1 - rho**t)` as if they started at zero, amplifying
  the identity prior ~1000x at the first update (`rho=0.999`) so it dominated
  the spectrum. The decayed prior is now subtracted before debiasing, so the
  first update reflects the first observed curvature; an explicit damping
  floor caps `S**(-1/4)` in unobserved directions. **Behaviour change:**
  this changes early preconditioner behaviour versus 0.2.5, so existing
  benchmark numbers do not carry over automatically; re-benchmark against a
  matched AdamW baseline before making performance claims with 0.3.0.
- **Checkpoint robustness**: preconditioners and lookahead slow weights are
  keyed by stable parameter index instead of state-dict order, so a parameter
  without a gradient no longer shifts later keys; loading into a fresh
  optimizer recreates missing preconditioners instead of dropping them;
  preconditioner tensors are cloned snapshots; the diagonal bias factor is
  saved and restored. Legacy checkpoints still load.
- **License detection**: `LICENSE` is now the canonical Apache-2.0 text
  (appendix intact), so GitHub/SPDX tooling detects Apache-2.0 instead of
  `NOASSERTION`.

## [0.2.5] — 2026-11-13

### Fixed
- **Publication version**: advances the package version after confirming that
  `0.2.4` is already registered on PyPI, so the production-ready distribution
  can be uploaded without a version-collision rejection.

---

## [0.2.4] — 2026-11-12

### Added
- **Production readiness tooling**: added `scao-doctor`, a typed
  `SCAOConfig` API, split optional installation extras, and a reproducible
  `uv.lock` environment for Python 3.10–3.13.
- **Benchmark records**: `scao-preconditioner-bench --json` now produces
  machine-readable latency results for automated regression comparison.
- **Quality and support policy**: added core-library coverage enforcement,
  dependency reproducibility, security reporting, and user support guidance.
- **Experimental low-rank sketches**: enabled the opt-in
  `curvature_mode="low_rank"` path with checkpoint round-trip coverage. Dense
  curvature remains the default and recommended production path.

### Changed
- **Default-step latency**: the optimizer avoids host synchronizations for
  global and per-layer gradient norms unless an adaptive feature needs them.
- **Curvature refreshes**: spectral regularization remains on the device,
  avoiding `.item()` synchronization during CUDA preconditioner updates.
- **Safer defaults**: the maximum dense curvature block is now 2048 instead
  of 4096, reducing worst-case memory and eigendecomposition cost.

### Fixed
- **Fair QLoRA comparisons**: the 3B benchmark now runs AdamW and SCAO with
  the same LR, scheduler, seed, data, and update count, and reports when
  SCAO's preconditioner actually activates.
- **Safe default behavior**: disabled absolute gradient noise, sparsity, LARS,
  and lookahead by default; these features are opt-in pending workload-specific
  ablations.
- **QLoRA memory profile**: `scao_3b()` now uses int8 EMAs and 256-wide
  curvature blocks, avoiding full hidden-size squared curvature state per LoRA
  adapter.
- **Low-memory QLoRA profile**: added `scao_3b_low_memory()` with 128-wide
  blocks and less frequent curvature updates for memory-constrained GPUs.
- **One-sided LoRA curvature**: `factor_mode="wide"` retains curvature only
  for the wide side of rectangular LoRA matrices. The 3B QLoRA presets use it;
  the full two-sided mode remains the base optimizer default.
- **Wide-factor application path**: one-sided LoRA updates now cache their
  spectral correction between curvature refreshes and use `addmm` for the
  final low-rank update, reducing per-step temporary allocations while
  preserving the same preconditioned gradient.
- **Benchmark EMA ablation**: the QLoRA benchmark can now compare int8 and
  FP32 curvature EMA storage without overwriting records, making the
  throughput-versus-memory trade-off reproducible.
- **Stable dataset provenance**: QLoRA dataset fingerprints no longer change
  when an unrelated optimizer option changes between benchmark invocations.
- **AdamW update rule**: SCAO now applies its preconditioned gradient through
  AdamW moments, removing the two full-size Adan buffers from optimizer state.
  The supported path now uses AdamW moments exclusively.
- **Supported curvature path**: dense curvature EMA remains the default
  production path. The covariance-sketch path is explicitly opt-in and emits
  an experimental-use warning.
- **Reproducible benchmark records**: the QLoRA benchmark now saves per-run
  JSON with effective settings, environment metadata, dataset fingerprints,
  measurements, model revision, and a SCAO source fingerprint for ZIP-based
  executions without a Git checkout.
- **Hugging Face readiness suite**: benchmark controls now cover model scale,
  LoRA configuration, sequence length, and full versus wide factors. A paired
  JSON report generator and an H100 protocol are included for review evidence.
- **Trainer error handling**: scheduler construction now surfaces unexpected
  Transformers errors instead of silently replacing the configured optimizer.
- **Int8 update routing**: the curvature EMA update uses the optional compiled
  CUDA extension when available and otherwise retains a tested PyTorch
  fallback. Added the explicit `scao-build-cuda` build command.
- **PyTorch int8 fallback**: kept the quantization scale on the device during
  curvature refreshes, avoiding a host synchronization for each curvature
  block when the optional extension is unavailable.
- **Gradient consistency**: curvature and preconditioned updates now consume
  the same filtered/noised gradient.
- **Scale-aware noise**: optional `noise_relative=True` scales injected noise
  by effective-gradient RMS, avoiding a fixed noise magnitude that can dominate
  small LoRA gradients.
- **Dataset compatibility**: benchmark and example scripts now use the
  maintained `Salesforce/wikitext` dataset identifier instead of the legacy
  un-namespaced alias rejected by current Hugging Face clients.

---

## [0.2.3] — 2026-10-04

### Added
- **Triton JIT Acceleration**: Added OpenAI Triton kernels (`scao/cuda/triton_ops.py`) for GPU acceleration without requiring a precompiled C++/CUDA extension or host `nvcc` compiler.
- **Axolotl Integration**: Official native support for Axolotl fine-tuning framework (`optimizer: scao`) documented in README and verified with E2E tests.
- **Cross-Platform CI**: Added Windows runner (`windows-latest`) to GitHub Actions CI matrix to test DDP and file paths natively on Windows.
- **Python 3.13 Support**: Added Python 3.13 to CI test matrix.

### Changed
- **Modular Core Architecture**: Refactored `scao/optimizer.py` into focused, reusable modules while retaining compatibility with supported optimizer state.
  - `scao/filters.py`: Gradient filters (`_SparseGradFilter`, `_DynamicSparseFilter`), adaptive warmup, gSNR element-wise clipping, and lazy triggers.
  - `scao/presets.py`: Model scale presets (`scao_sub1b` through `scao_125b`).
  - `scao/optimizer.py`: Lean optimizer step loop and state management.
- **Strict CI Verification**: Removed `|| true` masking from `ruff` and `mypy` in CI workflows, enforcing zero-regression quality gates.
- **Repository Hygiene**: Removed legacy build directories and added `scao-*/` to `.gitignore`.

---

## [0.2.0] — 2026-04-28

### Added (SCAO v2)
- **Adaptive Warmup (R1)**: Event-driven exit from Phase 1 (Adam) to Phase 2 (Kronecker) based on gradient stability, saving up to 30% of training time.
- **Dynamic Sparsity (R2)**: Per-layer mask thresholds scaled by gradient energy to curvature ratio; preserves rank in embedding/attention layers while compressing MLPs.
- **Lazy Preconditioning (R3)**: Event-driven factor updates (cosine-similarity trigger) to maintain throughput on H100/A100 clusters.
- **gSNR Clipping (R4)**: Element-wise signal-to-noise ratio masks applied before updates to stabilize Foundation Model training.
- **Adaptive Rank (R5)**: Dynamic `k` selection proportional to layer activity and spectral mass.
- **Scale Presets**: New optimized configurations: `scao_3b`, `scao_7b`, `scao_40b`, and `scao_125b`.
- **Int8 EMA**: Curvature EMA representation that reduces stored-buffer memory by approximately 4x; evaluate numerical impact for each workload.
- **Asynchronous Preconditioning**: Background CUDA compute for factor updates to hide second-order overhead.

### Fixed
- **BFloat16 Robustness**: Enhanced numerical stability via float32 accumulation for all curvature statistics.
- **Memory Optimization**: Fixed VRAM spikes in block-diagonal preconditioning for massive (1024+) layers.
- **T4 Stability**: Validated 3B-parameter training on 16GB T4 GPUs (QLoRA).

---


## [0.1.0] — 2026-04-20

### Initial open-source release

#### Core optimizer (`scao.SCAO`)
- Two-phase training: Adam warmup → Kronecker-factored SCAO phase
- Adaptive rank selection via spectral mass threshold (`epsilon_sparse=0.05`)
- Sparse block-diagonal fallback for large layers (`max_precond_dim=4096`)
- Drop-in replacement for `torch.optim.AdamW` — identical training loop

#### Phase-transition stability (three critical fixes)
- **EMA bias correction**: `L/R` factors initialized as `ε·I` (not zero) to prevent
  rank-deficient first preconditioner application
- **50-step cosine blend ramp**: gradual transition from Adam gradient to preconditioned
  gradient prevents momentum disruption at the phase boundary
- **Adaptive Tikhonov regularization**: `eps = max(ε₀, 1e-4 · tr(L)/m)` scales
  regularization to actual curvature magnitude

#### Empirical results (WikiText-2, 838K-param GPT, 500 steps)
- SCAO: **12.03 PPL**, **827 tok/s** vs AdamW: 11.85 PPL, 537 tok/s
- **+54% throughput** over AdamW via amortized curvature updates
- PPL gap narrows from 4% (200 steps) to **1.5% (500 steps)**
- Lower AUC (2.854 vs 2.873) — SCAO has lower mean training loss across the full run

#### Infrastructure
- Full mixed-precision support (bfloat16, float16, float32)
- `torch.compile` compatible (hot-path fully traceable)
- FSDP / DDP compatible via `scao.distributed`
- HuggingFace `Trainer` integration via `scao.integrations.huggingface`
- Callback system for WandB, TensorBoard, console logging
- 32 optimizer tests + 27 profiling tests

---

## [0.1.1] — 2026-04-20

### Added

#### CUDA fused kernels (`scao/cuda/low_rank_ops.cu` — complete rewrite)
- **Tiled shared-memory GEMM kernels** (`tiled_AtB_kernel`, `tiled_AB_kernel`):
  16×16 tile blocking; eliminates redundant global-memory reads for Kronecker projections
- **Fused Kronecker preconditioner kernel** (`fused_kronecker_precond_kernel`, k ≤ 128):
  computes identity-correction `G + U_l @ (s·G_proj - G) @ U_r^T` in a single launch,
  avoiding materialisation of the intermediate `(m, n)` tensor
- **Int8 EMA update kernels** (`int8_ema_update_pass1/pass2`):
  dequantize → EMA blend → requantize in two fused CUDA passes
- **Bug fix**: original kernel had O(k·m²·n) complexity (each output thread recomputed
  entire `U^T @ G` projection); rewrite achieves correct O(k·m·n)
- **Multi-arch support**: added `sm_70` (V100), `sm_75` (T4/RTX 20xx),
  `sm_86` (RTX 30xx/A40), `sm_90` (H100 SXM) to nvcc gencode list

#### Int8 EMA curvature accumulators
- `SCAO(..., use_int8_ema=True)` — new flag (default `False`, fully backward-compatible)
- Curvature factors `L_ema`, `R_ema` stored as int8 + per-tensor float32 scale
  (symmetric quantisation: `scale = max(|x|) / 127`)
- **~4× EMA memory reduction**: e.g. for d_model=768 each factor compresses
  768²×4 B = 2.25 MB → ~566 KB + 4 B scale
- Eigendecomposition still runs in float32 (dequantised on-the-fly)
- Full `state_dict` / `load_state_dict` support for both fp32 and int8 paths
- `SparsePreconditioner.memory_bytes()` reports correct int8 footprint
- New helpers in `scao/utils.py`: `quantize_sym_int8()`, `dequantize_sym_int8()`

#### 125M / 350M benchmark infrastructure
- `scao_int8` variant added to `gpt_scale_benchmark.py`
- New convenience script `scripts/bench_125m_350m.py`:
  runs AdamW vs SCAO vs SCAO-int8 at both scales, prints summary table with
  vs-AdamW throughput delta and int8 memory savings, writes
  `results_125m_350m.csv`, curves CSV, and `report_125m_350m.txt`
- Added `--seq_len` flag for CPU smoke tests
- **CPU smoke test results** (5 steps, batch 2, seq_len 64, seed 42):
  - 125M: SCAO 46.75 PPL vs AdamW 63.03 (−25.8%); int8 EMA saves 36.7% memory with zero PPL loss
  - 350M: int8 EMA saves 36.7% memory (8.83→5.59 GB) with zero PPL loss

### Planned
- Full GPU convergence benchmarks at 125M–350M (≥5k steps)
- Evaluation at 1B+ parameter scale
