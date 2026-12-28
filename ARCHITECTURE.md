<p align="center">
  <img src="mars4.svg" alt="Mars v4 Logo" width="140" />
</p>

<h1 align="center">Mars v4 — Architecture, Systems &amp; Author-Reported Performance</h1>

<p align="center">
  <strong>Research preview — preliminary, author-reported results; not independently verified.</strong><br/>
  A <code>32,666</code>-parameter native-<em>S</em><sup>2</sup> spinor engine (<code>L2_MarsV4_H4_Synthesis</code>, spec 4, <code>LOMG</code> v11)<br/>
  Bundled checkpoint: <code>weights/marsv4_champion.mars</code> = <code>130,680 B</code> FP32 (<code>127.6 KiB</code>)<br/>
  Derived (not on-disk) quantization targets: <code>63.80 KiB</code> Q1.15 / <code>31.90 KiB</code> INT8
</p>

---

> **Status and scope**
> - This document summarizes the implementation and **author-reported** measurements. It is not a complete mathematical specification or a peer-reviewed paper: there are no component ablations, no published derivations/citations for the named constructs, and no raw match/benchmark logs, harnesses, or reproducibility receipts in the repository.
> - All match, Elo, throughput, optimization, and training numbers are **author-reported**, single-run examples without published variance, repetition, clock/power, or measurement protocols. A CPU/NEON self-test CI workflow is checked in (`.github/workflows/ci.yml`), but it does not run CUDA GPU tests, matches, or benchmarks, and no CI result or independent audit backs the match/training claims. See [README.md](README.md) for the full claim caveats, dataset/leakage analysis, and quickstart.
> - **Validation has no clean/test split:** the last 4,000 rows of the main EGD4 file are an internal selection tail used for `_best.mars`; the tail and `val_l22_clean` have 96.0%/95.7% ±1-ply lineage adjacency to training; `val_l22_dagger_1k` is **not held out** (971/1,000 D4 overlap); labels are sparse (37.16% of legal cells are `-128`). See [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md) and [tools/audit_dataset.py](tools/audit_dataset.py).
> - **No quantized runtime ships:** Q1.15/INT8 sizes are derived byte counts; the quantized parity arms are CPU FP64 simulations with the actual FP32 CPU runtime included as a reference, and this does not establish equivalence to a quantized runtime.
> - **License:** custom source-available **MITNC-1.0**, not MIT and not OSI-approved; includes anti-Anthropic/affiliate, TDM reservation, and derivative/benchmark flow-down terms, with no governing law and unresolved third-party provenance. Not legal advice. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), [SECURITY.md](SECURITY.md), and [MODEL_CARD.md](MODEL_CARD.md).

---

## 1. Design Philosophy

Mars v4 (`L2_MarsV4_H4_Synthesis`, 32,666 parameters) explores physics-inspired continuous dynamics on the unit sphere $S^2$ with a D4-equivariant spine:

1. **D4-equivariant construction (approximate in floating point, not exact):** Spatial operators, region mappings, and readouts are built to respect the 8-element dihedral symmetry group $D_4$ of the $8 \times 8$ board. Measured deviations are nonzero and platform/weight-specific: the CPU/Metal self-test measured `max|dV| = 0.00e+00`, `max|dM| = 1.79e-07`, `max|dLogit| = 2.29e-05` on one fixed board; author-reported CUDA values are of order `1e-7` to `1e-5` (e.g., `max|dV| = 2.38e-7`, `max|dM| = 1.49e-7`, `max|dPol| = 4.77e-7`). These are observed tolerances, not exact guarantees, and no universal bound is established.
2. **$S^2$-preserving LLG parameterization (analytic in exact arithmetic; approximate on hardware):** Hidden features are $H = 24$ unit spinors per square ($\mathbf{s}_{i,h} \in S^2$, $D = 72$ floats/square) updated by a Cayley–Möbius Landau–Lifshitz–Gilbert (LLG) integrator without LayerNorm. The maps preserve unit norm analytically; a CPU FP64 synthetic 128-tick test measured `||norm|-1| = 2.22e-16` (other author-reported runs quoted ~`2.43e-13`). The actual FP32/Metal runtime runs in lower precision, and Metal shaders cast intermediate LLG outputs to half precision; no Metal runtime norm/error test is included, so machine-precision unitarity does **not** hold on the deployed paths.
3. **Fixed analytical geometry and ray-gauge links (zero learned parameters):** Long-range Othello geometry uses 11 fixed analytical Green's operators plus 3 pairwise-disjoint 2-bit matter-screened ray-gauge links computed in SWAR bitboards at Layer 0. Their names ("Hopf", "Kadanoff", "Jacobi-whitened") are not tied to published derivations or ablations in this repository; no claim of optimality is made.
4. **Weight-tied PDE depth and unburied macro hierarchy:** Two micro-stage weight sets are iterated over $K_1 + K_2 = 3 + 6 = 9$ ticks separated by a 2-level Kadanoff V-cycle ($64 \to 17 \to 64$), followed by a 15-region front macro-spinor PDE ($K_m = 4$ ticks) feeding thin, decoupled value, margin, and policy heads (`0%` buried MLP). The parameter count matches the checkpoint header (32,666); the subcomponent breakdown in §2 is author-provided and rounded, not a full derivation.
5. **Quantization is simulated, not implemented as a runtime:** The network's bounded $S^2$ states motivated quantization experiments, but **no Q1.15 or INT8 engine/kernel/artifact ships**. The derived sizes are `65,332 B` (63.80 KiB) at 2 B/parameter and `32,666 B` (31.90 KiB) at 1 B/parameter; the actual checkpoint is 130,680 B FP32. Probe-400 simulation via the CPU FP64 routine gave MAE 0.350 (FP32 simulation), 0.350 (Q1.15 simulation), and 0.349 (INT8-weight/Q1.15-state simulation), with Top1 43.2% (FP32) vs 42.8% (INT8) and Near 63.5% vs 63.0%; Q1.15 max norm error was about `3e-5`. This is not equivalence between runtimes, and "virtually zero accuracy loss" is not supported beyond that probe MAE.

---

## 2. Neural &amp; Mathematical Architecture

```text
  64-Bit SWAR Bitboard (my, opp)
      │
      ▼
  [Layer-0 SWAR Hopf PDE]  (0 params)
      │  • 18 structural features/sq: legality, flips, rays, 2D stability,
      │    odd/even empty-region parity & log-size, 1-ply opponent mobility/corner/max-flip,
      │    stability gain, frontier & potential-mobility deltas, exclusive moves, edge wedges
      │  • 3 pairwise-disjoint 2-bit ray-gauge links (d >= 2): opp-screened, my-screened, bichrome
      │  • Phase vector phi[13]: quadratic empty basis [1, u, u^2] + 10 discrete parity/region/corner signals
      ▼
  [S^2 Spinor Embedding]  ->  S_0 [64, H=24 x S^2 (D=72)]
      │  • Pre-folded tile[3] + D4-orbit[10] table + linear Hopf[18 -> 72] -> unit normalize per head
      ▼
  [Micro Stage 0: K1 = 3 weight-tied ticks]
      │  Each tick:
      │   (a) Spinor Attention (24 heads, 64x64):
      │       z_{ij}^{(h)} = beta_h * (s_i^T M_{qk}^{(h)} s_j) + E_full^{(h)}[i,j] + w_g^{(h)}[gauge(i,j)]
      │       where M_{qk} = a*I + b*(n n^T) + [w]_x  (uniaxial + Dzyaloshinskii–Moriya antisymmetric term)
      │       B_attn = V_h * sum_j softmax_j(z_{ij}) s_j   -->  S_mid = LLG(S, B_attn; omega_a, gamma_a)
      │   (b) Axial Reaction MLP (shared across squares; hidden width 48, R_ax = 16):
      │       ax = P_in_mid @ S_mid + P_in_s0 @ S_0   (dual-stream 144 = 2x72 -> 16)
      │       dn = ax + W_dn @ SiLU(W_up @ ax + b_up) + b_dn   (16 -> 48 -> 16)
      │       B_mix = Q_out @ dn + b_out  (16 -> 72)  -->  S_next = LLG(S_mid, B_mix; omega_m, gamma_m)
      ▼
  [2-Level Kadanoff V-Cycle (64 -> 17 -> 64)]
      │  • SO(3) Cayley-rotated restriction into 15 geometric regions (4 Q_in, 4 Q_out, 4 Edge, 2 Diag, 1 Center)
      │    using untied 6-slot corner subring + global legal mean M_leg + global mean M_glb
      │  • 7-channel prolongation back to 64 squares -> S = LLG(S, B_vc; omega_vc, gamma_vc)
      ▼
  [Micro Stage 1: K2 = 6 weight-tied ticks]
      │  • Identical Attention + Axial Reaction LLG structure (second weight set)
      ▼
  [SO(3) Kadanoff Restriction (64 -> 15 regions)]  ->  M_raw [15, 72]
      │  • Also extracts 16 pre-macro regional coherence norms ||M_raw|| (4 head groups x 4 region types)
      ▼
  [Unburied Front 15-Region Macro-Spinor LLG PDE: Km = 4 weight-tied ticks]  ->  M_fin [15, 72]
      │  • 15x15 attention over 44 D4-equivariant directed region-pair orbits
      │  • Phase-conditioned macro reaction MLP (144 + phi[13] -> 12 -> 32 -> 12 -> 72) -> S^2 LLG
      ▼
  [Decoupled Thin Readouts (0% buried MLP)]
      ├── Value &amp; Disc Margin (val_feat = 664: 6x72 means + 3x72 stds + 16 ||M_raw||)
      │     • u_val = V_thin[4 x 664] @ z  -> phase-bilinear + 1D phase FiLM-SiLU residual -> tanh(v)
      │     • u_mar = V_mar[2 x 664]  @ z  -> pure phase-bilinear disc margin head         -> tanh(m)
      └── Policy &amp; Legality (pol_hid = 16, shared basis B_pol[32 x 72])
            • Dual-context M_raw / M_fin per-region-type blend gates alpha_reg[4 x 16]
            • Value-to-policy global feedback (W_pmfin @ u_val) + 5 direct Hopf skips + phase FiLM gain
            • Saturating pure-spinor legality barrier: logit_i -= alpha_leg * softplus(-z_leg(S_i, phi[0..2]))
```

The reaction MLP dimension in the H4 path is **dual-stream 144 (= 2×72) → 16 → 48 → 16 → 72** (the 48-wide hidden layer is a 3×16 MMA tile). Older source comments that say `72 -> 16 -> 56 -> 16 -> 72` or `64 -> 18 -> 64` are stale.

### Cayley–Möbius $S^2$ LLG Integrator (as implemented)

Given a unit spin $\mathbf{s} \in S^2$, effective field $\mathbf{B} \in \mathbb{R}^3$, precession rate $c_\omega = \tfrac{1}{2}\operatorname{softplus}(\omega)$, and Gilbert damping $\gamma = 0.8\,\sigma(\tilde\gamma)$, Mars v4 applies two unit-norm-preserving maps in sequence:

1. **Bounded Cayley $SO(3)$ precession** ($u_{\max} = 1.25$, max single-step rotation $2\arctan(1.25) \approx 1.79\text{ rad}$):
   $$\mathbf{r} = \frac{c_\omega}{\sqrt{1 + c_\omega^2 \|\mathbf{B}\|^2 / u_{\max}^2}}\,\mathbf{B}, \qquad \mathbf{s}_{\text{rot}} = \mathbf{s} + \frac{2}{1 + \|\mathbf{r}\|^2}\Big(\mathbf{r} \times \mathbf{s} + \mathbf{r} \times (\mathbf{r} \times \mathbf{s})\Big)$$
2. **Möbius (hyperbolic) Gilbert damping:**
   $$\mathbf{p} = \frac{\gamma}{2\sqrt{1 + \|\mathbf{B}\|^2}}\,\mathbf{B}, \quad p_0 = 1 + \tfrac{1}{4}\|\mathbf{p}\|^2, \qquad \mathbf{s}' = \frac{(p_0^2 - \|\mathbf{p}\|^2)\,\mathbf{s}_{\text{rot}} + 2(\mathbf{p}\cdot\mathbf{s}_{\text{rot}} + p_0)\,\mathbf{p}}{(p_0^2 + \|\mathbf{p}\|^2) + 2 p_0 (\mathbf{p}\cdot\mathbf{s}_{\text{rot}})}$$

The map uses no `sin`/`cos`/`exp` calls and admits a 12-FLOP dyadic step-halving identity (measured halving error `1.67e-16` in the FP64 CPU self-test). Unit norm is preserved analytically; hardware FP32/FP16 rounding yields nonzero norm errors and is not covered by a Metal norm test.

### Parameter Budget (companion table; total matches the `LOMG` v11 header)

| Component | Key tensors | Parameters | Share | Derived Q1.15 KiB (2 B/param, not on disk) | Derived INT8 KiB (1 B/param, not on disk) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Layer-0 $S^2$ embedding | `tile[3×72]`, `hopf[18×72]`, `orbit[10×72]` | 2,232 | 6.83% | 4.36 | 2.18 |
| Micro Stage 0 (`K1 = 3`) | Attention (1,680) + axial reaction (5,128) | 6,808 | 20.84% | 13.30 | 6.65 |
| Micro Stage 1 (`K2 = 6`) | Attention (1,680) + axial reaction (5,128) | 6,808 | 20.84% | 13.30 | 6.65 |
| Kadanoff V-cycle & SO(3) restriction | `vrot_vc[6×24×3]`, `vrot[17×24×3]`, `wvc[24×7]`, LLG | 1,872 | 5.73% | 3.66 | 1.83 |
| 15-region front macro PDE (`Km = 4`) | Macro attention (1,800) + macro reaction (3,632) | 5,432 | 16.63% | 10.61 | 5.30 |
| Value & margin readouts | `V_thin[4×664]`, `V_mar[2×664]`, phase FiLM & bilinear | 4,204 | 12.87% | 8.21 | 4.11 |
| Policy & legality readout | `B_pol[32×72]`, `Cp_*[5×16×32]`, dual gates, skip, pass, leg | 5,310 | 16.26% | 10.37 | 5.19 |
| **Total** | **`LOMG` v11 bundled checkpoint** | **32,666** | **100.00%** | **63.80** | **31.90** |

Notes: the component/tensor names and row split are author-provided; their sum is 32,666, matching the checkpoint header (`spec=4`, `params=32666`, `K1=3`, `K2=6`, `Km=4`). Row KiB values are rounded; total bytes are exactly 65,332 B Q1.15-equivalent and 32,666 B INT8-equivalent. The **on-disk** file is 130,680 B FP32 (127.6 KiB), not the size of either quantized target. No quantized engine or quantized weight file exists.

---

## 3. Dual-Backend Systems Architecture

Mars v4 is a zero-framework C++/GPU codebase with two parallel backends sharing the same checkpoint format (`LOMG` v11; bundled FP32 checkpoint), bitboard logic (`src/othello8.h`), and CPU reference (`src/marsv4_cpu_ref.h`). Build prerequisites and runtime footprints are listed in [README.md](README.md#requirements).

### A. Linux/NVIDIA CUDA backend (`src/`)

- **Author benchmark target:** RTX 4090 (`sm_89`, 128 SMs) + Intel Core i9-13900K. Build requires an x86-64-v3-class host (AVX2+FMA+BMI2), GCC/OpenMP, NVCC/CUDA toolkit and cuBLAS; default `CUDA_ARCH=sm_89` (overridable). The engine allocates roughly 3.9 GB VRAM up front for its node arena and eval cache, plus host-side solver tables (~256 MB TT + ~64 MB MPC table) when constructed.
- **PTX forward path:** **7 forward kernel entry points** are defined: Layer-0 embed, AxS0 (single and dual-stage variants), attention variants, axial reaction/LLG, Kadanoff V-cycle, and fused macro+readout (the macro PDE and readout share `k_mars_v4_macro_readout_fused_ptx`). The reaction MLP uses inline-PTX FP16 MMA (`mma.sync.aligned.m16n8k16`), PTX `ex2.approx.ftz` / `rcp.approx.ftz` SiLU, and fused $S^2$ LLG normalization. **Attention Tensor Cores are optional and off by default:** `MARS_ATTN_TC` defaults to `0` (scalar FP16x2 PTX attention); the Makefile does not define `MARS_ATTN_TC`. `E_full_log2`, `CayleyRot3x3`, and tile+orbit sums are pre-folded at load time. Older comments claiming 6 kernels / width 56 are stale.
- **Single-tree GPU-MCTS:** a single 4,194,304-node VRAM arena and a 2,097,152-entry eval cache; CUDA Graphs capture 8 steps per launch. Default selection uses up to 128 SMs (`--sel-sms 128`, one warp per SM at default `B=256`). **No zero-host-sync claim is made:** each graph launch performs a host readback and stream synchronize to check completion, and final move/stats extraction copies results to host. The eval cache uses a write-write lock; no tear-free or lock-free guarantee is claimed—current source comments state read-side safety relies on single-stream graph serialization. Older claims of `2.23x` deeper trees or a `-8.6%` split-tree gap are not supported by the reported rows (the `2.23x` is a throughput ratio 864/388; the split-tree comparison is unreconciled; see §4.2).
- **CPU endgame solver (`ExactEndgameSolver`):** intended exact/WDL alpha-beta (when `--mpc-empties` is off) using 4-lane Kogge-Stone `LegalMovesAvx2`, **hybrid scalar/AVX2 `FlipsAvx2`** (not Kogge-Stone for flips), unrolled 1–5-empty leaf evaluators **`Eval1..Eval5`**, stability cutoffs, a 2-way **8M-entry** (4M buckets × 2; ~256 MB) seqlock TT (no lock-free claim), an opt-in MPC table, and OpenMP task-YBWC. Default `--solver-threads` is **16** in the CUDA binary and **10** in the Metal binary, not 24; the author-reported `522 Mnps` figure came from a 24-thread setup without a published benchmark protocol. **Solver caveats:** the pre-fix audit snapshot had plain TT payload fields gated by sequence counters and no deadline in the exact-solve path (an intermittent ARM64 wrong-move race was observed). The current source uses atomic TT payloads with release/acquire sequence validation on both backends. Both `SolveBestMove` and `SolveWdlBestMove` accept optional `timeout_ms`; the portable `mac/exact_solver.h` API adds a trailing `bool* out_timed_out` to both (CUDA's in-file solver exposes `bool* out_timed_out` on `SolveBestMove` and encodes timeout in its WDL return status). Interactive/GTP paths on CUDA and Metal pass finite budgets, consume the explicit timeout flags/status, and subtract measured solver time from the remaining MCTS budget before fallback. Deterministic tests and batch self-play/Gumbel exact label generation intentionally remain unbounded (no timeout). Local concurrency stress runs passed, but no exhaustive race proof is claimed; validate on your platform before relying on timed/parallel exact solves. An opt-in approximate MPC mode remains when `--mpc-empties` is set; the exact-score guarantee holds only with MPC off.
- **CPU reference path:** `src/marsv4_cpu.cpp` + `src/marsv4_cpu_ref.h` implement a zero-CUDA reference; `--cpu` in the CUDA binary is handled only for `test`, `eval`, `play`, and `selfplay` (not `bench`, `gumbel-selfplay`, or `gtp`).

### B. macOS/Apple Silicon Metal (MSL 3.0/3.1) + NEON backend (`mac/`)

- **Author benchmark target:** Apple M4 Max laptop (described as 40-core Metal GPU, 14-core CPU, 36 GB unified memory). A separate verification host (M4 Pro, 24 GiB) reproduced the build/self-tests only; no M4 Max match claims were verified.
- **Build/runtime requirements:** Apple Silicon Mac running **macOS 13 or newer** with a working Metal compiler. The backend requires MSL 3.0 for `atomic<float>`; it uses MSL **3.1 on macOS 14+** and MSL **3.0 on macOS 13**, and macOS 12 or older fails at startup with a clear error. The macOS 15+ `MTLMathModeFast` path is used when available. Requires `clang++` and POSIX `od`/`awk` to generate the embedded shader source (`xxd` is no longer required), and optional Homebrew `libomp` (`OPENMP=auto`; without it, OpenMP is omitted and the build runs single-threaded). The MCTS/arena/cache arena (~**3.67 GiB** of shared unified buffers) is allocated lazily on the first search/bench; the endgame solver adds ~320 MiB when constructed (about **4 GiB unified memory** when active).
- **Zero-edit `src/` isolation:** all Apple Silicon code lives in `mac/`. `mac/immintrin.h` is a drop-in ARM64 NEON compatibility header implementing the AVX2/FMA/BMI2 intrinsics used by `src/marsv4_cpu_ref.h` (plus 128-bit helpers and `_pext_u64` emulation; it delegates to the system `<immintrin.h>` on x86-64). The header does not claim to cover all x86 intrinsics; it documents known semantic differences from x86 for shift counts ≥64, non-integral `cvtps_epi32`, and FP exception flags.
- **Runtime shader compilation:** `mac/marsv4_metal.metal` is embedded by the `mac/Makefile` (`od`/`awk`) and compiled at startup through the system Metal compiler, using MSL 3.1 on macOS 14+ and MSL 3.0 on macOS 13; macOS 13+ is required (older systems fail with a clear startup error). Metal function constants specialize `H1..H4`.
- **Kernel notes (author-reported unless stated):** Apple Silicon GPU cores have a 32 KB threadgroup-memory ceiling; the authors report keeping `k_mars_react_llg_mtl` (15.75 KB) and `k_mars_v4_macro_readout_mtl` (15.67 KB) at or below 16 KB via phased union overlays, doubling occupancy and speeding up RO from 0.375 to 0.181 ms (no logs/protocol). The attention kernel uses **448 B** threadgroup memory (`s_Sx`/`s_Sy`/`s_Sz` 64 half each = 384 B, plus `s_wg2[16]` half2 = 64 B); older docs quoted 392 B. Hardware matrix instructions (`simdgroup_half8x8`/`float8x8`) handle matrices whose dimensions (72, 16, 48, 32) are multiples of 8. **Metal shaders cast intermediate LLG outputs to half precision**, so norms and outputs are approximate and nonzero error is expected; no Metal norm/error test is included.
- **Unified-memory MCTS and ordering:** `k_mcts_select_mtl` runs 16 coherent simdgroups (512 threads) per step. Cache-hit expansion is **not** performed inside select: select enqueues immutable cache hits into `ce_*` queues, and a later barrier-separated `k_mcts_cache_expand_mtl` dispatch mutates node payloads/backprop values, so no simdgroup concurrently mutates plain tree payloads another simdgroup can read. Host inserts `memoryBarrierWithScope(MTLBarrierScopeBuffers)` between the prep/select/forward/expand/cache-expand dispatches; the evaluation cache uses lock states 0=empty, 1=writing, 2=ready-published, with fences before publishing/reading. The tree (4M nodes), 2M-entry eval cache, and neural batch buffers are in `MTLResourceStorageModeShared` (no explicit host-device buffer copies), but command buffers still synchronize per search step. Root-snap early stopping (`--smart-time`) and best-move/PV extraction run on the CPU over shared buffers; no sub-microsecond latency claim is made or supported.
- **ARM64 NEON solver:** `mac/exact_solver.h` provides NEON `LegalMovesSimd`/`FlipsSimd`, `_pext_u64` emulation, OpenMP task-YBWC (when libomp is present), and zero-copy Metal GPU-seeded move ordering. TT payloads are atomics with release/acquire sequence validation. Both `SolveBestMove` and `SolveWdlBestMove` accept optional `timeout_ms` plus a trailing `bool* out_timed_out`; Metal play/GTP pass finite budgets, consume those flags, and subtract measured solver time from the remaining budget. Deterministic tests and batch self-play/Gumbel exact label generation remain intentionally unbounded. Local stress runs passed; no exhaustive race proof is claimed.
- **`--cpu` scope on Metal:** honored only for `test` and `eval`; `play --cpu`, `selfplay --cpu`, `bench --cpu`, and `gtp --cpu` exit with an error because those modes require Metal.

---

## 4. Author-Reported Cross-Platform Performance (preliminary, not reproducible from repo)

> **Measurement caveats:** No benchmark script, raw log, repetition count, dispersion/variance, clock/power protocol, or harness ships. All timings and throughputs below are single-run **author-reported** numbers. Forward component times do not sum to the reported totals: the RTX components below sum to 0.266 ms vs a reported 0.270 ms (0.004 ms residual), and the M4 components sum to 1.270 ms vs a reported 1.368 ms (0.098 ms residual). The two platforms also differ in hardware, software stack, and batch handling; they are not a controlled experiment. Claims of an M4 simulation-count estimate (unreconciled with reported cold/warm throughput endpoints), sub-microsecond PV extraction, and identical scaling laws are withdrawn.

### 4.1 Forward breakdown (`B = 256`, `K = 3 + 6 + Km 4`) and search throughput

| Metric | NVIDIA RTX 4090 + i9-13900K (`src/`, CUDA `sm_89`) | Apple M4 Max (`mac/`, Metal MSL 3.0/3.1 + NEON) | Ratio (4090 / M4 Max) |
| :--- | ---: | ---: | ---: |
| **Total forward (`B = 256`)** | **0.270 ms/batch (948.1 K bd/s)** | **1.368 ms/batch (187.1 K bd/s)** | 5.07x |
| ↳ L0 (SWAR Hopf + embed) | 0.022 ms | 0.063 ms | 2.86x |
| ↳ AxS0 (dual-stage $S_0 P_{\text{in}}^T$) | 0.004 ms | 0.019 ms | 4.75x |
| ↳ 9 × attention (Flash $S^2$ attention) | 0.119 ms | 0.649 ms | 5.45x |
| ↳ 9 × reaction (axial MLP + LLG) | 0.055 ms | 0.296 ms | 5.38x |
| ↳ V-cycle (Kadanoff $64 \to 17 \to 64$) | 0.021 ms | 0.062 ms | 2.95x |
| ↳ RO (15-region macro PDE + readout) | 0.045 ms | 0.181 ms | 4.02x |
| **Unified GPU-MCTS (cold 10K sims)** | **872 K sims/s** (128-SM, B=256) | **152.3 K sims/s** (65.72 ms) | 5.73x |
| **Unified GPU-MCTS (warm self-play)** | **918 K sims/s** (@ 200 ms) | **462.5 K sims/s** (@ 50 ms/mv) | 1.98x |
| **1-core CPU reference** | AVX2 FP32 reference | **0.687 ms/bd** (ARM64 NEON FP32) | — |
| **GPU-vs-CPU parity check** | Gate evaluates all valid probe boards; requires finite outputs, Top-1 agreement `>= 99%`, max `|dV| <= 0.02`, mean `|dV| <= 0.01`, max `|dLogit| <= 0.5`, mean `|dLogit| <= 0.1`; no margin/norm check; CUDA parity unexecuted on the verification host | Gate evaluates the 400-row probe in full by default (`--full` forces all rows for larger probes) with the same value/logit limits plus max margin `<= 0.5` and finite checks; local `test --full` observed Top-1 `399/400`, mean `|dV| = 4.72e-04`, max `|dV| = 5.29e-03`, mean `|dLogit| = 3.31e-02`, max `|dLogit| = 2.64e-01`; no Metal runtime norm test; probe has 15/400 D4 train overlap | Self-test only; no equivalence guarantee; differences are nonzero, with Metal half precision contributing |

The authors also report an M4 optimization progression (single-run, no logs): raw forward 1.666 → 1.368 ms, RO 0.375 → 0.181 ms, cold 10K-sim MCTS 119.1 → 152.3 K sims/s, and warm self-play 295.7 → 462.5 K sims/s. These are author-reported and lack variance/repetition data.

### 4.2 Author-reported match tables (not equal-clock; small samples; post hoc)

See [README.md](README.md#author-reported-preliminary-match-results-not-independent-verification) for the full caveat text and the headline W–D–L statistical assessment.

#### NVIDIA RTX 4090 + i9-13900K (`t=16` Egaroucid 7.8.2; average one-sided cap `bot_ms <= eg_ms`, not equality)

| Opponent (`t=16`) | Solver schedule | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Egaroucid L12 | Scheme A (`Ex16+WDL23`) | 128 | not reported | 42.58% | -51.9 | 5.61 | ~6.0 | <= 1.00x |
| Egaroucid L16 | Scheme A (`Ex16+WDL23`) | 128 | `57 – 18 – 53` | 51.56% | +10.9 | 13.10 | 13.96 | 0.938x |
| **Egaroucid L20** (256-game row) | Scheme A (`Ex16+WDL23`) | **256** | **`120 – 32 – 104`** | **53.12%** | **+21.7** | **32.21** | 33.98 | 0.948x |
| Egaroucid L20 (post-hoc tuned) | Scheme B (`Ex17+WDL24`) | 128 | `60 – 17 – 51` | 53.52% | +24.5 | 28.35 | 34.39 | 0.824x |
| Egaroucid L22 | Scheme B (`Ex18+WDL25`) | 128 | `46 – 19 – 63` | 43.36% | -46.4 | 49.64 | 50.90 | 0.975x |
| Egaroucid L24 | Scheme B (`Ex19+WDL26`) | 64 | `22 – 11 – 31` | 42.97% | -49.2 | 100.77 | 108.05 | 0.933x |
| Egaroucid L25 | Scheme B (`Ex19+WDL26`) | 64 | `19 – 14 – 31` | 40.62% | -65.9 | 143.76 | 161.91 | 0.888x |
| Egaroucid L26 | Scheme B (`Ex20+WDL27`) | 64 | `25 – 8 – 31` | 45.31% | -32.7 | 155.59 | 181.06 | 0.859x |

**Headline statistics:** 256-game L20 row = `120–32–104`, score 53.125% (draws=½), reported Elo +21.7. W/D/L-variance 95% score CI **[47.41%, 58.84%]**, 95% Elo CI **[-18.0, +62.1]**, `z ≈ 1.07`, two-sided `p ≈ 0.28` — indistinguishable from parity, with no pre-registration and no multiplicity control across ≥18 reported rows/schedules. The L20 system includes the exact/WDL endgame solver (`Ex16+WDL23`); no matched no-solver L20 ablation exists (only author-reported 64-game no-solver rows: 42.19% vs L18 and 38.28% vs L22). The RTX table is not a controlled equal-clock comparison; older wording describing it as a strict equal-clock match was inaccurate.

#### Apple M4 Max (`mac/marsv4_metal`, `t=10` Egaroucid 7.8.2 ARM64; mixed clocks, 16–32 games)

| Opponent (`t=10`) | Budget/schedule | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Egaroucid L12 | Baseline (10 ms flat) | 16 | `1 – 2 – 13` | 12.50% | -338.0 | 9.46 | 8.62 | 1.098x |
| Egaroucid L16 | Baseline (20 ms flat) | 16 | `4 – 2 – 10` | 31.25% | -137.0 | 17.67 | 19.90 | 0.888x |
| Egaroucid L16 | Optimized (0.65x clock) | 16 | `3 – 3 – 10` | 28.12% | -163.0 | 16.00 | 24.47 | 0.654x |
| Egaroucid L16 | Optimized (1.19x clock, 32g) | 32 | `11 – 3 – 18` | 39.06% | -77.2 | 23.86 | 20.08 | 1.188x |
| Egaroucid L20 | Baseline (50 ms flat) | 16 | `6 – 1 – 9` | 40.62% | -65.9 | 44.83 | 62.22 | 0.721x |
| Egaroucid L20 | Optimized (0.52x clock) | 16 | `5 – 1 – 10` | 34.38% | -112.3 | 31.09 | 59.52 | 0.522x |
| Egaroucid L20 | Optimized (0.79x clock) | 16 | `7 – 1 – 8` | 46.88% | -21.7 | 49.10 | 61.80 | 0.794x |
| Egaroucid L20 | Optimized (1.00x clock) | 32 | `13 – 2 – 17` | 43.75% | -43.7 | 62.12 | 62.12 | 1.000x |
| Egaroucid L22 | Optimized (`Ex17+WDL24`) | 16 | `6 – 2 – 8` | 43.75% | -43.7 | 87.08 | 89.22 | 0.976x |

**Corrections to earlier M4 narrative:** the table includes rows with clock ratios **0.522x–1.188x**; two rows exceed 1.0x, and `62.12 ms / 62.12 ms` is displayed to 0.01 ms without raw timing logs, so this is not an equal-clock table. The highest reported M4 L20 score is **46.88%** (16 games, 0.794x), while **43.75%** is the 1.000x row over 32 games; the L22 row is 16 games at 0.976x. The M4 L22 row is **not** like-for-like with the RTX L22 row (different opponent `t=10` vs `t=16`, 16 vs 128 games, `87.08/89.22 ms` vs `49.64/50.90 ms`, and `Ex17+WDL24` vs `Ex18+WDL25`); "matches RTX L22" and "peaks at L20 43.75%" are unsupported and withdrawn.

#### Author-reported search-throughput comparison (confounded)

| Configuration | Throughput | Topology | Checkpoint label | 256g W – D – L | Score | Elo |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: |
| 1-SM, B=128 | 388 K/s | 1 unified tree | `H4_Synth_v85` | `93 – 41 – 122` | 44.34% | -39.4 |
| 128-SM, B=128 | 602 K/s | 1 unified tree | `H4_Synth_v85` | `104 – 38 – 114` | 48.05% | -13.6 |
| 128-SM, B=256 | 864 K/s | 1 unified tree | `H4_Synth_v85` | `113 – 36 – 107` | 51.17% | +8.1 |
| 128-SM, B=256 | 872 K/s (918 K/s @ 200 ms) | 1 unified tree | `H4_MasterV4_L26` | `120 – 32 – 104` | 53.12% | +21.7 |
| Ablation: 4 split trees, B=256 | 1,363 K/s | 4 shallow trees | `H4_Synth_v85` | `s1..s4` only | 39.84% | Unreconciled comparison |

This is not a controlled scaling law: rows 1–3 use `H4_Synth_v85` while row 4 uses a different checkpoint label; batch size changes between rows (B=128 vs B=256); `864 / 388 = 2.23` is a throughput ratio, not a depth metric; and the quoted split-tree deficit of -8.6% matches no single-tree row (gaps are -11.33 pp vs 51.17%, -8.21 pp vs 48.05%, and -4.50 pp vs 44.34%; Elo gap ~80 points). The `H4_Synth_v85` checkpoint is not shipped; the source spec name for the bundled model is `L2_MarsV4_H4_Synthesis`.

---

## 5. Interpretive Analysis (authors' interpretation, not established by controlled experiments)

### 5.1 GPU-vs-CPU balance

The authors interpret the results as a contest governed by the host machine's GPU-to-CPU compute ratio. The table below is derived from author-reported averages and mixes different opponent thread counts (`t=16` desktop vs `t=10` laptop), sample sizes, and solver schedules; it is not a controlled measurement.

| Axis | RTX 4090 + i9-13900K | Apple M4 Max | Derived ratio |
| :--- | ---: | ---: | ---: |
| CPU side (Egaroucid L20 / L22) | 33.98 / 50.90 ms (`t=16`) | 62.12 / 89.22 ms (`t=10`) | 1.75x–1.83x |
| GPU forward (`B=256`) | 948.1 K bd/s (0.270 ms) | 187.1 K bd/s (1.368 ms) | 5.07x |
| GPU cold MCTS (10K sims) | 872 K sims/s (128-SM) | 152.3 K sims/s (40-core Metal) | 5.73x |
| Net GPU/CPU balance shift | discrete-GPU advantage | stronger CPU relative to integrated GPU | ~2.8x–3.1x (derived) |

The authors suggest that short-clock weakness reflects GPU-MCTS batch-fill warmup while long-clock behavior reflects cache/tree convergence, and that the ratio "explains" the shape of the L12→L22 curves. That explanation is plausible but unestablished: there is no controlled experiment, no trace/log, no matched no-solver ablation, and no reconciled simulation-count measurement for the M4 row. Earlier statements that both machines follow the "exact same MCTS simulation-count scaling law" and that the M4 62 ms row's simulation count matched the RTX curve are withdrawn as unreconciled.

### 5.2 Teacher-ceiling discussion

- The authors state that the bundled checkpoint was trained primarily via supervised distillation on 676,608 rows of Egaroucid-labeled data, reporting Val-4K Top1 = 60.8% and MAE = 4.18 discs. The teacher version, horizon, time limits, seed, and exact label-generation protocol are undocumented. The earlier description of "mostly L20–L22 base plus a 4× L26 high-depth slice" is unsupported: 6,086 unique boards are repeated byte-identically 4× with no depth metadata; Val-4K is an internal selection tail with 96.0% ±1-ply training adjacency and sparse labels, not a clean generalization estimate.
- The claim that the student's supervised strength is bounded below the teacher is an interpretation; no teacher-evaluation protocol or ablation is shipped.
- The authors report that raising the schedule to `Ex17+WDL24` changed L20/L22 outcomes (e.g., RTX L20 53.52% at 0.824x on 128 games; M4 L22 43.75% on 16 games with 0.976x), and that `Ex20+WDL27` gave 45.31% vs L26 on 64 games at 0.859x. These are post-hoc, small-sample, author-reported rows with mixed clocks/schedules and no raw logs; they do not isolate solver depth from search/schedule/hardware effects, and the M4-vs-RTX L22 comparison is not like-for-like.
- **Future work (proposals, no results claimed):** moving beyond supervised distillation via Gumbel/self-play RL (e.g., `./marsv4 gumbel-selfplay --out <path.azb>`, which requires `--out` and is CUDA-only) or deeper relabeling. The existing `val_l22_dagger_1k` file cannot serve as a clean diagnostic split because it overlaps training; any future DAgger evaluation needs a regenerated disjoint set.

---

## 6. Training and Verification

### Optimizer and training caveats

- **Default `--opt mp2s`:** Matched Power-$p$ Kronecker Metric-Polar (`p = 1/4`, `rms_graft`), reported by the trainer as covering 34 matrix slots (`87.5%` of parameters), plus WSD `1 - sqrt(q)` cooling and SWA tail averaging. The H4 value matrices (`V_val`/`V_mar`, 664 columns) exceed `max_precond_dim = 160`, so the preconditioner is one-sided/disabled for those matrices (`use_R=false`). The current source adds finite/schedule guards and zero-gradient decay handling; Gate 5B checks optimizer Step integration and slot coverage, but training results still lack independent logs/validation.
- **Baseline `--opt adamw`:** AdamW with cosine decay and SWA. The original AdamW run is not documented or hash-bound; do not describe it as a reproducible original baseline.
- **TF32:** training enables TF32 Tensor Cores by default. `--verify` includes a small Gate 6 smoke test comparing the TF32/MP/TC engine against FP32 on H4 with finite checks, but large-scale training-kernel behavior is not independently validated.
- **Author-reported training results (single-run, no logs/CIs):** ~9.3 s/epoch and ~23 min for 150 epochs on the 676,608-row file on an RTX 4090, with Val-4K `Top1 = 60.9%`, `<=2d = 76.5%`, `Drop = 1.69d`, `MAE = 3.96d`, compared with the bundled checkpoint's `60.8%`, `75.8%`, `1.85d`, `4.18d`. The 0.1 pp Top1 difference is 4 boards/4,000; `-0.22d` MAE is a single-run difference without an interval; both were measured on a tail used for checkpoint selection with 96.0% ±1-ply training adjacency and sparse labels. This does not establish superiority of either model. Training drops the 768-row batch remainder each epoch at default batch size 1024, and the split is positional with no game-level IDs.
- **Provenance:** no training logs, seeds/config/environment receipts, dataset-to-checkpoint binding, or teacher/generator scripts are shipped; host `std::shuffle`/RNG behavior is implementation-dependent. The trainer `--verify` path is not a reproduction receipt.

### Self-tests and verification gates (self-tests only, not independent verification)

A CPU/NEON self-test CI workflow is checked in at `.github/workflows/ci.yml` (Ubuntu/macOS CPU builds and self-tests, macOS Metal syntax check, release hygiene, dataset audit when the tool is present); it does not run CUDA GPU tests, matches, or throughput benchmarks. The following are developer self-tests; passing them does not establish competitive strength, generalization, or correctness of untested paths.

- **CPU/NEON self-test suites:**
  - `./marsv4_cpu test` (5-step suite; defaults to the full 400-board probe and fails closed): bitboard/Perft(1..9) + API/parse checks; 12-FLOP dyadic $S^2$ halving + 128-loop FP64 norm check; `LOMG` v11 checkpoint header/parameter check (32,666); D4 equivariance across multiple boards/symmetries; FP64-simulated Q1.15/INT8 probe gate plus threshold/NaN/Inf self-tests. `--full` is also accepted.
  - `./marsv4 test [--cpu]` (CUDA-binary 6-step suite; CPU-only with `--cpu`, GPU-vs-CPU parity added without it): Perft(1..5), 2,000-board AVX2 bitboard comparison + 96-board exact/WDL solver cross-check (timing-dependent; the pre-fix audit snapshot showed intermittent ARM64 parallel-solver wrong moves; the current source uses atomic TT payloads and local stress runs passed, but this is not an exhaustive concurrency proof), $S^2$ dyadic/unitarity, checkpoint, single-board D4, and FP64-simulated probe parity. Probe parity always evaluates all probe boards and fails closed on a missing/malformed probe; `--full` is accepted but does not change the probe coverage.
  - `./mac/marsv4_metal test [--cpu] [--full]`: NEON CPU suite plus Metal-vs-CPU parity over the probe. The shipped 400-row probe is evaluated in full by default (`--full` forces all rows for a larger probe); the Metal parity gate checks finite outputs, nonzero tolerances (max `|dV| <= 0.02`, mean `<= 0.01`, mean logit `<= 0.1`, max logit `<= 0.5`, max margin `<= 0.5`), and at most 1% Top-1 misses among legal positions.
  - Values differ by platform, checkpoint, and random weights; treat them as observed tolerances, not guarantees.
- **Reported/measured self-test values:**
  - Measured on the verification host (Apple M4 Pro, 24 GiB) with the bundled checkpoint/random weights on the audited snapshot: CPU/Metal D4 `max|dV| = 0.00e+00`, `max|dM| = 1.79e-07`, `max|dLogit| = 2.29e-05` (single fixed board at the time); 128-loop FP64 `||norm|-1| = 2.22e-16`; dyadic halving `1.67e-16`. The unitarity check is an FP64 CPU helper, not the FP32 or Metal FP16 runtime. Nonzero D4 errors contradict "exact" wording.
  - Older author-reported CUDA `--verify` values differ: D4 `max|dV| = 2.38e-7`, `max|dM| = 1.49e-7`, `max|dPol| = 4.77e-7`; 128-loop unitarity `2.43e-13`; gradcheck `3.02e-5`. They are platform/weight-specific and not reproducible from logs.
  - Probe-400 values measured on the audited snapshot (author-reported): Leg 100.0%, Top1 43.2% (FP32 simulation) / 42.8% (INT8 simulation), Near 63.5% / 63.0%, ValS 93.9%, MAE 0.350 (FP32) / 0.350 (Q1.15) / 0.349 (INT8). The current `RunQ15ParityV4` evaluates the actual FP32 AVX2 runtime (`CpuV4Model::Eval`) alongside an FP64-simulated FP32 reference and FP64-simulated quantized arms; the INT8 arm uses per-span symmetric quantized/dequantized weights (not re-rounded through Q1.15) with Q1.15 states/features, while nonlinear math remains FP64. Re-run the self-test for current values. No quantized runtime artifact exists.
  - **GPU/CPU parity gates:** the CUDA binary's `CheckGpuCpuParity` evaluates all valid probe boards and requires finite outputs, Top-1 agreement `>= 99%`, max `|dV| <= 0.02`, mean `|dV| <= 0.01`, max `|dLogit| <= 0.5`, mean `|dLogit| <= 0.1`; it does not compare margins or norms. The Metal gate evaluates the 400-row probe in full by default with the same value/logit limits plus max margin `<= 0.5` and finite checks. A local Metal `test --full` run observed Top-1 `399/400`, mean `|dV| = 4.72e-04`, max `|dV| = 5.29e-03`, mean `|dLogit| = 3.31e-02`, max `|dLogit| = 2.64e-01` (self-test only on local Apple hardware; CUDA GPU parity was not executed there; not independent verification). Neither establishes equivalence; Metal half precision plus FP32/FP16 rounding produce nonzero differences, and Metal has no runtime norm/error test.
- **Trainer `--verify` (current source implements Gates 0–6 and lists all gates in help):**
  - Gate 0: Layer-0 GPU SWAR vs FP64.
  - Gate 1/1b: D4 and GPU-vs-CPU checks on specs 1–4.
  - Gate 2: 128-loop FP64 unitarity on tiny specs.
  - Gate 3: FP64 central-difference gradcheck across tiny specs `0/12/13/14` **and full H4 spec 4**, using the exact training loss weights (0.10 policy / 1.5 value / 1.5 margin) plus per-sample weights, up to 4 samples per parameter span.
  - Gate 4: Q1.15/INT8 probe parity on the validated probe (requires `>= 32` boards; fails closed on a missing/malformed probe; uses `weights/marsv4_champion.mars` or an explicit `--ckpt` when present; failures update the overall result).
  - Gate 5/5B: MP-2S/dyadic gates plus optimizer Step integration and matrix-slot coverage (including the documented one-sided H4 value slots).
  - Gate 6: small TF32/MP/TC-vs-FP32 engine comparison on H4 with non-uniform sample weights and finite-loss/grad checks (gradient cosine `> 0.90`, loss difference `< 0.05`).
  - These are limited self-tests (small batches, random/init weights; no training-scale TF32/TC/MP validation and no training reproduction); a passing `--verify` is not independent verification or a reproduction receipt.

---

## 7. Summary of material limitations

1. **Claims:** Match/Elo, throughput, optimization, and training figures are author-reported preliminary results; no match/benchmark harness, raw logs, PGNs, opening list, independent audit, or evidence-bearing CI is present. A CPU/NEON self-test CI workflow exists (`.github/workflows/ci.yml`) but does not validate CUDA GPU kernels, matches, or throughput claims. The 256-game L20 result is statistically compatible with parity (95% score CI [47.41%, 58.84%]; Elo CI [-18.0, +62.1]; p≈0.28). The system includes the endgame solver; no matched no-solver L20 ablation exists.
2. **Validation/leakage:** No clean held-out test split. Positional split (no trajectory IDs); Val-4K and `val_l22_clean` have 96.0%/95.7% ±1-ply training adjacency; Val-4K is used for checkpoint selection; `val_l22_dagger_1k` is not held out (971/1,000 D4 overlap; 29 duplicates of clean); Probe-400 overlaps training in 15/400 D4 cases (and 1 dagger) and is phase-shifted. Sparse labels (37.16% of legal cells `-128`; 6-move cap behavior) bias training/eval. 6,086 unique boards are duplicated 4×; no depth metadata.
3. **Quantization/parity:** No quantized engine or artifact; Q1.15/INT8 sizes are derived; quantized parity arms are CPU FP64 simulations (with the actual FP32 CPU runtime as reference), and Q1.15/INT8 outputs differ from FP32 simulation (Top1 43.2% vs 42.8%, Near 63.5% vs 63.0%; norm error ~3e-5). No equivalence guarantee; Metal uses half precision with nonzero errors/no norm test.
4. **Architecture accuracy:** The H4 reaction MLP is 144→16→48→16→72; attention TC is opt-in and default off; 7 forward kernel entry points; solver defaults are 16 threads (CUDA) and 10 (Metal), not 24 (24 was the reported 522 Mnps benchmark setup); `FlipsAvx2` is hybrid scalar/AVX2; leaves are `Eval1..Eval5`; TT is 8M entries (2-way atomic seqlock; no exhaustive race proof or lock-free/tear-free claim); no zero-host-device-sync claim; attention SMEM is 448 B; no `2.23x` depth or `-8.6%` split-tree claims.
5. **Data/training provenance:** No generator/teacher scripts, teacher version/horizon/time limit/seed, training logs/config/environment receipts, checkpoint metadata, or cryptographic signatures. Egaroucid-derived labels have unresolved GPL-3.0/data-rights implications (needs counsel). `--extra-val2` is diagnostic only (metrics printed, not used for selection); `check_clean_release.sh` scans files/binaries and verifies data/weights SHA-256 manifests but is not a schema/label/overlap audit—use `tools/audit_dataset.py` (with `--strict` to fail on known defects) and `data/SPLIT_MANIFEST.md`.
6. **License/security:** Custom source-available MITNC-1.0 (not MIT, not OSI-approved; anti-Anthropic/affiliate, TDM reservation, derivative/benchmark flow-down, no governing law; not legal advice). The pre-fix audit snapshot had incomplete loader/input/GTP validation and solver concurrency/deadline issues. The current source adds bounded/validated checkpoint and EGD4/Tier1 loaders, CLI argument checks, batch/K/tree bounds, finite-value checks, fail-closed probes, GTP 2 command/error handling with coordinate/legality validation, atomic TT payloads with release/acquire ordering, and solver timeout flags/status plus budget subtraction. Local stress runs passed, but there is no exhaustive security/race proof or independent security audit; still treat inputs, files, and GTP as untrusted. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), [SECURITY.md](SECURITY.md), and [MODEL_CARD.md](MODEL_CARD.md).
