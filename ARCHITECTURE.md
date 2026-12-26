<p align="center">
  <img src="mars4.svg" alt="Mars v4 Logo" width="140" />
</p>

<h1 align="center">Mars v4 — Architecture &amp; Cross-Platform Performance</h1>

<p align="center">
  <strong>A <code>32,666</code>-Parameter (<code>63.80 KB</code> Q1.15 / <code>31.90 KB</code> INT8) Native-<em>S</em><sup>2</sup> Spinor Othello Engine</strong><br/>
  CUDA <code>sm_89</code> (RTX 4090 + i9-13900K) &amp; Apple Silicon Metal 3.1 + NEON (M4 Max)
</p>

---

## 1. Design Philosophy

Classical championship Othello engines such as **Egaroucid 7.8.2** rely on tens of megabytes of hand-crafted pattern tables (`~45 MB`) combined with deep multi-threaded alpha–beta search (`NegaScout` + `MPC` + endgame solving). Conventional neural board-game engines (AlphaZero / KataGo style) rely on multi-million-parameter convolutional or transformer towers that are too heavy to out-search classical bitboard engines at millisecond time controls.

**Mars v4** (`L2_MarsV4_H4_Synthesis`, **`32,666` parameters**) takes a third path: **physics- and symmetry-constrained continuous dynamics on the unit sphere $S^2$**.

1. **Exact $D_4$ Board Equivariance by Construction:** Every spatial operator, Kadanoff region mapping, and readout respects the 8-element dihedral symmetry group $D_4$ of the $8 \times 8$ board (`max|dV| = 0.00e+00` to `2.38e-07`, `max|dLogit| = 2.29e-05`).
2. **Exact $S^2$ Manifold Unitarity:** Instead of unconstrained residual vectors + LayerNorm, every hidden feature is a set of $H = 24$ unit spinors $\mathbf{s}_{i,h} \in S^2 \subset \mathbb{R}^3$ ($D = 72$ floats/square), updated exclusively by an **exact Cayley–Möbius Landau–Lifshitz–Gilbert (LLG) integrator** that preserves $\|\mathbf{s}_{i,h}\|_2 = 1$ to machine precision (`< 2.5e-13` over 128 composed ticks) without LayerNorm or post-hoc re-projection.
3. **Zero-Parameter Analytical Geometry &amp; Ray-Gauge Links:** Long-range Othello geometry is injected via 11 Jacobi-whitened analytical Green's operators (zero magic numbers) plus 3 pairwise-disjoint 2-bit matter-screened ray-gauge links computed in SWAR bitboards at Layer 0.
4. **Weight-Tied PDE Depth + Unburied Macro Hierarchy:** Only two micro-stage weight sets are iterated across $K_1 + K_2 = 3 + 6 = 9$ ticks separated by a 2-level Kadanoff V-Cycle ($64 \to 17 \to 64$), followed by a 15-region **Front Macro-Spinor PDE** ($K_m = 4$ ticks) feeding thin, decoupled value, margin, and policy heads with `0%` buried MLP.
5. **Bit-Accurate Quantization Resilience:** Because every state lives on $S^2$ with bounded norm, the network quantizes cleanly to `Q1.15` (`63.80 KB`) and `INT8` (`31.90 KB`) with virtually zero accuracy loss (`OOD Probe-400 MAE: 0.350 FP32 / 0.350 Q1.15 / 0.349 INT8`, `100.0%` unmasked legality).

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
      │   (b) Axial Reaction MLP (shared across squares):
      │       ax = P_in_mid @ S_mid + P_in_s0 @ S_0   (144 -> 16)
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
      │  • 15x15 attention over 44 exact D4-equivariant directed region-pair orbits
      │  • Phase-conditioned macro reaction MLP (144 + phi[13] -> 12 -> 32 -> 12 -> 72) -> S^2 LLG
      ▼
  [Decoupled Thin Readouts (0% buried MLP)]
      ├── Value &amp; Disc Margin (val_feat = 664: 6x72 means + 3x72 stds + 16 ||M_raw||)
      │     • u_val = V_thin[4 x 664] @ z  -> phase-bilinear + 1D phase FiLM-SiLU residual -> tanh(v)
      │     • u_mar = V_mar[2 x 664]  @ z  -> pure phase-bilinear disc margin head         -> tanh(m)
      └── Policy &amp; Unmasked Legality (pol_hid = 16, shared basis B_pol[32 x 72])
            • Dual-context M_raw / M_fin per-region-type blend gates alpha_reg[4 x 16]
            • Value-to-policy global feedback (W_pmfin @ u_val) + 5 direct Hopf skips + phase FiLM gain
            • Saturating pure-spinor legality barrier: logit_i -= alpha_leg * softplus(-z_leg(S_i, phi[0..2]))
```

### Exact Cayley–Möbius $S^2$ LLG Integrator

Given a unit spin $\mathbf{s} \in S^2$, effective field $\mathbf{B} \in \mathbb{R}^3$, precession rate $c_\omega = \tfrac{1}{2}\operatorname{softplus}(\omega)$, and Gilbert damping $\gamma = 0.8\,\sigma(\tilde\gamma)$, Mars v4 applies two exact $S^2$-preserving maps in sequence:

1. **Bounded Cayley $SO(3)$ Precession** ($u_{\max} = 1.25$, max single-step rotation $2\arctan(1.25) \approx 1.79\text{ rad}$):
   $$\mathbf{r} = \frac{c_\omega}{\sqrt{1 + c_\omega^2 \|\mathbf{B}\|^2 / u_{\max}^2}}\,\mathbf{B}, \qquad \mathbf{s}_{\text{rot}} = \mathbf{s} + \frac{2}{1 + \|\mathbf{r}\|^2}\Big(\mathbf{r} \times \mathbf{s} + \mathbf{r} \times (\mathbf{r} \times \mathbf{s})\Big)$$
2. **Exact Möbius (Hyperbolic) Gilbert Damping:**
   $$\mathbf{p} = \frac{\gamma}{2\sqrt{1 + \|\mathbf{B}\|^2}}\,\mathbf{B}, \quad p_0 = 1 + \tfrac{1}{4}\|\mathbf{p}\|^2, \qquad \mathbf{s}' = \frac{(p_0^2 - \|\mathbf{p}\|^2)\,\mathbf{s}_{\text{rot}} + 2(\mathbf{p}\cdot\mathbf{s}_{\text{rot}} + p_0)\,\mathbf{p}}{(p_0^2 + \|\mathbf{p}\|^2) + 2 p_0 (\mathbf{p}\cdot\mathbf{s}_{\text{rot}})}$$

This map requires zero `sin`/`cos`/`exp` calls, admits an exact 12-FLOP dyadic step-halving identity (`halving_err = 1.67e-16`), and guarantees $\|\mathbf{s}'\|_2 = 1$ identically.

### Exact Parameter Budget (`L2_MarsV4_H4_Synthesis` = `32,666` Parameters)

| Component | Key Tensors | Parameters | Share | Q1.15 Size | INT8 Size |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Layer-0 $S^2$ Embedding** | `tile[3×72]`, `hopf[18×72]`, `orbit[10×72]` | `2,232` | `6.8%` | `4.36 KB` | `2.18 KB` |
| **Micro Stage 0 (`K1 = 3`)** | Attention (`1,680`) + Axial Reaction (`5,128`) | `6,808` | `20.8%` | `13.30 KB` | `6.65 KB` |
| **Micro Stage 1 (`K2 = 6`)** | Attention (`1,680`) + Axial Reaction (`5,128`) | `6,808` | `20.8%` | `13.30 KB` | `6.65 KB` |
| **Kadanoff V-Cycle &amp; $SO(3)$ Restrict** | `vrot_vc[6×24×3]`, `vrot[17×24×3]`, `wvc[24×7]`, LLG | `1,872` | `5.7%` | `3.66 KB` | `1.83 KB` |
| **15-Region Front Macro PDE (`Km = 4`)** | Macro Attention (`1,800`) + Macro Reaction (`3,632`) | `5,432` | `16.6%` | `10.61 KB` | `5.30 KB` |
| **Value &amp; Margin Readouts** | `V_thin[4×664]`, `V_mar[2×664]`, phase FiLM &amp; bilinear | `4,204` | `12.9%` | `8.21 KB` | `4.11 KB` |
| **Policy &amp; Legality Readout** | `B_pol[32×72]`, `Cp_*[5×16×32]`, dual gates, skip, pass, leg | `5,310` | `16.3%` | `10.37 KB` | `5.19 KB` |
| **Total** | **`LOMG` v11 (`weights/marsv4_champion.mars`)** | **`32,666`** | **`100.0%`** | **`63.80 KB`** | **`31.90 KB`** |

---

## 3. Dual-Backend Systems Architecture

Mars v4 is engineered as a **zero-framework C++/GPU codebase** with two parallel hardware backends sharing the exact same checkpoint binary (`weights/marsv4_champion.mars`), bitboard logic (`src/othello8.h`), and CPU verification oracle (`src/marsv4_cpu_ref.h`):

### A. Linux / NVIDIA CUDA Backend (`src/`)
- **Target:** RTX 4090 (`sm_89`, 128 SMs, 24 GB GDDR6X) + Intel Core i9-13900K (24 cores / AVX2 + BMI2).
- **Fused Inline-PTX Tensor-Core Forward (`src/marsv4.cu`):**
  - 6 fused kernels using `mma.sync.aligned.m16n8k16` FP16 Tensor Cores register-to-register, PTX `ex2.approx.ftz` / `rcp.approx.ftz` SiLU, and fused $S^2$ LLG normalization. Zero cuBLAS dispatch overhead.
  - All `E_full_log2`, `CayleyRot3x3`, and `tile + orbit` sums are pre-folded once at load time.
- **128-SM Coherent Single-Tree GPU-MCTS:**
  - All 128 SMs cooperatively walk a single `4M`-node VRAM arena and `2M`-entry tear-free locked evaluation cache using L2-coherent loads (`ld.global.cg`), `__threadfence()`, and global atomics inside captured **CUDA Graphs** (`8` steps/launch).
  - Avoids the `-8.6%` Elo collapse of split-tree root parallelism by concentrating all `872K–918K sims/s` into one deep unified tree.
- **CPU Exact Endgame Solver (`ExactEndgameSolver`):**
  - 4-lane simultaneous AVX2 Kogge-Stone `LegalMovesAvx2`/`FlipsAvx2`, BMI2 `_pext_u64` unrolled `Eval1..Eval4` leaf evaluators, exact stability cutoffs, 2-way `8M`-entry lock-free seqlock TT, and OpenMP task-YBWC (`522 Mnps` on 24 threads).
  - GPU-seeded move ordering (`EvalBatchFast` for root logits + 1-ply child values + 2-ply `ply1_vals`).

### B. macOS / Apple Silicon Metal 3.1 + NEON Backend (`mac/`)
- **Target:** Apple M4 Max (40-core Metal GPU, 14-core CPU = 10 P-cores + 4 E-cores, 36 GB Unified Memory).
- **Zero-Edit `src/` Isolation:** All Apple Silicon code lives strictly in `mac/`. A drop-in ARM64 NEON compatibility header (`mac/immintrin.h`) implements all 33 float + 19 integer/BMI2 intrinsics used by `src/marsv4_cpu_ref.h` (delegating via `#include_next <immintrin.h>` on x86-64), allowing `src/marsv4_cpu.cpp` to compile unmodified on ARM64.
- **Runtime Metal 3.1 Compilation:** `mac/marsv4_metal.metal` is embedded via `xxd -i` and compiled at startup through `[MTLDevice newLibraryWithSource:options:error:]` (using Metal function constants for zero-branch `H1..H4` specialization) — requiring zero Xcode Metal Toolchain downloads.
- **Apple GPU Occupancy &amp; Register Engineering:**
  - Apple Silicon GPU cores have a `32 KB` threadgroup-memory ceiling; keeping `k_mars_react_llg_mtl` (`15.75 KB`) and `k_mars_v4_macro_readout_mtl` (`15.67 KB`) strictly **`<= 16 KB`** via phased `union` overlays doubles core occupancy from 1 to 2 threadgroups/core (`RO` sped up **2.07×**, `0.375 → 0.181 ms`).
  - `simdgroup_half8x8` / `simdgroup_float8x8` hardware matrix instructions execute all Reaction MLP, AxS0, and Macro-PDE projections natively (all dimensions `72`, `16`, `48`, `32` are exact multiples of 8).
  - `k_mars_attn_mtl` uses an ultra-low-register board-outer streaming `half4` layout (`392 B` SMEM, native `half4` FMA + `half4` `exp2`, 64-byte `half2 s_wg2[16]` gauge LUT).
- **Unified-Memory Zero-Copy MCTS (`MTLResourceStorageModeShared`):**
  - The GPU MCTS tree (`4M` nodes), `2M`-entry eval cache, and neural batch buffers reside in shared unified memory with zero PCIe host↔device copies.
  - `k_mcts_select_mtl` runs 16 coherent simdgroups (`512` threads) per step; root-snap early-stopping (`--smart-time`) and final best-move/PV extraction run directly on the CPU over unified memory in `< 1 µs` (eliminating an extra Metal command-buffer roundtrip per move).
- **Portable ARM64 NEON Endgame Solver (`mac/exact_solver.h`):**
  - 4-lane NEON Kogge-Stone `LegalMovesSimd`/`FlipsSimd`, scalar/NEON `_pext_u64` emulation, OpenMP task-YBWC via Homebrew `libomp`, and zero-copy Metal GPU-seeded move ordering (`EvalBatchFast`).

---

## 4. Cross-Platform Performance Comparison (RTX 4090 + i9-13900K vs. Apple M4 Max &amp; M5 Max)

### 4.1 Forward Kernel Breakdown (`B = 256`, `K = 3 + 6 + Km 4`) &amp; Search Throughput

| Metric | NVIDIA RTX 4090 + i9-13900K (`src/`, CUDA `sm_89`) | Apple M4 Max (`mac/`, Metal 3.1 + NEON) | Apple M5 Max (`mac/`, Metal 3.1 + NEON) | Ratio (M5 / M4) |
| :--- | ---: | ---: | ---: | ---: |
| **Total Forward (`B = 256`)** | **`0.270 ms/batch` (`948.1 K bd/s`)** | **`1.368 ms/batch` (`187.1 K bd/s`)** | **`0.845 ms/batch` (`302.9 K bd/s`)** | `1.62×` |
| &nbsp;&nbsp;↳ `L0` (SWAR Hopf + Embed) | `0.022 ms` | `0.063 ms` | `0.037 ms` | `1.70×` |
| &nbsp;&nbsp;↳ `AxS0` (Dual-Stage $S_0 P_{\text{in}}^T$) | `0.004 ms` | `0.019 ms` | `0.012 ms` | `1.58×` |
| &nbsp;&nbsp;↳ `9 × Attn` (Flash $S^2$ Attention) | `0.119 ms` | `0.649 ms` | `0.382 ms` | `1.70×` |
| &nbsp;&nbsp;↳ `9 × React` (Axial MLP + LLG) | `0.055 ms` | `0.296 ms` | `0.183 ms` | `1.62×` |
| &nbsp;&nbsp;↳ `V-Cycle` (Kadanoff $64 \to 17 \to 64$) | `0.021 ms` | `0.062 ms` | `0.037 ms` | `1.68×` |
| &nbsp;&nbsp;↳ `RO` (15-Reg Macro PDE + Readout) | `0.045 ms` | `0.181 ms` | `0.114 ms` | `1.59×` |
| **Unified GPU-MCTS (Cold 10K sims)** | **`872 K sims/s`** *(128-SM, `B=256`)* | **`152.3 K sims/s`** *(`65.72 ms`)* | **`232.3 K sims/s`** *(`43.09 ms`)* | `1.53×` |
| **Unified GPU-MCTS (Warm Self-Play)** | **`918 K sims/s`** *(@ 200 ms)* | **`462.5 K sims/s`** *(@ 50 ms/mv)* | **`572.3 K sims/s`** *(4g mean @ 50 ms/mv; peak `585.0 K`)* | `1.24×` |
| **1-Core CPU Reference (`marsv4_cpu`)** | AVX2 FP32 reference | **`0.687 ms/bd`** *(ARM64 NEON FP32)* | **`0.628 ms/bd`** *(ARM64 NEON FP32)* | `1.09×` |
| **GPU-vs-CPU Parity (`Probe-400`)** | `Leg 100.0%`, `MAE 0.350` | **`Top1 399/400`**, `mean\|dV\| 4.72e-04`, `max\|dV\| 5.29e-03` | **`Top1 399/400`**, `mean\|dV\| 4.72e-04`, `max\|dV\| 5.29e-03` | Exact parity |

*M4 Max optimization progression (inside `mac/`): raw forward improved from `1.666 → 1.368 ms` (`+21.7%`), `RO` dropped `0.375 → 0.181 ms` (`2.07×`), cold 10K-sim MCTS rose `119.1 → 152.3 K sims/s` (`+27.9%`), and warm self-play rose `295.7 → 462.5 K sims/s` (`+56.4%`).*

*Apple M5 Max hardware notes (18-core CPU = 6 Super + 12 Performance cores, 128 GB Unified Memory): raw Metal forward narrows the RTX 4090 gap from `5.07×` (M4 Max) to `3.13×` (M5 Max), and auto-detecting all non-Efficiency core tiers (`DefaultAppleSolverThreads()` = 18 on M5 Max, 10 on M4 Max) raises NEON OpenMP exact endgame solving on 8×19-empty boards from `298.3 Mnps` (`10t`) to **`405.0 Mnps`** (`18t`, `+35.8%`).*

---

### 4.2 Equal-Clock Tournament Benchmarks vs. Egaroucid 7.8.2 (`-nobook`, Color-Swapped)

#### NVIDIA RTX 4090 + i9-13900K (`t=16` Egaroucid 7.8.2, Strict `bot_ms <= eg_ms`)

| Opponent (`t=16` Egaroucid 7.8.2) | Solver Schedule | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock Ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Egaroucid L12** | Scheme A (`Ex16+WDL23`) | 128 | — | `42.58%` | `-51.9` | `5.61 ms` | `~6.0 ms` | `<= 1.00×` |
| **Egaroucid L16** | Scheme A (`Ex16+WDL23`) | 128 | `57 – 18 – 53` | **`51.56%`** | **`+10.9`** | `13.10 ms` | `13.96 ms` | `0.938×` |
| **Egaroucid L20** *(Official)* | Scheme A (`Ex16+WDL23`) | **256** | **`120 – 32 – 104`** | **`53.12%`** | **`+21.7`** | **`32.21 ms`** | `33.98 ms` | `0.948×` |
| **Egaroucid L20** *(Tuned)* | Scheme B (`Ex17+WDL24`) | 128 | **`60 – 17 – 51`** | **`53.52%`** | **`+24.5`** | **`28.35 ms`** | `34.39 ms` | `0.824×` |
| **Egaroucid L22** | Scheme B (`Ex18+WDL25`) | 128 | `46 – 19 – 63` | `43.36%` | `-46.4` | `49.64 ms` | `50.90 ms` | `0.975×` |
| **Egaroucid L24** | Scheme B (`Ex19+WDL26`) | 64 | `22 – 11 – 31` | `42.97%` | `-49.2` | `100.77 ms` | `108.05 ms` | `0.933×` |
| **Egaroucid L25** | Scheme B (`Ex19+WDL26`) | 64 | `19 – 14 – 31` | `40.62%` | `-65.9` | `143.76 ms` | `161.91 ms` | `0.888×` |
| **Egaroucid L26** | Scheme B (`Ex20+WDL27`) | 64 | `25 – 8 – 31` | **`45.31%`** | **`-32.7`** | **`155.59 ms`** | `181.06 ms` | `0.859×` |

#### Apple M4 Max Laptop (`mac/marsv4_metal`, `t=10` Egaroucid 7.8.2 ARM64, `-nobook`)

| Opponent (`t=10` Egaroucid 7.8.2) | Build &amp; Budget (`Ex16+WDL23`) | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock Ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Egaroucid L12** | Baseline (`10 ms` flat) | 16 | `1 – 2 – 13` | `12.50%` | `-338.0` | `9.46 ms` | `8.62 ms` | `1.098×` |
| **Egaroucid L16** | Baseline (`20 ms` flat) | 16 | `4 – 2 – 10` | `31.25%` | `-137.0` | `17.67 ms` | `19.90 ms` | `0.888×` |
| **Egaroucid L16** | Optimized (`0.65×` clock) | 16 | `3 – 3 – 10` | `28.12%` | `-163.0` | `16.00 ms` | `24.47 ms` | `0.654×` |
| **Egaroucid L16** *(32g)* | Optimized (`1.19×` clock) | **32** | **`11 – 3 – 18`** | **`39.06%`** | **`-77.2`** | **`23.86 ms`** | `20.08 ms` | `1.188×` |
| **Egaroucid L20** | Baseline (`50 ms` flat) | 16 | `6 – 1 – 9` | `40.62%` | `-65.9` | `44.83 ms` | `62.22 ms` | `0.721×` |
| **Egaroucid L20** | Optimized (`0.52×` clock) | 16 | `5 – 1 – 10` | `34.38%` | `-112.3` | `31.09 ms` | `59.52 ms` | `0.522×` |
| **Egaroucid L20** | Optimized (`0.79×` clock) | 16 | `7 – 1 – 8` | `46.88%` | `-21.7` | `49.10 ms` | `61.80 ms` | `0.794×` |
| **Egaroucid L20** *(Equal Clock)* | **Optimized (`1.00×` clock)** | **32** | **`13 – 2 – 17`** | **`43.75%`** | **`-43.7`** | **`62.12 ms`** | **`62.12 ms`** | **`1.000×`** |
| **Egaroucid L22** *(Equal Clock)* | **Optimized (`Ex17+WDL24`, `0.98×`)** | **16** | **`6 – 2 – 8`** | **`43.75%`** | **`-43.7`** | **`87.08 ms`** | **`89.22 ms`** | **`0.976×`** |

---

## 5. Analysis: The GPU-vs-CPU Hardware Ratio &amp; the Teacher Horizon

Comparing the desktop **RTX 4090 + i9-13900K** rig against the **Apple M4 Max** laptop exposes two distinct scaling regimes governing Mars v4 vs. Egaroucid under equal wall-clock:

### 5.1 An Architecturally Asymmetric GPU-vs-CPU Fight

Because **Mars v4 runs its neural search on the GPU** while **Egaroucid 7.8.2 runs its pattern-table alpha–beta search entirely on the CPU**, an equal-wall-clock match is fundamentally a contest governed by the host machine's **GPU-to-CPU compute ratio**:

| Axis | RTX 4090 + i9-13900K | Apple M4 Max (Laptop SoC) | Desktop / Laptop Ratio |
| :--- | ---: | ---: | ---: |
| **CPU Side** *(Egaroucid L20 / L22)* | `33.98 ms` / `50.90 ms` *(`t=16`)* | `62.12 ms` / `89.22 ms` *(`t=10`)* | **`1.75× – 1.83×`** |
| **GPU Side** *(Mars v4 Forward `B=256`)* | `948.1 K bd/s` (`0.270 ms`) | `187.1 K bd/s` (`1.368 ms`) | **`5.07×`** |
| **GPU Cold MCTS** *(10K sims)* | `872 K sims/s` *(128-SM)* | `152.3 K sims/s` *(40-core Metal)* | **`5.73×`** |
| **Net GPU / CPU Balance Shift** | **Discrete 450W GPU advantage** | **Strong CPU relative to integrated GPU** | **`~2.8× – 3.1×` higher on 4090 rig** |

This `~2.8×` shift in GPU/CPU balance explains the entire shape of the L12 → L16 → L20 → L22 curves:
- **Short Clocks (`L12`–`L16`, `< 25 ms/mv`) — Batch-Fill Warmup Dominates:** GPU-MCTS needs `~10–15 ms` to grow the tree enough to saturate `B = 256` batches (on M4 Max, `COLD MCTS 1,000s` at `13.8 ms` runs at `73 K/s` with `fill = 66/256`, vs `150 K/s` with `fill = 182/256` at `50 ms`), while Egaroucid's CPU alpha–beta runs at full speed from millisecond 0. On RTX 4090, the `5×` faster GPU clears this warmup hurdle by **L16** (`51.56%`, `+10.9` Elo); on M4 Max, the stronger relative CPU pushes the crossover right (`L12: 12.5%` → `L16: 39.1%` → `L20: 43.8%`).
- **Mid-to-Long Clocks (`L20`–`L22`, `60–90 ms/mv`) — Unified-Memory Cache &amp; Convergence:** Once M4 Max reaches `~60–90 ms/mv`, batch fill saturates and tree reuse + the `2M`-entry unified-memory eval cache push effective search throughput toward `~250–460 K sims/s`. By **L22** (`87.1 vs 89.2 ms/mv`, `0.976×`), M4 Max (`43.75%`, `-43.7` Elo, `Ex17+WDL24`) **matches the RTX 4090's L22 score (`43.36%`, `-46.4` Elo, `0.975×`)**!

### 5.2 Why Surpassing L20 Is Hard When Trained on L20–L22

Across both platforms, once MCTS saturates (`~15–30K+` sims/move), Mars v4 peaks at **L20** (`53.12%` on RTX 4090, `43.75%` on M4 Max) and then flattens onto the **same `~43–45%` plateau** against L22–L26 (`43.36%` on RTX 4090 vs `43.75%` on M4 Max at L22):

1. **Supervised Distillation Ceiling (Imitation vs. Discovery):**
   `marsv4_champion.mars` was trained primarily via supervised distillation on `676,608` Egaroucid-labeled boards (mostly L20–L22 base + `4×` L26 high-depth slice), reaching `Val-4K Top1 = 60.8%` and `MAE = 4.18` discs. Any student trained to imitate a teacher's policy and value function inherits the teacher's blind spots at that horizon—its raw single-evaluation strength is bounded below the teacher.
2. **Search Multiplier Sets the L20 Crossover:**
   To beat its own teacher under equal wall-clock, the student must convert fast GPU evaluation into deeper MCTS lookahead than the teacher's fixed-depth CPU search:
   - On **RTX 4090**, `32 ms` buys **`~28,000` unified MCTS simulations**, pushing past L20 (`53.12%`, `+21.7` Elo over 256g). Notice the RTX 4090 scaling law: `388 K/s` (1-SM) → `44.34%`, `602 K/s` → `48.05%`, `864–872 K/s` → `51.17% → 53.12%`.
   - On **Apple M4 Max**, `62 ms` buys **`~10,000–14,000` simulations**—landing directly on the RTX 4090 `388 K/s` curve (`43.75%` vs `44.34%`!). Both machines follow the **exact same MCTS simulation-count scaling law**.
3. **Endgame Solver Depth Asymmetry:**
   At L20–L22, Egaroucid switches to exact/WDL solving deeper in the endgame than `Ex16+WDL23`. Raising M4 Max's schedule to `Ex17+WDL24` at L22 cut average disc loss from `-7.06d` (L20) to **`-5.00d`** (L22) while holding `43.75%`; similarly, on RTX 4090, `Ex17+WDL24` lifted L20 to `53.52%` at `0.824×` clock and `Ex20+WDL27` held `45.31%` against L26.
4. **How to Break Cleanly Past the Teacher Ceiling:**
   Surpassing L22–L26 without increasing the `32,666`-parameter budget requires moving beyond supervised distillation to **value-iterated self-play RL** (such as `./marsv4 gumbel-selfplay` / Gumbel-MuZero with exact endgame ground truth + TD($\lambda$) targets) and/or higher-depth L26–L30 DAgger relabeling on disagreements where MCTS overturns the L20 prior.

---

## 6. Training &amp; Verification Pipeline

- **Optimizer (`src/mp2s_optimizer.h`, `src/marsv4_train.cu`):**
  - Default **`MP-2S`** (Matched Power-$p$ Kronecker Metric-Polar, $p = 1/4$, `rms_graft`, covering 34 matrix slots = `87.5%` of parameters) + **WSD `1 - sqrt(q)` cooling** + SWA tail averaging.
  - Runs at `~9.3 s/epoch` on RTX 4090 with TF32 Tensor Cores (`~23 min` for 150 epochs on `676,608` boards), achieving `Val-4K Top1 = 60.9%`, `<=2d = 76.5%`, `MAE = 3.96d`.
- **Deterministic Verification Gates (`./marsv4 test` / `./mac/marsv4_metal test --full`):**
  1. Bitboard SWAR + `Perft(1..5)` exact match (`4, 12, 56, 244, 1396`)
  2. SIMD (AVX2 / NEON) 4-lane bitboard parity (2,000 boards, `0` errors) + Exact/WDL solver soundness vs reference minimax (96 boards, `0/0/0` errors)
  3. Exact 12-FLOP dyadic $S^2$ halving (`1.67e-16`) + 128-loop unitarity (`2.22e-16`)
  4. `LOMG` v11 checkpoint integrity (`32,666` params)
  5. Exact $D_4$ equivariance (`max|dV| = 0.00e+00`, `max|dM| = 1.79e-07`, `max|dLogit| = 2.29e-05`)
  6. Bit-accurate `FP32` / `Q1.15` / `INT8` parity (`OOD Probe-400`: `100.0%` legal, `MAE = 0.350 / 0.350 / 0.349`) + GPU-vs-CPU parity (`399/400` Top-1, `max|dV| = 5.29e-03`)
