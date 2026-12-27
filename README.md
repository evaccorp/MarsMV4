<p align="center">
  <img src="mars4.svg" alt="Mars v4 Logo" width="110" />
</p>

# Mars v4

**A `63.80 KB` (`31.90 KB` INT8) Native-$S^2$ Spinor Othello Engine & Trainer — `53.12%` (`+21.7` Elo) vs 16-Thread Egaroucid 7.8.2 Level 20 under Strict Equal Clock.**

> For the full mathematical specification, exact parameter breakdown, and cross-platform RTX 4090 / i9-13900K vs. Apple M4 Max Metal 3.1 benchmarks, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

Mars v4 (`MarsV4_H4_MasterV4_L26`, **`32,666` parameters**) combines a native-$S^2$ Landau–Lifshitz–Gilbert (LLG) spinor architecture, a 15-region unburied Front Macro-Spinor PDE, a **128-SM unified single-tree GPU-MCTS** driven by fused Ada Lovelace (`sm_89`) inline-PTX Tensor-Core kernels (**`948K bd/s`** raw forward / **`872K–918K sims/s`** unified search), and a multi-threaded AVX2+BMI2 exact endgame solver (**`522 Mnps`**).

This standalone repository includes:
- The champion checkpoint (`weights/marsv4_champion.mars`, `LOMG` v11, `32,666` params)
- The fused CUDA/PTX engine + exact endgame solver (`src/marsv4.cu`)
- A zero-CUDA pure C++20/AVX2 CPU reference evaluator (`src/marsv4_cpu.cpp`, `src/marsv4_cpu_ref.h`)
- The accelerated CUDA trainer (`src/marsv4_train.cu`, TF32 Tensor Cores + `MP-2S` / `WSD 1-sqrt(q)` + `AdamW`)
- The complete reproducible `58 MB` training & held-out validation dataset (`data/` + `data/SHA256SUMS.txt`)

---

## Quick Start

### GPU Build (`nvcc`, default `CUDA_ARCH=sm_89`)

```bash
# 1. Build ./marsv4 (set CUDA_ARCH=sm_86 / sm_90 etc. for other GPUs)
make

# 2. Run deterministic CPU + GPU-vs-CPU parity verification tests
./marsv4 test

# 3. Play interactive Othello in the terminal (50 ms/move, Black = human)
./marsv4 play --movetime 50 --human black
```

### Pure-CPU Build (No CUDA / `nvcc` Required)

```bash
# Build pure C++20/AVX2 reference binary ./marsv4_cpu
make cpu

# Run pure-CPU verification suite (bitboard, perft, S^2 dyadic/unitarity, D4 equivariance, Q1.15/INT8 parity)
./marsv4_cpu test

# Evaluate a board on CPU
./marsv4_cpu eval --turn B
```

### Apple Silicon Build (macOS Metal 3.1 + ARM64 NEON, No CUDA Required)

```bash
# Build ./mac/marsv4_metal and ./mac/marsv4_cpu (zero edits to src/)
make -C mac

# Run deterministic NEON CPU + Metal-vs-CPU parity verification tests
./mac/marsv4_metal test --full

# Benchmark Metal 3.1 forward throughput + unified-memory GPU-MCTS
./mac/marsv4_metal bench --movetime 50

# Verify all 6 Metal training gates (L0, D4, 128-loop S^2, FP64 gradcheck, Q1.15, MP-2S)
./mac/marsv4_metal train --verify

# Train Mars v4 locally on Apple Silicon (Metal 3.1 + MPS SGEMM + MP-2S/WSD)
./mac/marsv4_metal train \
  --data data/eg_master_v4_clean_v4.egd4 \
  --extra-val data/val_l22_clean.egd4 \
  --probe data/othello8_val_probe_400.bin \
  --opt mp2s \
  --epochs 2 \
  --out weights/smoke.mars
```

### CLI Commands

```bash
# Interactive terminal play (ASCII board, legal moves, PV, winrate, disc margin, sims/s)
./marsv4 play --movetime 50 --human black          # GPU-MCTS + exact endgame solver
./marsv4 play --movetime 50 --human white --no-solver  # 100% pure GPU-MCTS (no endgame solver)
./marsv4 play --cpu --human black                  # Pure-CPU mode (0 GPU calls)

# Fused 128-SM PTX forward throughput (bd/s) + GPU-vs-CPU parity + unified GPU-MCTS sims/s
./marsv4 bench --movetime 50

# Evaluate any 64-character board string (X=Black, O=White, .=Empty)
./marsv4 eval --board "...........................OX......XO..........................." --turn B --movetime 50
./marsv4 eval --board "...........................OX......XO..........................." --turn B --cpu

# Self-play showcase (or pass --out samples.azb for high-throughput GPU self-play data generation)
./marsv4 selfplay --games 2 --movetime 50

# Verification suite (--cpu runs strictly 0 GPU calls; omit --cpu to include GPU-vs-CPU parity)
./marsv4 test --cpu
./marsv4 test

# Reproduce or re-train Mars v4 from scratch on the bundled 58 MB dataset
./marsv4 train \
  --data data/eg_master_v4_clean_v4.egd4 \
  --extra-val data/val_l22_clean.egd4 \
  --probe data/othello8_val_probe_400.bin \
  --opt mp2s \
  --out weights/retrained.mars

# GTP interface for tournament harnesses
./marsv4 gtp --movetime 50 --solver-empties 16 --wdl-empties 23

# Publication hygiene & SHA-256 dataset integrity check
make check-clean
```

---

## Verified Equal-Clock Benchmarks (vs 16-Thread Egaroucid 7.8.2)

*All live matches measured on RTX 4090 (`sm_89`) + 16-thread CPU against `t=16` Egaroucid 7.8.2 under strict equal wall-clock (`bot_ms <= eg_ms`), color-swapped openings, `MarsV4_H4_MasterV4_L26` (`32,666` params = `63.80 KB Q1.15 / 31.90 KB INT8`).*

### 1. Headline 256-Game & 128-Game Equal-Clock Results (`L16` / `L20` / `L26`)

| Opponent (`t=16` Egaroucid 7.8.2) | Schedule | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Time Ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Egaroucid L16** | Scheme A (`Ex16+WDL23`) | 128 | `57 - 18 - 53` | **`51.56%`** | **`+10.9`** | `13.10 ms` | `13.96 ms` | `0.938x` |
| **Egaroucid L20** *(Official 256g)* | Scheme A (`Ex16+WDL23`) | **256** | **`120 - 32 - 104`** | **`53.12%`** | **`+21.7`** | **`32.21 ms`** | `33.98 ms` | `0.948x` |
| **Egaroucid L20** *(Tuned Ratio)* | Scheme B (`Ex17+WDL24`, `cap=0.95x`) | 128 | **`60 - 17 - 51`** | **`53.52%`** | **`+24.5`** | **`28.35 ms`** | `34.39 ms` | `0.824x` |
| **Egaroucid L22** | Scheme B (`Ex18+WDL25`, `cap=0.85x`) | 128 | `46 - 19 - 63` | `43.36%` | `-46.4` | `49.64 ms` | `50.90 ms` | `0.975x` |
| **Egaroucid L24** | Scheme B (`Ex19+WDL26`, `cap=0.85x`) | 64 | `22 - 11 - 31` | `42.97%` | `-49.2` | `100.77 ms` | `108.05 ms` | `0.933x` |
| **Egaroucid L25** | Scheme B (`Ex19+WDL26`, `cap=0.90x`) | 64 | `19 - 14 - 31` | `40.62%` | `-65.9` | `143.76 ms` | `161.91 ms` | `0.888x` |
| **Egaroucid L26** | Scheme B (`Ex20+WDL27`, `cap=0.90x`) | 64 | `25 - 8 - 31` | **`45.31%`** | **`-32.7`** | **`155.59 ms`** | `181.06 ms` | `0.859x` |

*(0%-solver pure GPU-MCTS ablation controls: `42.19%` vs L18 over 64g, `38.28%` vs L22 over 64g. Full L4→L14 hardware crossover ladder under Scheme A: L4 `5.86%` @ `0.15ms`, L8 `1.56%` @ `0.53ms`, L10 `20.70%` @ `1.78ms`, L12 `42.58%` @ `5.61ms`, L14 `48.83%` @ `8.92ms`, L16 `51.56%` @ `13.10ms`, L18 `40.23%` → `44.14%` Scheme B.)*

### 2. Monotonic 128-SM Single-Tree GPU-MCTS Scaling Law (256g vs `t=16` Egaroucid L20)

| Search Engine Configuration | Throughput (`sims/s`) | Tree Topology | Checkpoint | 256g W – D – L | Score | Elo |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: |
| `1-SM`, `B=128` | `388 K/s` | 1 Unified Tree | `H4_Synth_v85` | `93 - 41 - 122` | `44.34%` | `-39.4` |
| `128-SM`, `B=128` | `602 K/s` | 1 Unified Tree | `H4_Synth_v85` | `104 - 38 - 114` | `48.05%` | `-13.6` |
| `128-SM`, `B=256` | `864 K/s` | 1 Unified Tree | `H4_Synth_v85` | `113 - 36 - 107` | `51.17%` | `+8.1` |
| **`128-SM`, `B=256`** | **`872 K/s`** (`918 K/s` @ 200ms) | **1 Unified Tree** | **`H4_MasterV4_L26`** | **`120 - 32 - 104`** | **`53.12%`** | **`+21.7`** |
| *Ablation: 4 Split Trees `B=256`* | *`1,363 K/s`* | *4 Shallow Trees* | *`H4_Synth_v85`* | *`s1..s4` only* | *`39.84%`* | *`-8.6% vs 1-tree`* |

### 3. Engine Kernel Breakdown & Sacred 0%-Leak Validation Metrics

- **Fused `sm_89` PTX Tensor-Core Forward (`B=256`):** **`948K bd/s`** (`0.270 ms/batch` = `L0 0.022` + `AxS0 0.004` + `9×Attn 0.119` + `9×React 0.055` + `V-Cycle 0.021` + `Macro+Readout 0.045 ms`).
- **Held-out Validation (`marsv4_champion.mars`):**
  - `Val-4K` (last 4,000 boards of `eg_master_v4_clean_v4.egd4`): `Top1 = 60.8%`, `<=2d = 75.8%`, `AvgDrop = 1.85d`, `ValS = 92.5%`, `MAE = 4.18d`.
  - `ExtraVal L22` (`val_l22_clean.egd4`, 1,000 boards): `Top1 = 60.0%`, `<=2d = 76.7%`, `AvgDrop = 1.87d`, `ValS = 93.7%`.
  - `OOD Probe 400` (`othello8_val_probe_400.bin`): `Leg = 100.0%`, `Top1 = 43.2%`, `Near = 63.5%`, `ValS = 93.9%`, `MAE = 0.350` (`Q1.15 = 0.350`, `INT8 = 0.349`!).
- **Mathematical Verification Gates (`./marsv4 train --verify`):**
  - Gate 1 (Exact $D_4$ Equivariance): `max|dV| = 2.38e-7`, `max|dM| = 1.49e-7`, `max|dPol| = 4.77e-7`.
  - Gate 2 (128-Loop $S^2$ Unitarity): `max | ||s|| - 1 | = 2.43e-13`.
  - Gate 3 (FP64 Central FD Gradcheck): `max_rel = 3.02e-5`.

---

## Architecture Overview (`32,666` Params = `63.80 KB Q1.15` / `31.90 KB INT8`)

```text
  64-Bit SWAR Bitboard (my, opp)
      │
      ▼
  [Layer-0 SWAR Hopf PDE]  (0 params)
      │  • 18 structural features/sq + 3 pairwise-disjoint 2-bit ray-gauge links (d >= 2)
      │  • Deg-2 quadratic + discrete phase vector phi[13]
      ▼
  [S^2 Spinor Embedding]  ->  S0 [64 squares, H=24 heads x S^2 (D=72)]
      │
      ▼
  [Micro Stage 0 (K1 = 3 weight-tied ticks)]
      │  • Attention: 11 Jacobi-whitened analytical Green's ops (0 magic numbers)
      │               + rank-2 D4 orbit pair bias + 2-bit ray-gauge links
      │               + uniaxial+DM M_qk (7 params/head) -> native S^2 Cayley-Mobius LLG step
      │  • Reaction:  Axial 144 -> 16 -> 48 (3x16 MMA tile, SiLU) -> 16 -> 72 -> S^2 LLG step
      ▼
  [2-Level Kadanoff V-Cycle (64 -> 17 -> 64)]
      │  • Untied SO(3) corner subring (6 canonical slots) + 7-channel prolongation
      ▼
  [Micro Stage 1 (K2 = 6 weight-tied ticks)]  (same S^2 Attention + Reaction structure)
      │
      ▼
  [SO(3) Kadanoff Restriction (64 -> 15 regions)] -> M_raw [15, 72]
      │
      ▼
  [Unburied Front 15-Region Macro-Spinor LLG PDE (Km = 4 ticks)] -> M_fin [15, 72]
      │  • 44 exact D4-equivariant directed region-pair orbits (decay=true)
      ▼
  [Decoupled Thin Readouts (0% buried MLP)]
      ├── Value/Margin (val_feat = 664: mean[6x72] + std(Q_in,Q_out,E)[3x72] + ||M_raw||[16])
      │     • V_val[4x664] with 1D phase FiLM-SiLU residual -> tanh(v)
      │     • V_mar[2x664] pure-linear disc margin head     -> tanh(m)
      └── Policy (pol_hid = 16, shared low-rank basis B_pol)
            • Per-type M_raw / M_fin gates g_dual[4x16] + value-to-policy feedback (W_pmfin @ u_val)
            • Saturating pure-spinor legality branch (-alpha_leg * softplus(-z_leg), 100% legal unmasked)
```

### Engine Highlights
- **Inline-PTX FP16 Tensor Cores (`mma.sync.aligned.m16n8k16`):** The 4-layer axial reaction MLP (`72 -> 16 -> 48 -> 16 -> 72`) executes register-to-register with fused PTX SiLU (`ex2.approx.ftz` + `rcp.approx.ftz`) and fused $S^2$ LLG normalization — zero activation SMEM round-trips and zero cuBLAS dispatch overhead.
- **128-SM Coherent Single-Tree GPU-MCTS (`k_mcts_select_single_multism`):** All 128 SMs cooperatively traverse a single `4M`-node VRAM arena and `2M`-entry tear-free locked eval cache using L2-coherent loads (`ld.global.cg`), `__threadfence()`, and global atomics inside captured CUDA Graphs — delivering `2.23x` deeper unified trees than 1-SM selection and avoiding the `-8.6%` Elo collapse of split-tree root parallelism.
- **CPU AVX2 Exact Endgame Solver:** 4-lane simultaneous Kogge-Stone `LegalMovesAvx2`/`FlipsAvx2`, unrolled bottom-4-ply leaf evaluators (`Eval1..Eval4`), exact stability cutoffs, 2-way `8M`-entry lock-free TT, and OpenMP task-YBWC (`522 Mnps` on 24 threads).

---

## Reproducible Dataset & Accelerated Training

### Bundled Dataset (`data/`, `58 MB`, verified via `data/SHA256SUMS.txt`)

| File | Size | Contents |
| :--- | ---: | :--- |
| `data/eg_master_v4_clean_v4.egd4` | `58 MB` | `680,608` boards (`676,608` D4-diverse base + `4x` L26 high-depth train + `4,000` sacred 0%-leak validation tail) |
| `data/val_l22_clean.egd4` | `86 KB` | `1,000` held-out Egaroucid L22 validation positions |
| `data/val_l22_dagger_1k.egd4` | `86 KB` | `1,000` held-out L22 DAgger midgame/endgame positions |
| `data/othello8_val_probe_400.bin` | `119 KB` | `400` out-of-distribution probe positions (with multi-move optimal/near-optimal masks) |

Verify dataset integrity at any time:
```bash
(cd data && sha256sum -c SHA256SUMS.txt)
```

### One-Command Training Reproduction

`./marsv4 train` enables **TF32 Tensor Cores (`CUBLAS_TF32_TENSOR_OP_MATH`)** by default and supports two optimizers:

1. **Modern Accelerated Training (`--opt mp2s`, default):**
   Uses **Matched Power-$p$ Kronecker Metric-Polar (`MP-2S`, $p=1/4$, `rms_graft`, `34` matrix slots = `87.5%` of params)** + **WSD `1 - sqrt(q)` cooling quench** + exact 12-FLOP dyadic $S^2$ dynamics + SWA tail averaging.
   ```bash
   ./marsv4 train \
     --data data/eg_master_v4_clean_v4.egd4 \
     --extra-val data/val_l22_clean.egd4 \
     --probe data/othello8_val_probe_400.bin \
     --opt mp2s \
     --epochs 150 \
     --out weights/retrained_mp2s.mars
   ```
   - **RTX 4090 Speed & Quality:** `~9.3 s/epoch` (`~23 min` for full 150 epochs on `676,608` boards), reaching **`Val-4K Top1 = 60.9%`**, **`<=2d = 76.5%`**, **`Drop = 1.69d`**, **`MAE = 3.96d`** (improving disc MAE by **`-0.22d`** over the original AdamW champion's `4.18d`!).

2. **Exact Original Mars v4 Baseline (`--opt adamw`):**
   Uses GPU-resident decoupled AdamW with cosine decay + SWA.
   ```bash
   ./marsv4 train \
     --data data/eg_master_v4_clean_v4.egd4 \
     --extra-val data/val_l22_clean.egd4 \
     --probe data/othello8_val_probe_400.bin \
     --opt adamw \
     --epochs 150 \
     --out weights/retrained_adamw.mars
   ```

3. **Quick 2-Epoch Speed / Smoke Check:**
   ```bash
   ./marsv4 train --data data/eg_master_v4_clean_v4.egd4 --extra-val data/val_l22_clean.egd4 \
     --probe data/othello8_val_probe_400.bin --opt mp2s --epochs 2 --out weights/smoke.mars
   ```

---

## Repository Layout

```text
.
├── Makefile                      # GPU (`make`) and pure-CPU (`make cpu`) builds, `test`, `check-clean`
├── README.md                     # Documentation, benchmarks, and training guide
├── ARCHITECTURE.md               # Full spinor architecture + RTX 4090 vs. Apple M4 Max benchmarks
├── mars4.svg                     # Crushed minimalist vector logo
├── LICENSE                       # MIT + NO CLAUDE License (MITNC-1.0)
├── src/
│   ├── othello8.h                # Standalone 64-bit SWAR Othello bitboard, D4 symmetries, ASCII/board I/O
│   ├── mp2s_optimizer.h          # MP-2S (p=1/4) Kronecker Metric-Polar optimizer + WSD + 12-FLOP dyadic S^2
│   ├── marsv4_cpu_ref.h          # Zero-CUDA pure C++20/AVX2 CPU reference + exact FP64/Q1.15/INT8 oracle
│   ├── marsv4.cu                 # 128-SM PTX GPU-MCTS + AVX2 Exact Endgame Solver + CLI router
│   ├── marsv4_train.cu           # Accelerated TF32 / MP-2S / WSD / AdamW trainer
│   └── marsv4_cpu.cpp            # Standalone pure-CPU CLI (`make cpu` -> ./marsv4_cpu)
├── mac/
│   ├── Makefile                  # Apple Silicon Metal 3.1 + ARM64 NEON build (`make -C mac`)
│   ├── immintrin.h               # Drop-in ARM64 NEON SIMD shim for unmodified src/ compilation
│   ├── exact_solver.h            # Portable ARM64 NEON exact/WDL endgame solver
│   ├── marsv4_metal.metal        # Fused Metal 3.1 simdgroup_matrix forward + unified-memory MCTS shaders
│   └── marsv4_metal.mm           # Objective-C++ Metal runtime, GPU-MCTS, and CLI/GTP engine
├── weights/
│   └── marsv4_champion.mars      # All-time champion checkpoint (32,666 params, LOMG v11)
├── data/
│   ├── eg_master_v4_clean_v4.egd4   # 58 MB reproducible training + 4K val dataset
│   ├── val_l22_clean.egd4           # 1,000 held-out L22 validation boards
│   ├── val_l22_dagger_1k.egd4       # 1,000 held-out L22 DAgger validation boards
│   ├── othello8_val_probe_400.bin   # 400 OOD probe boards
│   └── SHA256SUMS.txt               # Relative-path SHA-256 manifest
└── tools/
    └── check_clean_release.sh    # Zero-PII, relocatability, and SHA-256 release audit
```
