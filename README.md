<p align="center">
  <img src="mars4.svg" alt="Mars v4 Logo" width="110" />
</p>

# Mars v4 — Native-$S^2$ Spinor Othello Engine & Trainer (Research Preview)

**Status: preliminary, author-reported research preview. Not independently verified, and the match/training results below are not reproducible from this repository alone.**

Mars v4 is a **32,666-parameter** native-$S^2$ spinor Othello engine (`L2_MarsV4_H4_Synthesis`, spec 4, checkpoint format `LOMG` v11) with a CUDA/PTX inference and search stack, an AVX2 CPU reference, an Apple Silicon Metal/NEON backend, and a CUDA trainer. The bundled checkpoint `weights/marsv4_champion.mars` is **130,680 bytes of FP32 weights** (127.6 KiB, including a 16-byte header; 32,666 × 4 bytes + header). The frequently cited **63.80 KiB (Q1.15)** and **31.90 KiB (INT8)** figures are **derived** 2-byte/1-byte-per-parameter sizes, **not on-disk artifacts**; no quantized runtime engine or quantized weight file ships with the repository.

> **Read this first**
> - **No independent verification:** No third-party/independent audit report ships with this repository, and there are no raw match/benchmark logs, PGNs, opening lists, match harnesses, seeds/configuration/environment receipts, dataset generator/teacher scripts, or checkpoint-to-dataset binding. A CPU/NEON self-test CI workflow is checked in (`.github/workflows/ci.yml`), but it does not run CUDA GPU tests, matches, or throughput benchmarks, and its results are not evidence for the match/performance claims here. All match, Elo, throughput, training, and validation numbers are **author-reported** and **unverified**.
> - **Self-tests are not independent verification:** The test commands in this repository are developer self-tests. Passing them does not establish competitive strength, generalization, or correctness beyond the tested paths.
> - **Preliminary headline result:** The 256-game L20 row reported by the authors is W–D–L **120–32–104** (score **53.125%**, draws counted as ½), reported at **+21.7 Elo**. A 95% score confidence interval computed from W/D/L variance is **[47.41%, 58.84%]**; the corresponding 95% Elo interval is **[-18.0, +62.1]** ($z \approx 1.07$, two-sided $p \approx 0.28$). That is statistically indistinguishable from parity. There was no pre-registration and no multiplicity control across the many post-hoc rows/schedules reported.
> - **The headline system includes the endgame solver:** The L20 schedule is `Ex16+WDL23`, so solver output is part of the result. There is no matched no-solver L20 ablation; the only no-solver controls reported by the authors are 64-game rows against L18 and L22. The headline cannot be attributed to the neural network alone.
> - **Time controls are not equal clocks:** The RTX rows used a one-sided average cap (`bot_ms <= eg_ms`, ratios `0.824x`–`0.975x`), not equality, with no per-move time-compliance logs. The Apple Silicon table contains clock ratios up to `1.188x` (> 1.0) and a displayed `62.12 ms / 62.12 ms` pair without raw timing data. Sample sizes range from 16 to 256 games across different opponent settings, solver schedules, and clocks.
> - **No clean validation split:** See [Dataset, labels, and leakage](#dataset-labels-and-leakage) and [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md). There is no untouched test split. The last 4,000 rows of the main file are an internal validation/selection tail, `val_l22_clean.egd4` is adjacent to training lines, and `val_l22_dagger_1k.egd4` is not held out (971/1,000 D4 overlap with training). Source records have no game/trajectory IDs, so no game-level split is possible from the shipped data.
> - **Labels are sparse:** 37.16% of legal square-cells carry `-128`, and most positions with ≥7 legal moves label only 6 moves. See [Dataset, labels, and leakage](#dataset-labels-and-leakage).
> - **Quantization is simulated only:** There is no Q1.15 or INT8 engine/artifact. Probe metrics for "Q1.15" and "INT8" come from CPU FP64-simulated quantized arms over the FP32 checkpoint (the current self-test also compares against the actual FP32 CPU runtime; INT8 uses per-span symmetric weights with Q1.15 states/features, and nonlinear math stays FP64). See [Quantization simulation and self-test gates](#quantization-simulation-and-self-test-gates).
> - **License:** Custom source-available **MITNC-1.0**, not OSI-approved and not MIT. It includes anti-Anthropic/affiliate exclusions, a broad derivative/benchmark flow-down clause, a text/data-mining reservation, and no governing law/venue. It is not legal advice; see [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [License, provenance, and security](#license-provenance-and-security).
> - **Hardware requirements are non-trivial:** See [Requirements](#requirements). The Metal backend allocates its ~3.67 GiB MCTS arena lazily on first search/bench, reaching about 4 GiB unified memory when the endgame solver is constructed.
> - **Do not use as production or tournament software:** This is research code; inputs, files, and GTP connections should be treated as untrusted. See [SECURITY.md](SECURITY.md) and [MODEL_CARD.md](MODEL_CARD.md).

Additional documentation: [ARCHITECTURE.md](ARCHITECTURE.md) (architecture, parameter table, systems details, author-reported cross-platform numbers), [MODEL_CARD.md](MODEL_CARD.md), [NOTICE.md](NOTICE.md), [SECURITY.md](SECURITY.md), [CITATION.cff](CITATION.cff), [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md), and [tools/audit_dataset.py](tools/audit_dataset.py).

---

## What this repository contains

- **Bundled checkpoint:** `weights/marsv4_champion.mars`, FP32 `LOMG` v11, spec 4, 32,666 parameters, `K1=3`, `K2=6`, `Km=4`, 130,680 bytes. The checkpoint header does not record a training seed, dataset digest, commit, or epoch count, and its selection criterion is undocumented. It is the bundled checkpoint, not an established best model.
- **CUDA/PTX engine + endgame solver + trainer source:** `src/marsv4.cu`, `src/marsv4_train.cu`.
- **Pure C++20/AVX2 CPU reference source:** `src/marsv4_cpu.cpp`, `src/marsv4_cpu_ref.h`.
- **Apple Silicon backend source:** `mac/` (Metal MSL 3.0/3.1 + ARM64 NEON; macOS 13+ required).
- **Bundled datasets with documented limitations:** `data/` (see sizes and caveats below), digests in [data/SHA256SUMS.txt](data/SHA256SUMS.txt), split/overlap notes in [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md), and audit tool [tools/audit_dataset.py](tools/audit_dataset.py).
- **Release-hygiene script:** `tools/check_clean_release.sh` (executable; scans text/binary strings and checks data/weights SHA-256 manifests; it is not a schema, label, or overlap validator).
- **Research documentation:** `README.md`, `ARCHITECTURE.md`, `MODEL_CARD.md`, `NOTICE.md`, `SECURITY.md`.

No prebuilt binaries or generated shader includes ship in this repository. Build from source; compiled executables (gitignored) and `mac/marsv4_metal_src.inc` (generated by `make -C mac` from `mac/marsv4_metal.metal` using `od`/`awk`) are created locally. Repository scripts are executable.

---

## Requirements

| Target | Requirements |
| :--- | :--- |
| **NVIDIA/CUDA build** (`src/`, root `Makefile`) | Linux on **x86-64-v3-class** host with **AVX2 + FMA + BMI2** (`NATIVE_ARCH=1` uses `-march=native`; set `NATIVE_ARCH=0` for portable `-mavx2 -mfma -mbmi2 -mpopcnt` flags; there is no non-x86 or pre-AVX2 fallback); a GCC-compatible C++20 compiler with **OpenMP** (`-fopenmp`); **NVCC/CUDA toolkit** supporting the target architecture and **cuBLAS** (`-lcublas`). Default `CUDA_ARCH=sm_89` (Ada Lovelace); override with e.g. `make CUDA_ARCH=sm_86` or `sm_90`. The engine allocates roughly **3.9 GB VRAM** up front for the 4,194,304-node arena and 2,097,152-entry eval cache; when the endgame solver is constructed it also allocates host-side transposition tables (~256 MB + ~64 MB MPC table). |
| **Pure-CPU reference** (`make cpu`) | Root `Makefile` builds a C++20 CPU reference on Linux x86-64-v3-class (GCC default, `NATIVE_ARCH=1` → `-march=native`, AVX2/BMI2/FMA, `OPENMP=1` default) and on macOS via the `mac/immintrin.h` NEON shim (`clang++`, `-mcpu=native`, `OPENMP=0` default; `OPENMP=1` requires libomp). `NATIVE_ARCH=0` selects portable baseline flags (`-mavx2 -mfma -mbmi2 -mpopcnt` on x86-64, no `-march=native`). Builds without OpenMP run single-threaded; probe parity is parallelized when OpenMP is enabled. |
| **Apple Silicon build** (`mac/`) | Apple Silicon Mac running **macOS 13 or newer** with a working Metal compiler. The backend requires MSL 3.0 (`atomic<float>`); it uses MSL **3.1 on macOS 14+** and MSL **3.0 on macOS 13**, and macOS 12 or older fails at startup with a clear error. The macOS 15+ `MTLMathModeFast` path is used when available. Requires `clang++` and POSIX `od`/`awk` (used to generate the embedded shader `.inc` during a clean build; `xxd` is no longer required). **Homebrew `libomp` is optional:** the default `OPENMP=auto` enables OpenMP when libomp is found via `brew --prefix libomp`/`pkg-config`; otherwise OpenMP is omitted and the build is single-threaded. The MCTS tree/cache arena (~**3.67 GiB** of unified buffers) is allocated lazily on the first search/bench; the endgame solver adds ~320 MiB when constructed, so plan for about **4 GiB unified memory** when running search/play (`test`/forward-only modes avoid the MCTS footprint). |

The authors' benchmark machine is described as an RTX 4090 (`sm_89`) + i9-13900K desktop and an Apple M4 Max laptop (40-core GPU, 14-core CPU, 36 GB unified memory). These machine descriptions and all associated benchmarks are author-reported. A separate verification host (Apple M4 Pro, 24 GiB) reproduced the Mac build and self-tests only; no CUDA GPU or x86-64 execution was available there.

---

## Quick Start

> Build from source. No prebuilt binaries or generated includes ship; the commands below build locally.

### NVIDIA CUDA build (Linux x86-64, NVCC + cuBLAS + GCC/OpenMP)

```bash
# 1. Build; default CUDA_ARCH=sm_89 (override e.g. CUDA_ARCH=sm_86)
make

# 2. Self-tests (GPU + CPU paths). Use --cpu for CPU-only tests.
#    Every probe board is evaluated and a missing/malformed probe fails the test;
#    --full is accepted but the test already uses the full probe.
./marsv4 test
./marsv4 test --cpu

# 3. Interactive terminal play (Black = human; 50 ms/move)
#    Default play/eval/selfplay controls: --solver-empties 16, --wdl-empties 23, --solver-threads 16.
./marsv4 play --movetime 50 --human black
```

### Pure-CPU reference build (Linux x86-64/GCC + AVX2 + BMI2 + OpenMP; no NVCC)

```bash
make cpu                        # root Makefile supports Linux x86-64 GCC/OpenMP and macOS clang++/NEON
./marsv4_cpu test               # defaults to the full 400-board fail-closed probe gate (--full also accepted)
./marsv4_cpu eval --turn B
```

### Apple Silicon build (macOS 13+, Metal MSL 3.0/3.1 + ARM64 NEON)

```bash
# Builds mac/marsv4_metal and mac/marsv4_cpu and generates mac/marsv4_metal_src.inc from the .metal source
# via od/awk. Requires macOS 13+ (MSL 3.0; MSL 3.1 on macOS 14+; older macOS fails with an error),
# clang++, and optional libomp for OpenMP.
# MCTS arena (~3.67 GiB) is allocated lazily on first search; allow ~4 GiB unified memory at runtime.
make -C mac

# Self-tests (full 400-board probe; fail closed; --full also accepted).
./mac/marsv4_metal test --full
./mac/marsv4_metal test --cpu --full
make -C mac check-syntax        # compile-check the Metal runtime without linking or running Metal

# Author-reported throughput/MCTS benchmark (needs Metal; --cpu is not supported for bench).
./mac/marsv4_metal bench --movetime 50
```

### Command-line notes and supported modes

- **`--cpu` support differs by binary and mode:**
  - CUDA binary (`./marsv4`): `--cpu` is handled for `test`, `eval`, `play`, and `selfplay`. It is **not** handled for `bench`, `gumbel-selfplay`, or `gtp`, which construct the CUDA engine.
  - Metal binary (`./mac/marsv4_metal`): `--cpu` is handled only for `test` and `eval`; requesting `--cpu` with `play`, `selfplay`, `bench`, or `gtp` exits with an error.
  - Standalone `./marsv4_cpu` always runs on CPU and supports `test`, `eval`, `bench`, and `play`.
- **Endgame solver defaults:** CUDA `play`/`eval`/`selfplay` default to `--solver-empties 16 --wdl-empties 23 --mpc-empties 0 --solver-threads 16`; Metal `play` defaults to the same thresholds with `--solver-threads 10`. The 24-thread figure in the author-reported 522 Mnps benchmark is **not** the default. `--mpc-empties` is opt-in (default 0) and uses approximate heuristic bounds when enabled.
- **GTP mode:** by default, `gtp` **disables the solver** (`solver-empties = 0`, `wdl-empties = 0`, `mpc-empties = 0`) unless `--solver-empties`/`--wdl-empties`/`--mpc-empties` are passed. `--wdl-cap-frac` defaults to `-1`. Both backends now implement GTP 2 command/error handling with bounded parsing and coordinate/legality validation. Interactive/GTP solver calls pass finite budgets and use explicit timeout status/flags: the portable `mac/exact_solver.h` API accepts a trailing `bool* out_timed_out` on both `SolveBestMove` and `SolveWdlBestMove` (CUDA's in-file solver uses `bool* out_timed_out` on `SolveBestMove` and a timed-out WDL return status), and measured solver time is subtracted from the remaining MCTS clock budget before fallback. Deterministic self-tests and batch self-play/Gumbel exact label generation remain intentionally unbounded. GTP remains experimental with no exhaustive robustness/race proof; do not expose it to untrusted peers and validate timed behavior before tournament use.
- **Self-play / Gumbel self-play (CUDA only):** `./marsv4 selfplay --games 2 --movetime 50` runs GPU self-play. `./marsv4 gumbel-selfplay --out samples.azb` **requires `--out <path.azb>`**; omitting it raises an error. `gumbel-selfplay` does not support `--cpu`.
- **Training example (CUDA only; smoke run, not a reproduction recipe):**
  ```bash
  ./marsv4 train \
    --data data/eg_master_v4_clean_v4.egd4 \
    --extra-val data/val_l22_clean.egd4 \
    --probe data/othello8_val_probe_400.bin \
    --opt mp2s \
    --epochs 2 \
    --out weights/smoke.mars
  ```
  `--extra-val2` is a diagnostic extra-validation option only (its coverage and metrics are printed during training; an explicit missing path errors); it is not used for `_best.mars` selection or the reported headline metrics. Training provenance is incomplete (see [Training](#training)); the bundled dataset is not a clean evaluation benchmark.
- **Hygiene and dataset checks:**
  ```bash
  bash tools/check_clean_release.sh                # scan all non-VCS files + data/weights SHA-256 manifests
  python3 -B tools/audit_dataset.py                # dataset schema/count/label/overlap audit; add --strict to fail on known defects
  (cd data && sha256sum -c SHA256SUMS.txt)         # Linux; use shasum -a 256 -c on macOS
  ```
  `check_clean_release.sh` scans text files and binary strings for forbidden paths/emails/IP literals/URIs and verifies SHA-256 manifests under `data/` and `weights/` (failing closed if a required manifest or listed file is missing or mismatched); it is **not** a schema, label, or overlap validator. Use [tools/audit_dataset.py](tools/audit_dataset.py) and [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md) for dataset structure/leakage/known-defect reports. `make check-clean` invokes the script through `bash`. Dataset digests are in [data/SHA256SUMS.txt](data/SHA256SUMS.txt) and the bundled checkpoint digest is in [weights/SHA256SUMS.txt](weights/SHA256SUMS.txt); no signatures or independent provenance binding are provided.

---

## Author-Reported Preliminary Match Results (Not Independent Verification)

> **Evidence limitations:** There is no match harness, opening book/list, PGN archive, raw move log, per-move clock log, opponent binary hash, or software/GPU configuration receipt in the repository. All rows below are author-reported, unverified, and not reproducible from this repository. At least 18 rows/schedules were selected/reported post hoc, with no pre-registration and no multiplicity control. Sample sizes vary from 16 to 256 games. Draws are counted as ½ for score. Elo and confidence intervals use the standard logistic Elo conversion (400 points per decade). No confidence intervals were provided by the authors for the match scores, and the one computed for the 256-game row below indicates parity is well within the interval.

### 1. NVIDIA RTX 4090 + i9-13900K rows (author-reported; one-sided time cap, not equality)

The opponent is described as 16-thread Egaroucid 7.8.2. The RTX rows used an average per-move cap of `bot_ms <= eg_ms` (ratios 0.824x–0.975x); they are **not** strict equal-clock matches and have no per-move time-compliance logs. "Scheme A" is `Ex16+WDL23`; "Scheme B" rows use the solver schedules shown. Average move times are author-reported; no raw timing data ships.

| Opponent (`t=16`) | Schedule / cap | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Egaroucid L16 | Scheme A (`Ex16+WDL23`) | 128 | `57 – 18 – 53` | 51.56% | +10.9 | 13.10 | 13.96 | 0.938x |
| **Egaroucid L20** (256-game row) | Scheme A (`Ex16+WDL23`) | **256** | **`120 – 32 – 104`** | **53.12%** | **+21.7** | **32.21** | 33.98 | 0.948x |
| Egaroucid L20 | Post-hoc tuned, Scheme B (`Ex17+WDL24`, cap 0.95x) | 128 | `60 – 17 – 51` | 53.52% | +24.5 | 28.35 | 34.39 | 0.824x |
| Egaroucid L22 | Scheme B (`Ex18+WDL25`, cap 0.85x) | 128 | `46 – 19 – 63` | 43.36% | -46.4 | 49.64 | 50.90 | 0.975x |
| Egaroucid L24 | Scheme B (`Ex19+WDL26`, cap 0.85x) | 64 | `22 – 11 – 31` | 42.97% | -49.2 | 100.77 | 108.05 | 0.933x |
| Egaroucid L25 | Scheme B (`Ex19+WDL26`, cap 0.90x) | 64 | `19 – 14 – 31` | 40.62% | -65.9 | 143.76 | 161.91 | 0.888x |
| Egaroucid L26 | Scheme B (`Ex20+WDL27`, cap 0.90x) | 64 | `25 – 8 – 31` | 45.31% | -32.7 | 155.59 | 181.06 | 0.859x |

Other author-reported RTX rows (no W–D–L or raw logs provided): Egaroucid L12 `42.58%` at `5.61 ms/mv` (`~6.0 ms`, ratio `<= 1.00x`); L4 `5.86%` at `0.15 ms`; L8 `1.56%` at `0.53 ms`; L10 `20.70%` at `1.78 ms`; L12 `42.58%` at `5.61 ms`; L14 `48.83%` at `8.92 ms`; L18 `40.23%` / `44.14%` (Scheme B). Author-reported no-solver controls (the exact solver disabled) are `42.19%` vs L18 over 64 games and `38.28%` vs L22 over 64 games; no no-solver L20 row is reported.

**Statistical assessment of the 256-game L20 row:** W–D–L `120–32–104` gives score `(120 + 16) / 256 = 53.125%`. Using `Var = (W + 0.25D)/N - p^2` and `SE = sqrt(Var/N)`: 95% score CI **[47.41%, 58.84%]**; Elo point estimate `+21.7` with 95% CI **[-18.0, +62.1]**; `z ≈ 1.07`, two-sided `p ≈ 0.28`. The result is compatible with parity at conventional significance levels and is not evidence of a statistically established win. The headline system uses the exact/WDL endgame solver as well as the network, so it is not a pure-network result.

### 2. Apple Silicon M4 Max rows (author-reported; mixed clocks, 16–32 games)

These rows use a `t=10` Egaroucid build and different solver schedules and budgets. Several ratios exceed 1.0, and one row displays `62.12 ms` vs `62.12 ms` without showing per-move logs; do **not** describe the table as equal-clock. Samples are 16 or 32 games, far too small for reliable inference.

| Opponent (`t=10`) | Build / budget | Games | W – D – L | Score | Elo vs Eg | `bot ms/mv` | `eg ms/mv` | Clock ratio |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Egaroucid L12 | Baseline (10 ms flat) | 16 | `1 – 2 – 13` | 12.50% | -338.0 | 9.46 | 8.62 | 1.098x |
| Egaroucid L16 | Baseline (20 ms flat) | 16 | `4 – 2 – 10` | 31.25% | -137.0 | 17.67 | 19.90 | 0.888x |
| Egaroucid L16 | Optimized (0.65x clock) | 16 | `3 – 3 – 10` | 28.12% | -163.0 | 16.00 | 24.47 | 0.654x |
| Egaroucid L16 | Optimized (1.19x clock, 32g) | 32 | `11 – 3 – 18` | 39.06% | -77.2 | 23.86 | 20.08 | 1.188x |
| Egaroucid L20 | Baseline (50 ms flat) | 16 | `6 – 1 – 9` | 40.62% | -65.9 | 44.83 | 62.22 | 0.721x |
| Egaroucid L20 | Optimized (0.52x clock) | 16 | `5 – 1 – 10` | 34.38% | -112.3 | 31.09 | 59.52 | 0.522x |
| Egaroucid L20 | Optimized (0.79x clock) | 16 | `7 – 1 – 8` | 46.88% | -21.7 | 49.10 | 61.80 | 0.794x |
| Egaroucid L20 | Optimized (1.00x clock) | 32 | `13 – 2 – 17` | 43.75% | -43.7 | 62.12 | 62.12 | 1.000x |
| Egaroucid L22 | Optimized (`Ex17+WDL24`, 0.98x) | 16 | `6 – 2 – 8` | 43.75% | -43.7 | 87.08 | 89.22 | 0.976x |

**Corrections to earlier narrative:** the table's highest reported M4 L20 score is **46.88%** (16 games, `0.794x` clock), not 43.75%; the `1.000x` row is 43.75% over 32 games. The L22 comparison (`43.75%`, 16 games, `t=10`, `87.08/89.22 ms`, `Ex17+WDL24`) is not like-for-like with the RTX L22 row (`43.36%`, 128 games, `t=16`, `49.64/50.90 ms`, `Ex18+WDL25`). No "matches RTX L22" conclusion is warranted, and no "peak at L20" claim is supported by these mixed rows.

### 3. Author-reported search-throughput / checkpoint comparison (confounded, not a controlled scaling law)

The rows below mix checkpoints (`H4_Synth_v85` vs the bundled `H4_MasterV4_L26` label) and batch sizes (`B=128` vs `B=256`), so they do not isolate SM count, batch size, throughput, or depth. The ratio `864/388 = 2.23x` is a throughput ratio, not a tree-depth measurement (no depth metric is reported). The split-tree single-tree comparison is unreconciled: the authors' quoted `-8.6%` matches none of the single-tree rows (score gaps vs 51.17%, 48.05%, and 44.34% are -11.33 pp, -8.21 pp, and -4.50 pp respectively; the corresponding Elo gap is on the order of 80 points). All values are author-reported with no logs or harness.

| Search configuration | Reported throughput | Topology | Checkpoint label | 256g W – D – L | Score | Elo |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: |
| `1-SM`, `B=128` | 388 K/s | 1 unified tree | `H4_Synth_v85` | `93 – 41 – 122` | 44.34% | -39.4 |
| `128-SM`, `B=128` | 602 K/s | 1 unified tree | `H4_Synth_v85` | `104 – 38 – 114` | 48.05% | -13.6 |
| `128-SM`, `B=256` | 864 K/s | 1 unified tree | `H4_Synth_v85` | `113 – 36 – 107` | 51.17% | +8.1 |
| `128-SM`, `B=256` | 872 K/s (`918 K/s` @ 200 ms warm self-play, author-reported) | 1 unified tree | `H4_MasterV4_L26` | `120 – 32 – 104` | 53.12% | +21.7 |
| Ablation: 4 split trees, `B=256` | 1,363 K/s | 4 shallow trees | `H4_Synth_v85` | `s1..s4` only | 39.84% | Comparison unreconciled (see note) |

The `H4_Synth_v85` checkpoint is not shipped; the bundled checkpoint is `L2_MarsV4_H4_Synthesis` (spec 4). Older prose used both `H4_MasterV4_L26` and `L2_MarsV4_H4_Synthesis` for the bundled model; only the latter is the source spec name.

---

## Dataset, labels, and leakage

All dataset counts, byte sizes, and leakage statistics below are measured from the shipped files; validation metrics are **author-reported** and have no reported confidence intervals.

### Files and sizes

| File | Size | Records | Notes |
| :--- | ---: | ---: | :--- |
| `data/eg_master_v4_clean_v4.egd4` | 59,893,520 B = 59.89 MB = 57.12 MiB | 680,608 | 16-byte `EGD4` header + fixed 88-byte records. Positional split gives 676,608 training rows + 4,000-row validation tail (`N_val = min(4000, max(500, N_all/20))`). The tail is used for `_best.mars` selection. |
| `data/val_l22_clean.egd4` | 88,016 B = 86 KiB | 1,000 | External validation file. Zero exact/D4 training overlap, but strong ±1-ply lineage adjacency (see below). Header version field `1`. |
| `data/val_l22_dagger_1k.egd4` | 88,016 B = 86 KiB | 1,000 | **Not held out.** 874/1,000 exact and 971/1,000 D4 overlap with training; the remaining 29/1,000 are exact duplicates of `val_l22_clean.egd4`; 8–10% label conflicts on overlapping D4 matches. EGD4 version/teacher tag `22` (vs `1` for the other EGD4 files); the loader accepts tags 1–255. |
| `data/othello8_val_probe_400.bin` | 121,616 B = 119 KiB | 400 | 16-byte header + 304-byte `Tier1Sample` records. Dense normalized policy/value diagnostic probe; `near_mask` equals moves whose integer logit gap is ≤20 in all 400 rows. No teacher/horizon/version metadata. 15/400 D4 overlap with training (at empty 51–56) and 1 overlap with the dagger file; label conflicts exist on overlaps. 57/400 (14.25%) have ≥48 empties vs 3.7% in training. |

Total dataset records across the four files: **683,008**. SHA-256 digests for these four data files are in [data/SHA256SUMS.txt](data/SHA256SUMS.txt); the bundled checkpoint digest is in [weights/SHA256SUMS.txt](weights/SHA256SUMS.txt). No signatures or independent provenance binding are provided; `check_clean_release.sh` verifies both manifests.

### Composition, duplicates, and split

- **No game-level split:** `EGD4` records contain no trajectory/game ID. The split is strictly positional (last `N_val` rows of the main file; `4,000` for 680,608 rows), with no disjointness assertion. Each epoch shuffles and drops the batch remainder (768 rows/epoch at the default batch size 1024). Passing multiple comma-separated files to `--data` concatenates them and silently changes the split.
- **Duplicate rows:** within training, 6,086 unique boards appear byte-identically **4×** (24,344 rows), with mixed `src_tag` values 0/1/2. There is no depth metadata, so the earlier "4× L26 high-depth" description is unsupported. No validation tail/clean/dagger rows are in those duplicate groups. The old composition formula ("676,608 base + 4× L26 + 4,000 tail") does not sum to 680,608 and is withdrawn: the file has 680,608 records total (676,608 train + 4,000 tail).
- **Validation lineage adjacency:** despite zero exact/D4 identity overlap, the validation sets are not independent of training trajectories:
  - **Val-4K tail:** 3,630/4,000 (90.8%) have a legal successor in training up to D4 and 3,745/4,000 (93.6%) have a legal predecessor; either-direction ±1-ply adjacency is **3,841/4,000 (96.0%)**. A random legal-playout control had 0 exact/D4/1-ply hits at empty 0–47 (0/2,868 and 0/2,812 in two runs); opening-phase collisions at empty ≥48 occur naturally. Tail successor hit rates are 51.8%–98.2% across empty buckets 0–47.
  - **`val_l22_clean.egd4`:** 887/1,000 (88.7%) successor, 913/1,000 (91.3%) predecessor, **957/1,000 (95.7%)** either-direction ±1-ply adjacency in training.
  - **`val_l22_dagger_1k.egd4`:** 874/1,000 exact and 971/1,000 D4 overlap with training; the 29 non-overlapping records are exact duplicates of `val_l22_clean`; label conflicts occur on 971 D4 matches (`best_score` differs on 26, `best_sq` on 7, `move_score` on 91). Do not use it as a held-out or independent test set.
- **No untouched test split:** the same Val-4K tail is used to select `_best.mars` via an undocumented composite score (`tp + 2*vsp - 10*dp - 3*maep`), and there is no separate final test set. Reported validation metrics are therefore internal-selection diagnostics, not unbiased generalization estimates.
- **`--extra-val2`:** diagnostic only: when provided, its label coverage and periodic/final metrics are printed during training; it does not participate in `_best.mars` selection. An explicitly passed missing path errors; the default (unset) is skipped.

### Sparse labels and sentinel semantics

- Each `DistillSampleV4` record stores `move_score[64]` as `int8_t`; source comments describe `-128` as "illegal". In practice, **2,262,500 of 6,088,662 legal square-cells (37.16%) store `-128`**, affecting **70.7% of training boards**. `-128` therefore means "illegal **or** unlabeled", not only "illegal".
- Labels are top-k/partial for positions with many moves: for positions with ≥7 legal moves, **478,611** training records store exactly 6 labeled moves and **17,579** store all legal moves. All records with ≤6 legal moves are fully labeled. The validation tail, clean, and dagger files contain **0** fully labeled records with ≥7 legal moves.
- Training sets the legality mask for every legal square but assigns target probability 0 to legal squares storing `-128`, so the KL objective pushes unlabeled legal moves toward zero. Evaluation counts choosing an unlabeled legal move as a Top-1/≤2-disc miss and may omit `ddrop` when the chosen move is unlabeled; these conventions bias validation metrics. Treat reported Top-1/≤2d/AvgDrop values accordingly.
- **Dataset provenance:** no EGD4/Tier1 writer, generator, teacher engine/version, horizon/time limit, seed, or license/attribution packet ships. Source comments call the data Egaroucid multi-move distillation data; Egaroucid is GPL-3.0 and data-rights/license compatibility is unresolved (needs counsel). See [NOTICE.md](NOTICE.md) and [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md).

---

## Validation and probe metrics (author-reported; diagnostic only)

### Metric definitions

- **Leg (%)**: argmax over the 65 outputs (64 squares + pass) selects a legal move (or pass when no move exists). 400/400 legal on Probe-400 gives a 95% upper bound on the error rate of about 0.75% (rule of three); it does not prove 100% legality.
- **Top1 (%)**: model's highest-probability legal move equals `best_sq` (or the best labeled square). Sparse EGD4 labels mean unlabeled legal moves cannot be Top1; probe Top1 uses the dense teacher policy's best move.
- **<=2d (%)**: gap between `best_score` and the chosen move's labeled score is ≤2 discs (only when the chosen square is labeled).
- **Near (%)**: probe-only; model's highest-probability legal move is in `near_mask` (equal to moves with integer logit gap ≤20 in all 400 probe rows).
- **AvgDrop / Drop (discs)**: mean positive gap `max(0, best_score - chosen_move_score)` over boards where the chosen move is labeled.
- **ValS (%)**: sign agreement on confident positions. Training/EGD4 evaluation uses `|best_score| >= 2` discs; the probe uses `|value| >= 0.15`.
- **MAE**: EGD4 validation MAE is in **discs** (`|value_margin * 64 - best_score|`); probe MAE is **normalized** (`|v - value|` on values in roughly [-1, 1]). The two are not comparable.
- **Uncertainty:** no confidence intervals are reported for any validation/probe metric; sample sizes are 4,000, 1,000, or 400. A 60.8% vs 60.9% difference on 4,000 boards is a 4-board difference and is not evidence of a meaningful improvement without an interval.

### Bundled-checkpoint validation rows (author-reported; internal/adjacent sets)

| Set | Top1 | <=2d | AvgDrop | ValS | MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Val-4K tail (last 4,000 rows; 96.0% ±1-ply adjacency to train; selection set) | 60.8% | 75.8% | 1.85d | 92.5% | 4.18d |
| ExtraVal (`val_l22_clean.egd4`; 95.7% ±1-ply adjacency to train) | 60.0% | 76.7% | 1.87d | 93.7% | not reported |

These rows are author-reported, have no logs or CIs, and are not clean generalization estimates. The `val_l22_dagger_1k` file is not a held-out validation set and has no reported results suitable for generalization claims.

### Probe-400 (CPU/Metal self-test diagnostic)

The CPU/Metal self-test path reports on `data/othello8_val_probe_400.bin` (all test paths evaluate the full probe and fail closed on a missing/malformed probe): **Leg 100.0%** (400/400; 95% upper bound on error rate ≈0.75%), **Top1 43.2%**, **Near 63.5%**, **ValS 93.9%**, **MAE 0.350** (measured on the audited snapshot). The probe is dense/normalized, phase-shifted relative to training (57/400 = 14.25% with ≥48 empties vs 3.7% in train), overlaps training in 15/400 D4 cases and the dagger file in 1/400, and has label conflicts on overlaps; it is an out-of-distribution diagnostic, not an independent benchmark. Do not compare probe MAE (normalized) to Val-4K MAE (discs). The "Q1.15" and "INT8" probe figures (MAE 0.350 and 0.349) are **FP64 CPU simulation outputs**, not quantized-engine measurements; see the next section.

---

## Quantization simulation and self-test gates

### Quantization (simulation only; no quantized runtime or artifact)

No Q1.15 or INT8 engine, kernel, or weight file ships. The CUDA and Metal loaders read FP32 checkpoints only. The checkpoint is a 130,680-byte FP32 file (16-byte header + 32,666 float32 = 127.6 KiB). The `63.80 KiB` Q1.15 and `31.90 KiB` INT8 values are **derived** sizes (2 and 1 byte per parameter) used for comparison only.

The `RunQ15ParityV4` CPU routine compares the actual FP32 AVX2 runtime (`CpuV4Model::Eval`) and an FP64-simulated FP32 reference against FP64-simulated quantized arms (`ForwardLossFp64V4`). The Q1.15 arm quantizes weights/states/features/phase; the INT8 arm uses per-span symmetric INT8 weights (dequantized to a 127-level grid, not re-rounded through Q1.15) with Q1.15 states/features; nonlinear math remains FP64. This is still a simulation, not a quantized runtime. Probe-400 values measured on the audited snapshot (author-reported; the current test also reports runtime FP32 metrics and runtime-vs-simulation deviations; re-run the self-test for current numbers):

| Arm (audited snapshot) | Leg | Top1 | Near | ValS | MAE (normalized) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 (then FP64-simulated; current test includes FP32 runtime) | 100.0% | 43.2% | 63.5% | 93.9% | 0.350 |
| Q1.15 simulation | — | — | — | — | 0.350 (max norm error ≈ 3e-5) |
| INT8 weights + Q1.15 states (simulation) | — | 42.8% | 63.0% | — | 0.349 |

These are not bit-equivalent outputs: Top1 differs by 0.4 pp (43.2% vs 42.8%) and Near differs by 0.5 pp (63.5% vs 63.0%). Statements of "virtually zero accuracy loss" are not supported beyond this probe MAE simulation, and no claim is made that a quantized engine would match FP32 runtime behavior.

### Self-tests and gates (developer self-tests, not independent verification)

- **CPU/NEON self-test suites:**
  - `./marsv4_cpu test` (5-step suite, defaults to full 400-board probe and fails closed): bitboard/Perft(1..9) + API/parse checks; 12-FLOP dyadic S^2 halving + 128-loop FP64 norm check; `LOMG` v11 header/parameter check (32,666); D4 equivariance across boards; FP64-simulated Q1.15/INT8 probe gate plus gate-threshold/NaN/Inf self-tests. `--full` is also accepted.
  - `./marsv4 test [--cpu]` (CUDA-binary 6-step suite; CPU-only with `--cpu`, GPU-vs-CPU parity added without it): Perft(1..5), 2,000-board AVX2 bitboard comparison + 96-board solver cross-check, S^2 dyadic/unitarity, checkpoint, single-board D4, and FP64-simulated probe parity. Probe parity always evaluates all probe boards and fails closed on a missing/malformed probe; `--full` is accepted but does not change the probe coverage.
  - `./mac/marsv4_metal test [--cpu] [--full]`: NEON CPU suite plus Metal-vs-CPU parity over the probe. The shipped 400-row probe is evaluated in full by default; `--full` forces all rows for a larger probe. The parity gate uses nonzero tolerances (max `|dV| <= 0.02`, mean `<= 0.01`, mean logit `<= 0.1`, max logit `<= 0.5`, max margin `<= 0.5`, Top-1 miss `<= 1%` of legal positions) and finite checks. These are self-tests with partial coverage, not proof of correctness.
- **Reported/measured values (tolerances, not exact guarantees):**
  - CPU/Metal self-test output measured on an Apple M4 Pro 24 GiB verification host with the bundled checkpoint/random weights: D4 `max|dV| = 0.00e+00`, `max|dM| = 1.79e-07`, `max|dLogit| = 2.29e-05` (one fixed board); 128-loop FP64 `||norm|-1| = 2.22e-16`; dyadic halving error `1.67e-16`. These are nonzero tolerances, not exactness; the 128-loop unitarity check runs an FP64 CPU helper, **not** the FP32 or Metal FP16 runtime.
  - Older author-reported CUDA `train --verify` examples differ (D4 `max|dV| = 2.38e-7`, `max|dM| = 1.49e-7`, `max|dPol| = 4.77e-7`; unitarity `2.43e-13`; gradcheck `3.02e-5`). They are platform/weight-specific and not reproducible from shipped logs; treat all such numbers as approximate, nonzero tolerances rather than universal bounds.
  - **Metal precision:** Metal shaders cast intermediate LLG outputs to half precision, so norms and outputs are approximate; no Metal runtime norm/error test is part of the gates. Value differences are nonzero: a local Metal `test --full` run observed mean `|dV| = 4.72e-04`, max `|dV| = 5.29e-03`, mean `|dLogit| = 3.31e-02`, max `|dLogit| = 2.64e-01`, and Top-1 `399/400` (self-test only on local Apple hardware; CUDA GPU parity was not executed there; not independent verification).
  - **GPU/CPU parity gates:** CUDA evaluates all valid probe boards and requires finite outputs, Top-1 agreement `>= 99%`, max `|dV| <= 0.02`, mean `|dV| <= 0.01`, max `|dLogit| <= 0.5`, mean `|dLogit| <= 0.1`; it does not compare margins/norms. Metal evaluates the 400-row probe in full by default with the same value/logit limits plus max margin `<= 0.5` and finite checks. Neither establishes equivalence; Metal half precision plus FP32/FP16 rounding produce nonzero differences, and Metal has no runtime norm/error test.
- **Trainer `--verify` (current source implements Gates 0–6):** Gate 0 Layer-0 GPU SWAR vs FP64; Gate 1/1b D4 and GPU-vs-CPU checks on specs 1–4; Gate 2 128-loop FP64 unitarity on tiny specs; Gate 3 FP64 central-difference gradcheck across tiny specs `0/12/13/14` **and full H4 spec 4**, using the exact training loss weights (0.10 policy / 1.5 value / 1.5 margin) plus per-sample weights, up to 4 samples per parameter span; Gate 4 Q1.15/INT8 probe parity on the validated probe (requires `>= 32` boards, fails closed on missing/malformed probes, and uses `weights/marsv4_champion.mars` or an explicit `--ckpt` when present; failures update the overall result); Gate 5/5B MP-2S/dyadic gates plus optimizer Step integration and slot coverage; Gate 6 TF32/MP/TC-vs-FP32 engine comparison on H4 with non-uniform sample weights and finite-loss/grad checks (cosine `> 0.90`, loss diff `< 0.05`). These are still small-batch/random-weight self-tests, not independent verification or a training reproduction.

---

## Architecture overview

A more detailed diagram and parameter budget are in [ARCHITECTURE.md](ARCHITECTURE.md). The design uses a native-$S^2$ spinor state and a D4-equivariant hierarchical spine. Measured D4 deviations are nonzero (not exact), and unitarity is analytic/FP64-tested rather than exact on quantized/FP16 hardware.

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
      │  • Attention: 11 analytical Green's operators (0 learned parameters)
      │               + rank-2 D4 orbit pair bias + 2-bit ray-gauge links
      │               + uniaxial+DM M_qk (7 params/head) -> S^2 Cayley-Mobius LLG step
      │  • Reaction:  Axial 144 (=2x72) -> 16 -> 48 (3x16 MMA tile, SiLU) -> 16 -> 72 -> S^2 LLG step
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
      │  • 44 D4-equivariant directed region-pair orbits (decay=true)
      ▼
  [Decoupled Thin Readouts (0% buried MLP)]
      ├── Value/Margin (val_feat = 664: mean[6x72] + std(Q_in,Q_out,E)[3x72] + ||M_raw||[16])
      │     • V_val[4x664] with 1D phase FiLM-SiLU residual -> tanh(v)
      │     • V_mar[2x664] pure-linear disc margin head     -> tanh(m)
      └── Policy (pol_hid = 16, shared low-rank basis B_pol)
            • Per-type M_raw / M_fin gates g_dual[4x16] + value-to-policy feedback (W_pmfin @ u_val)
            • Saturating pure-spinor legality branch (-alpha_leg * softplus(-z_leg)); legality is tested, not mathematically guaranteed (probe reports 400/400 legal, 95% upper bound on error rate ≈0.75%)
```

### Engine highlights (qualified)

- **PTX forward path:** 7 forward helper kernel families (Layer-0 embed, AxS0 projections, attention, axial reaction/LLG, Kadanoff V-cycle, macro PDE, readout; macro+readout are fused in one kernel). The axial reaction MLP is a four-layer projection with hidden width 48: dual-stream input `144 (= 2×72) -> 16 -> 48 -> 16 -> 72`, using inline-PTX FP16 MMA (`mma.sync.aligned.m16n8k16`) with fused PTX SiLU and $S^2$ LLG normalization. The attention kernel's Tensor-Core mode (`MARS_ATTN_TC`) is **optional and defaults to 0**; the default attention path is scalar FP16x2 PTX. The Makefile does not set `MARS_ATTN_TC`. (Older source comments mentioning width 56, 6 kernels, Eval1..Eval4, or a 72→16→56 path are stale; the compiled H4 path uses width 48 and Eval1..Eval5.)
- **GPU-MCTS (CUDA):** a single 4,194,304-node VRAM arena and a 2,097,152-entry eval cache, with CUDA Graphs capturing 8 steps per launch. Default selection uses up to 128 SMs (`--sel-sms 128`) with one warp per SM at the default `B=256`. **No zero-host-sync claim is made:** each graph launch performs a host readback/synchronization to check completion, and final stats/move extraction copies results back. The eval cache has a write-write lock; no tear-free or lock-free guarantee is claimed, and read-side safety relies on single-stream graph serialization.
- **Endgame solver (CPU):** `ExactEndgameSolver` implements an AVX2/BMI2 alpha-beta exact/WDL solver (when approximate MPC is not enabled). It uses 4-lane Kogge-Stone `LegalMovesAvx2` with hybrid scalar/AVX2 `FlipsAvx2`, unrolled 1–5-empty leaf evaluators (`Eval1..Eval5`), a 2-way **8M-entry** (4M buckets × 2; ~256 MB) seqlock transposition table, an opt-in MPC table, and OpenMP task-YBWC. Default `--solver-threads` is **16** in the CUDA binary and **10** in the Metal binary; the author-reported `522 Mnps` figure was measured on 24 threads with no published harness/repetition protocol. `--mpc-empties` defaults to 0 (off); when enabled, MPC uses heuristic bounds and is approximate. The pre-fix audit snapshot had plain TT payload fields and no deadline in the exact-solve path (an intermittent ARM64 wrong-move race was observed). The current source uses atomic TT payloads with release/acquire sequence validation on both backends. Both `SolveBestMove` and `SolveWdlBestMove` accept optional `timeout_ms`; the portable `mac/exact_solver.h` API adds a trailing `bool* out_timed_out` to both (CUDA's in-file solver exposes `bool* out_timed_out` on `SolveBestMove` and encodes timeout in its WDL result). Interactive/GTP calls on CUDA and Metal pass finite budgets, consume explicit timeout flags/status, and subtract measured solver time from the remaining MCTS budget before fallback. Deterministic self-tests and batch self-play/Gumbel exact label generation remain intentionally unbounded (no timeout). Local concurrency stress runs passed; no exhaustive race proof is claimed. Verify platform behavior before relying on timed/parallel exact solves.
- **Apple Silicon backend:** Metal (MSL 3.0 on macOS 13, MSL 3.1 on macOS 14+; macOS 13+ required) + ARM64 NEON; runtime compiles the embedded shader source; attention kernel uses 448 B threadgroup memory (`s_Sx/s_Sy/s_Sz` 384 B + `s_wg2` 64 B). The MCTS selector (`k_mcts_select_mtl`) uses 16 simdgroups (512 threads) and only enqueues cache hits into `ce_*` queues; a separate barrier-separated `k_mcts_cache_expand_mtl` dispatch mutates node payloads/backprop values, so no simdgroup mutates tree payloads another can read during select. Host issues `memoryBarrierWithScope(MTLBarrierScopeBuffers)` between prep/select/forward/expand/cache-expand dispatches; the eval cache uses lock states 0=empty/1=writing/2=published with fences. Unified memory buffers are ~3.67 GiB plus ~320 MiB when the solver is constructed. `--cpu` is honored only for `test` and `eval`. Root-snap early stopping (`--smart-time`) and best-move/PV extraction run on the CPU; no latency claim is made.

---

## Training

> **Not independently reproducible:** No training logs, seeds/config/environment receipts, dataset-to-checkpoint binding, or teacher/generator scripts are shipped. Host `std::shuffle` and RNG behavior are standard-library dependent. The checkpoint header contains only magic/spec/parameter count/K/version. The current `--verify` path includes Gate 3 on full H4 spec 4 with exact training loss weights and per-sample weights, fail-closed Gate 4 probe/checkpoint checks, Gate 5 optimizer integration, and Gate 6 TF32/MP/TC-vs-FP32 comparison; these are small/random-weight self-tests, not a training reproduction receipt or independent verification. Treat training runs as experimental and validate outputs before use.

- **Default optimizer (`--opt mp2s`):** Matched Power-$p$ Kronecker Metric-Polar (`p = 1/4`, `rms_graft`), reported by the trainer as covering 34 matrix slots (`87.5%` of parameters), plus WSD `1 - sqrt(q)` cooling and SWA tail averaging. The trainer's value matrices (`V_val`/`V_mar`, 664 columns) exceed the configured `max_precond_dim = 160`, so preconditioning is not full-rank/one-sided there.
- **Baseline optimizer (`--opt adamw`):** AdamW with cosine decay and SWA. The original AdamW run is not documented or hash-bound; do not treat it as a reproducible baseline.
- **TF32:** training enables TF32 Tensor Cores by default. `--verify` includes a small Gate 6 smoke test comparing the TF32/MP/TC engine against FP32 on H4, but large-scale training-kernel behavior is not independently validated.
- **Author-reported single-run results (no logs, no CIs):** `~9.3 s/epoch` and `~23 min` for 150 epochs on the 676,608-row file at default batch 1024 (the trainer drops the 768-row batch remainder each epoch). On Val-4K the authors report `Top1 = 60.9%`, `<=2d = 76.5%`, `Drop = 1.69d`, `MAE = 3.96d`, versus the bundled checkpoint's `60.8%`, `75.8%`, `1.85d`, `4.18d`. The Top1 difference is 4 boards/4,000 and `-0.22d` MAE is a single-run difference with no interval; both were evaluated on a tail with 96.0% ±1-ply training adjacency that is also used for selection. This does not establish that the retrained model or the bundled checkpoint is superior, and the bundled checkpoint is not an established best model.
- **Data caveats apply to training:** sparse top-k labels, duplicated rows (6,086 unique boards × 4), positional split, dropped batch remainder, and missing teacher/provenance metadata are described above and in [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md).

---

## License, provenance, and security

- **License:** [LICENSE](LICENSE) is a custom **source-available MITNC-1.0** license, not MIT and not OSI-approved. It contains an anti-Anthropic/affiliate exclusion, a broad derivative/benchmark flow-down clause, and a text/data-mining reservation (asserting a machine-readable opt-out without shipping metadata); it does not specify governing law/venue and the copyright holder is listed anonymously as "Mars v4 Authors". Enforceability is jurisdiction- and context-dependent and has not been adjudicated. This is **not legal advice**; consult qualified counsel before use, redistribution, benchmarking, derivative works, or training. See [NOTICE.md](NOTICE.md).
- **Third-party/provenance caveat:** Source comments describe the data as Egaroucid multi-move distillation data; the repository ships no teacher engine, generator, version/horizon/time-limit/seed metadata, or third-party license/attribution packet. Egaroucid is GPL-3.0 and data-rights/compatibility is unresolved (needs counsel). Platform/runtime dependencies (CUDA/cuBLAS, Homebrew `libomp`, OS frameworks) are under their own licenses. See [NOTICE.md](NOTICE.md).
- **Security:** The pre-fix audit snapshot had incomplete input/loader validation (including GTP coordinate/legality/color handling, malformed checkpoint/probe handling, and numeric argument bounds). The current source adds bounded/validated loaders for checkpoints and EGD4/Tier1 data, CLI argument validation, batch/K/tree bounds, finite-value checks, fail-closed probe handling, GTP 2 command/error handling with coordinate/legality validation, and solver deadlines/timeout flags with budget accounting. These are engineering hardening measures, not an exhaustive security audit. Treat repository files, checkpoints, probes, and GTP input as untrusted and do not run it in adversarial or multi-user environments. Vulnerability reporting and scope are in [SECURITY.md](SECURITY.md).
- **Model documentation:** Intended use, out-of-scope use, disaggregated limitations, and evaluation protocol notes are in [MODEL_CARD.md](MODEL_CARD.md); this README is not a complete datasheet/model card. Citation metadata is in [CITATION.cff](CITATION.cff).
- **CI and independent audit:** A CPU/NEON self-test CI workflow is checked in at `.github/workflows/ci.yml` (Ubuntu/macOS CPU builds and self-tests, macOS Metal syntax check, release hygiene, and dataset audit when the tool is present). It does not execute CUDA GPU kernels, matches, or throughput benchmarks, and no CI results are attached to the match/training claims. There is no third-party/independent audit; self-test pass output is local/CI self-report, not independent evidence. No signatures are provided, and no independent provenance binding exists for weights/binaries beyond the bundled SHA-256 manifests.

---

## Repository layout

```text
.
├── Makefile                      # CUDA (`make`) and pure-CPU (`make cpu`) builds, test, check-clean
├── .github/workflows/ci.yml      # CPU/NEON self-test CI (no CUDA GPU runtime or benchmark verification)
├── README.md                     # Overview, requirements, caveats, quickstart
├── ARCHITECTURE.md               # Architecture, systems, author-reported cross-platform numbers
├── MODEL_CARD.md                 # Intended use, scope, limitations, evaluation notes
├── NOTICE.md                     # Third-party notices, provenance, license notes
├── SECURITY.md                   # Security policy and reporting
├── CITATION.cff                  # Citation metadata
├── LICENSE                       # Custom source-available MITNC-1.0 (not OSI-approved; see LICENSE/NOTICE.md)
├── mars4.svg                     # Vector logo
├── src/
│   ├── othello8.h                # 64-bit SWAR Othello bitboard, D4 symmetries, ASCII/board I/O
│   ├── mp2s_optimizer.h          # MP-2S (p=1/4) Kronecker Metric-Polar optimizer + WSD + dyadic S^2
│   ├── marsv4_cpu_ref.h          # Zero-CUDA C++20 CPU reference + FP64/Q1.15/INT8 simulation oracle
│   ├── marsv4.cu                 # CUDA/PTX GPU-MCTS + CPU endgame solver + CLI router
│   ├── marsv4_train.cu           # CUDA trainer (TF32/MP-2S/WSD/AdamW)
│   └── marsv4_cpu.cpp            # Standalone pure-CPU CLI (`make cpu` -> ./marsv4_cpu)
├── mac/
│   ├── Makefile                  # Apple Silicon Metal MSL 3.0/3.1 + ARM64 NEON build (macOS 13+)
│   ├── immintrin.h               # ARM64 NEON compatibility header for src/ CPU reference
│   ├── exact_solver.h            # Portable ARM64 NEON exact/WDL endgame solver
│   ├── marsv4_metal.metal        # Metal MSL 3.0/3.1 simdgroup_matrix forward + unified-memory MCTS shaders
│   └── marsv4_metal.mm           # Objective-C++ Metal runtime, GPU-MCTS, CLI/GTP engine
├── weights/
│   ├── marsv4_champion.mars      # Bundled FP32 LOMG v11 checkpoint (32,666 params, 130,680 B)
│   └── SHA256SUMS.txt            # SHA-256 manifest for the bundled checkpoint
├── data/
│   ├── eg_master_v4_clean_v4.egd4   # 680,608 records (676,608 train + 4,000-row tail); sparse labels
│   ├── val_l22_clean.egd4           # 1,000 external-validation records (adjacent to train lines)
│   ├── val_l22_dagger_1k.egd4       # 1,000 diagnostic records (971/1,000 D4 overlap with train; not held out)
│   ├── othello8_val_probe_400.bin   # 400 dense OOD diagnostic probe records
│   ├── SPLIT_MANIFEST.md            # Split, overlap, and label-coverage documentation
│   └── SHA256SUMS.txt               # Relative-path SHA-256 manifest for the four data files
└── tools/
    ├── audit_dataset.py          # Dataset schema/count/label/overlap auditing
    └── check_clean_release.sh    # File/PII/URI/IP scan + data/weights SHA-256 manifests (not a dataset validator)
```

Build outputs (`marsv4`, `marsv4_cpu`, `mac/marsv4_metal`, `mac/marsv4_cpu`, `mac/marsv4_metal_src.inc`) are gitignored and generated from source by the Makefiles; no prebuilt binaries or generated shader includes ship in the repository. Repository scripts are executable; `mac/marsv4_metal_src.inc` is generated from `mac/marsv4_metal.metal` by `make -C mac`.
