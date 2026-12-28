# Security Policy

Mars v4 is a preliminary, source-available research preview. It is not a hardened production service, and no security audit or certification is claimed. The repository contains native C++/CUDA/Objective-C++ code, binary parsers, GPU shaders, CLI/GTP interfaces, and training scripts; treat source files, checkpoints, datasets, probes, and input streams as untrusted unless you have verified them yourself.

## Supported versions

- **Supported:** source snapshots on the `master` branch at the current commit, built from the reviewed working tree. Only the current snapshot is intended to receive fixes.
- **Not supported:** older commits, forks, downstream redistributions, prebuilt binaries or generated build outputs, and untagged or edited copies. There are no long-term-support branches, backports, or versioned release guarantees.
- When reporting an issue, identify the exact commit/source snapshot, checkpoint or data file if relevant, operating system, compiler/CUDA/Metal version, and whether the binary was built from source.

## Reporting a vulnerability

Use **GitHub private vulnerability reporting** through the repository's **Security** tab (the security advisory flow) for suspected vulnerabilities. Do not open a public issue for a sensitive report, and do not publish exploit details before coordination through the advisory.

- **No personal email:** no maintainer personal email address is published for security reports. Use the GitHub security-advisory / private vulnerability reporting interface.
- **Text-only reports:** submit a text description only; do not attach binaries, archives, large dumps, or executable payloads. Include enough detail for reproduction in prose (affected file/function, malformed input or workflow, observed result, expected result, impact, and suggested fix if known).
- **What to include:**
  1. A concise description of the issue and its security impact.
  2. The affected path, function, mode, or data format (and commit if known).
  3. Minimal reproduction steps or a minimal textual input (for example board string, GTP commands, header fields).
  4. Environment details and build flags if the issue is backend-specific.
  5. Whether the issue is already fixed, already publicly known, or has an upstream disclosure obligation.
- **Please do not include:** real secrets, personal data, third-party confidential material, or large binary artifacts in a report.

## In-scope surface

Reports are welcome for security-relevant defects in:

- **Parsers and loaders:** EGD4 dataset records, SOT8/Tier1 probe records, `LOMG` checkpoints, other binary data loaders (for example AZB self-play data), file-length/count/header validation, and allocation bounds.
- **GPU code:** CUDA/PTX kernels, device buffer bounds, CUDA Graph execution, memory lifecycle, and host/device copies (`src/marsv4.cu`, `src/marsv4_train.cu`); Metal shaders, runtime, shared/unified memory handling, and shader compilation (`mac/marsv4_metal.metal`, `mac/marsv4_metal.mm`).
- **CPU reference and search:** move generation, bitboard/index handling, exact/WDL solver concurrency and bounds (`src/othello8.h`, `src/marsv4_cpu_ref.h`, `src/marsv4_cpu.cpp`, `mac/exact_solver.h`), and optimizer checkpoint/state handling (`src/mp2s_optimizer.h`).
- **CLI and protocol input:** argument parsing, numeric clamps, board-string parsing, turn/color handling, GTP commands and malformed GTP input, file-path handling, and error paths (`src/marsv4.cu`, `src/marsv4_cpu.cpp`, `mac/marsv4_metal.mm`).
- **Training and dataset workflows:** dataset parsing, validation, split handling, checkpoint load/save, and memory-safety or denial-of-service issues reachable from untrusted data or command-line inputs.
- **Release/build scripts:** security-relevant defects in release hygiene scripts and build rules, such as failure to enforce a security check or unsafe handling of untrusted paths.

**Out of scope (unless exploitable into a security issue):**

- The already-documented data defects (sparse labels, sentinel ambiguity, duplicated rows, lineage leakage, probe overlap, and missing provenance) and the author-reported performance/strength claims. See [data/SPLIT_MANIFEST.md](data/SPLIT_MANIFEST.md) and [MODEL_CARD.md](MODEL_CARD.md).
- License terms, TDM/provenance, and third-party data-rights questions; these are not security vulnerabilities. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) and consult qualified counsel.
- Vulnerabilities in third-party dependencies, drivers, compilers, or the operating system; report those upstream to the affected vendor. Mention the dependency and version if it affects a Mars v4 code path.
- Social engineering, compromised maintainer accounts, GitHub platform issues, physical access, or attacks that require the user to run an already-compromised binary voluntarily.
- Purely theoretical issues with no realistic impact, style/performance suggestions, or feature requests without a security consequence.

## Safe-use guidance

- **Do not run untrusted inputs unsandboxed:** treat checkpoints, EGD4/SOT8/AZB files, board strings, command-line arguments, and GTP connections as untrusted. Use an unprivileged account, a sandbox or disposable VM, and resource/time limits when evaluating files from unknown parties.
- **Review large allocations:** the CUDA engine allocates large search structures upfront (audited static estimate around 3.9 GB VRAM, plus solver allocations when enabled). The Metal backend allocates its forward buffers at startup, defers the ~3.67 GiB MCTS tree/cache arena until the first Search/bench allocation, and adds ~320 MiB when the exact solver is constructed in play/GTP modes (about 3.98 GiB unified memory when arena and solver are both active; forward-only/test modes avoid the arena). Run with memory limits and avoid loading attacker-controlled data on shared or memory-constrained hosts.
- **Validate files before use:** check file sizes, headers, record counts, and available SHA-256 digests (`data/SHA256SUMS.txt` covers the four data files; `weights/SHA256SUMS.txt` covers the bundled checkpoint). Current source loaders validate headers/size/EOF/finite/K bounds, but do not assume older snapshots or untrusted files are safe. Use `python3 tools/audit_dataset.py --data-dir data --strict` for the bundled dataset bundle and inspect its exit status/findings.
- **Constrain search and solver time:** exact/WDL endgame solving can consume substantial CPU time. Current solver sources use atomic TT payload fields and per-call deadlines via `timeout_ms`; the portable `SolveBestMove` and `SolveWdlBestMove` expose a trailing optional `bool* out_timed_out` flag alongside `timeout_ms`, and Metal play/GTP use explicit flags while CUDA play/GTP paths use explicit timeout flags. Current interactive play/GTP call sites pass finite budgets to `SolveBestMove`/`SolveWdlBestMove` in CUDA and Metal, including `play --cpu` and the CUDA alpha-beta exact transition, and solver time is accounted against the move budget; no interactive/GTP exact call remains unbounded. Deterministic self-test/verify calls and batch self-play/Gumbel exact ground-truth label generation remain intentionally unbounded (the latter bounded by CLI `--exact-emp` validation), and the audited snapshot lacked internal deadlines. Deadlines are cooperative, so enforce process timeouts and CPU/GPU limits when exposing CLI/GTP modes to untrusted users.
- **Do not expose GTP on a network:** the GTP interface is intended for local tournament experimentation. Current source adds protocol coverage, input validation, color/legality checks, and fail-closed command-buffer completion checks, but the audited snapshot had gaps and no independent security audit exists; use a trusted local harness and validate moves independently.
- **Training is not hardened multi-tenant infrastructure:** treat training from untrusted datasets as code/data execution; run in a sandbox with limited privileges and verify outputs before saving or deploying checkpoints.
- **No secrets in reports or files:** do not place credentials, personal data, or confidential third-party material in bug reports, issue text, or repository files.

## Response expectations

This is a best-effort research-preview project without a support contract, security team, or bug bounty. Maintainers will use the GitHub private vulnerability reporting / security-advisory channel to acknowledge and assess reports when possible, and may ask for clarification or a minimal text-only reproducer. No guaranteed acknowledgment time, triage schedule, fix deadline, or disclosure date is promised. Please coordinate disclosure through the advisory flow and keep sensitive details private until a fix or agreed disclosure point.
