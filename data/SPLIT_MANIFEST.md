# Mars v4 Data Split Manifest

This manifest documents the shipped Mars v4 dataset and probe files, their binary layouts, the trainer's split construction, measured label/duplicate/overlap defects, and the audit procedure. It reflects measurements on the bundled artifacts as of 2026-12-27. The data are **not** a clean held-out benchmark: there is no trajectory/game ID and no untouched test split. Source comments and README/ARCH describe the data as Egaroucid-derived multi-move distillation labels and the probe as Othello8-derived, but no generator/teacher provenance or third-party permission packet ships with the repository.

## 1. Files, sizes, counts, and hashes

| File | Bytes | Records | SHA-256 (data/SHA256SUMS.txt) |
| :--- | ---: | ---: | :--- |
| `data/eg_master_v4_clean_v4.egd4` | 59,893,520 | 680,608 | `e41bf02edbfa19b63116c12ab49889ab3b57a95cc78055d47ff0229d7c5e677d` |
| `data/val_l22_clean.egd4` | 88,016 | 1,000 | `d23f2050336815482b8627a29e07ddf1377b90d7eefcc2738bb9323090e1168b` |
| `data/val_l22_dagger_1k.egd4` | 88,016 | 1,000 | `aa775004512e75f50bbf8879b0b28581d6f36a1177a690683015dbe05f18014d` |
| `data/othello8_val_probe_400.bin` | 121,616 | 400 | `e4b2e0feb1efeb08c3a12fdeca3a5b9516297781bda117fe993a06f1fd5d2e5a` |

Total EGD4 records: 682,608 across the three EGD4 files; total records across all four files: 683,008. The four data digests are verified by `data/SHA256SUMS.txt`; the bundled checkpoint is covered separately by `weights/SHA256SUMS.txt` (SHA-256 `26415a4e58cff5a48457df6a4791751936b139c0e57a49b9506a60d03132ea38` for `marsv4_champion.mars`). Neither manifest is a signature or independent provenance binding, and binaries/build outputs are not covered. All sizes are exact byte counts (59,893,520 bytes = 59.89 MB decimal = 57.12 MiB; 88,016 bytes = 88.02 KB decimal = 85.95 KiB; 121,616 bytes = 121.62 KB decimal = 118.77 KiB).

## 2. Binary layouts

### EGD4 (`eg_master_v4_clean_v4.egd4`, `val_l22_clean.egd4`, `val_l22_dagger_1k.egd4`)

- **Header:** 16 bytes = 4 little-endian `uint32` values:
  - `hdr[0]` magic `0x34444745` (`EGD4` in little-endian).
  - `hdr[1]` undocumented field/version tag: observed `1` in the main and clean files, `22` in the dagger file. The audited older loader ignored this field; current trainer validation accepts 1..255. Do not infer teacher depth/horizon from it.
  - `hdr[2]` record count.
  - `hdr[3]` record size, `88`.
- **Record:** exactly 88 bytes:
  - offset 0, `uint64` little-endian `my` (side-to-move stones).
  - offset 8, `uint64` little-endian `opp` (opponent stones).
  - offset 16, `int8 move_score[64]`; current source comments describe `-128` as "illegal or unlabeled" (the audited snapshot's comments described it only as "illegal"), and it is used for both illegal squares and unlabeled legal moves (see §4). Labeled legal values observed in `[-64, 64]`.
  - offset 80, `int8 best_score` (maximum labeled legal value).
  - offset 81, `uint8 best_sq` (square of `best_score`; no terminal records are present in these files, and current trainer record validation rejects terminal records).
  - offset 82, `uint8 empty_cnt` (64 minus occupied squares).
  - offset 83, `uint8 src_tag` (values `0`, `1`, `2` observed; semantics undocumented and unused for splitting).
  - offsets 84-87, 4 zero pad bytes.
- **No depth/horizon field** is stored in records. The earlier "4x L26 high-depth" description is unsupported; see §5.

### SOT8 probe (`othello8_val_probe_400.bin`)

- **Header:** 16 bytes = 4 little-endian `uint32` values:
  - `hdr[0]` magic `0x38544F53` (`SOT8` in little-endian).
  - `hdr[1]` version, `1` (validated by current loader).
  - `hdr[2]` record count, `400`.
  - `hdr[3]` record size, `304`.
- **Record:** 304 bytes:
  - offset 0: `uint64 my`, `uint64 opp`.
  - offset 16: `uint64 legal_mask` (matches computed legal moves on all 400 rows).
  - offset 24: `uint64 near_mask` (subset of `legal_mask`; contains `best_sq` on 400/400 rows; subset of nonzero-policy moves on 400/400 rows; audit analysis found it equals moves with integer logit gap at most 20 in all 400 rows, but the field semantics and provenance are undocumented).
  - offset 32: `float32 value` (normalized; observed range about -0.999 to +1.000; finite).
  - offset 36: `uint8 best_sq`, `uint8 empty_cnt`, `uint8 pad[2]` (zero).
  - offset 40: `float32 policy[65]` (64 square probabilities plus a pass slot at index 64; all finite, nonnegative, zero on illegal squares; sums to 1 within float tolerance, max observed deviation 7.97e-08; pass slot observed 0.0; best_sq equals argmax policy on 400/400 rows).
  - offsets 300-303: 4 zero trailing struct-padding bytes in the shipped file.
- **No teacher/version/horizon metadata** is present beyond the header fields above. The probe has 400 rows, empty-square range 2..56, and 57/400 rows (14.25%) with at least 48 empties versus 3.70% of train rows.

## 3. Split construction and positional tail caveat

- **Main file split (current trainer code):** `N_val = min(4000, max(500, N_all / 20))`. For the shipped 680,608 records this yields `N_val = 4,000`: the first **676,608** records are training data and the last **4,000** records are the internal **Val-4K** tail. The split is strictly positional in file order, with no shuffle, group key, game/trajectory ID, or disjointness assertion. Current trainer validates split bounds (`N_all >= 500`, positive train/validation counts, `N_tr >= batch_size`).
- **No trajectory/game provenance:** EGD4 records contain only board/label fields. It is therefore impossible to reconstruct trajectory- or game-disjoint splits from the shipped files. Passing multiple comma-separated files to `--data` concatenates them and silently changes the positional split.
- **Selection reuse:** the Val-4K tail is also used to select `_best.mars` with the undocumented composite score `tp + 2*vsp - 10*dp - 3*maep` (computed from Top1, ValS, AvgDrop, and MAE). It is a validation/selection split, not a test split. Current trainer saves best/final checkpoints atomically (temporary file, fsync, rename) and checks finite parameters before saving.
- **ExtraVal and dagger files:** `val_l22_clean.egd4` is loaded as an extra validation file; `val_l22_dagger_1k.egd4` has the same format but is contaminated and is not held out (see §6). `--extra-val2` is a diagnostic option in the current trainer: its label coverage and periodic/SWA metrics are printed during training, an explicitly passed missing path errors, and it is not used for checkpoint selection or the reported metrics. (The audited snapshot parsed it but did not use it.)
- **Training shuffle/batching caveat (context):** current trainer uses a portable deterministic splitmix64 Fisher-Yates shuffle seeded from the CLI seed instead of host `std::shuffle`, and still drops the batch remainder each epoch (768 rows/epoch at default batch 1024). The audited snapshot used `std::shuffle` and depended on standard-library RNG behavior; current loaders validate headers/size/EOF/finite/K bounds and training checks finite loss/gradients/parameters.

## 4. Label coverage and sparse-label sentinel

`-128` in `move_score` means either "illegal square" or "unlabeled legal square"; current source comments describe it as "illegal or unlabeled" (the audited snapshot's comments described it only as "illegal"). In train, **2,262,500 of 6,088,662 legal cells (37.16%) store `-128`**, affecting **478,611 of 676,608 boards (70.7%)**.

| Split | Records | Legal cells | Labeled legal | Unlabeled legal (`-128`) | Boards with unlabeled legal | `<=6` legal moves fully labeled | `>=7` legal moves capped at 6 labels | `>=7` legal moves fully labeled | Terminal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main train (first 676,608) | 676,608 | 6,088,662 | 3,826,162 | 2,262,500 (37.16%) | 478,611 (70.7%) | 180,418 | 478,611 | 17,579 | 0 |
| Main tail (last 4,000) | 4,000 | 35,988 | 22,171 | 13,817 (38.39%) | 2,914 (72.8%) | 1,086 | 2,914 | 0 | 0 |
| `val_l22_clean` | 1,000 | 8,994 | 5,523 | 3,471 (38.59%) | 726 (72.6%) | 274 | 726 | 0 | 0 |
| `val_l22_dagger_1k` | 1,000 | 8,957 | 5,601 | 3,356 (37.47%) | 748 (74.8%) | 252 | 748 | 0 | 0 |

Consequences and current-source mitigation: the raw data still use `-128` for unlabeled legal moves, but current source training keeps the legality BCE mask (`lmb`) at 1 for every legal move, while a separate policy mask (`pmask`) excludes unlabeled legal moves from the policy softmax partition and logits gradient (`tpi=0`); loader validation rejects terminal records and non-terminal records with no labeled legal move. Current source evaluation treats an unlabeled legal argmax as a Top-1 miss and adds a conservative worst-case drop `max(0, best_score + 64)` (not a silent zero), and prints label coverage for train/val/extra-val sets. The audited snapshot instead assigned zero target probability to legal moves storing `-128` and omitted their positive drop term, biasing historical Top1/`<=2d`/AvgDrop downward relative to the teacher; author-reported historical metrics predate or are not re-measured under the current conventions. The validation tail, clean, and dagger files have no fully labeled records with at least 7 legal moves. Do not interpret `-128` as purely an illegality marker.

## 5. Duplicate groups in training

Within the 676,608 training records:

- **6,086 unique board keys appear byte-identically 4 times each**: 6,086 groups, 24,344 rows total, 18,258 extra rows over unique boards.
- All duplicate groups have size 4; every group's four records are byte-identical (including labels and `src_tag`). Duplicate groups are computed within the training split only; the tail and clean files have zero exact train overlap, while dagger train overlap is covered in §6.
- `src_tag` is constant within each duplicate group but mixed across groups: 2,623 groups with tag `0`, 489 with tag `1`, and 2,974 with tag `2` (corresponding row counts are 4x those: 10,492 / 1,956 / 11,896).
- Unique train boards = 658,350; the tail adds 4,000 unique boards with zero exact/D4 overlap with train (main file total 662,350 unique boards).
- There is **no depth/horizon/time-limit metadata**. The composition claim "676,608 D4-diverse base + 4x L26 high-depth + 4,000 validation tail" does not sum to 680,608 and is withdrawn; the shipped file is 676,608 train rows (including 24,344 duplicate rows) + 4,000 tail rows.

## 6. Overlap and 1-ply lineage contamination

All comparisons below are against the 676,608-record training prefix. "D4" means any of the 8 board symmetries; "color+D4" also allows swapping `(my, opp)`; 1-ply lineage checks legal successor and predecessor boards (and their D4 images) against the training exact set. Empty D4/identity overlap does not make validation independent: because the data were generated from game trajectories without trajectory IDs, validation boards are often immediate neighbours of training boards.

| Validation set | Exact train overlap | D4 train overlap | Color+D4 overlap | Successor exact / D4 | Predecessor exact / D4 | Either direction exact / D4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Val-4K tail (4,000) | 0 | 0 | 0 | 3,570 / 3,630 (90.8%) | 3,593 / 3,745 (93.6%) | 3,785 / 3,841 (96.0%) |
| `val_l22_clean` (1,000) | 0 | 0 | 0 | 868 / 887 (88.7%) | 882 / 913 (91.3%) | 935 / 957 (95.7%) |
| `val_l22_dagger_1k` (1,000) | 874 | 971 | 971 | 828 / 892 (89.2%) | 819 / 929 (92.9%) | 902 / 959 (95.9%) |

**Dagger contamination detail:**

- 874/1,000 records match training exactly; 971/1,000 match training up to D4.
- The remaining 29/1,000 records are exact duplicates of `val_l22_clean.egd4` (board and full record byte-identical).
- Labels conflict on the 971 D4-matched pairs: `best_score` differs on 26, `best_sq` on 7, and `move_score` on 91; 94 rows have at least one label difference. For the 874 exact matches, `best_score` differs on 4, `best_sq` on 2, and `move_score` on 24; `move_score` is identical on 850/874 exact matches.
- Treat `val_l22_dagger_1k.egd4` as an in-sample/diagnostic file only, never as held-out validation.

**Probe contamination/OOD details:**

- 15/400 probe rows overlap training up to D4 (also 15/400 color+D4), all at empty counts 51..56; 1/400 overlaps `val_l22_dagger_1k` up to D4.
- Probe `best_sq` disagrees with D4-aligned train `best_sq` on 14/15 train-overlap rows (and 1/1 dagger-overlap row).
- 57/400 rows (14.25%) have at least 48 empties versus 3.70% of train rows (phase-shifted toward openings). Probe `MAE` is normalized, unlike EGD4 MAE in discs; do not compare them.
- Probe `near_mask` contains `best_sq` on 400/400 and is a subset of legal/nonzero-policy moves on 400/400; audit analysis found `near_mask` equals moves with integer logit gap at most 20 in all 400 rows, but the exact generator/label protocol is not shipped.

## 7. No untouched test split

There is no untouched test set in the repository:

- The Val-4K tail is both the validation metric set and the `_best.mars` selection set, and it has 96.0% ±1-ply training adjacency.
- `val_l22_clean.egd4` is 95.7% ±1-ply adjacent to training (although exact/D4 identity overlap is 0).
- `val_l22_dagger_1k.egd4` is 971/1,000 D4-overlapping with training and duplicates 29 clean rows.
- The probe is phase-shifted and has D4 overlaps with training (15/400) and dagger (1/400) plus label conflicts.
- No split file, game/trajectory IDs, or generation logs are shipped; the split is determined by row position in `eg_master_v4_clean_v4.egd4`.

## 8. Provenance gaps and licensing caveats

- No EGD4/SOT8 writer, generator, parser tool (other than this audit tool and source loaders), or teacher scripts ship in the repository.
- No teacher engine name/hash/version, search horizon/depth, time limit, seed, label-generation protocol, or environment receipt is recorded in headers, sidecars, or docs.
- `src_tag` and EGD4 `hdr[1]` semantics are undocumented; neither provides horizon/depth metadata or a split key.
- Source comments and README/ARCH describe the labels as Egaroucid multi-move distillation data ("exact Egaroucid disc diff") and the probe as Othello8-derived. No license text, attribution, permission, or data-rights analysis for Egaroucid or Othello8 is included. Egaroucid is commonly reported as GPL-3.0; compatibility/data-rights questions are unresolved and require counsel.
- No dataset-to-checkpoint binding, training logs/configs/seeds, or checkpoint provenance exists beyond the checkpoint's magic/spec/parameter-count/K/version header. `weights/SHA256SUMS.txt` binds the checkpoint bytes only. See [NOTICE.md](../NOTICE.md) and [MODEL_CARD.md](../MODEL_CARD.md).
- SHA-256 digests in the data and weights manifests prove byte integrity only, not authorship, permission, or independence.

## 9. Recommendation for regenerating clean splits

Before using Mars v4 data for any comparative or publishable evaluation:

1. Regenerate data from teacher logs with explicit **trajectory/game IDs** and per-record teacher metadata (engine/version/hash, search depth/horizon, time limit, seed, generation date, license/permission).
2. Split by **trajectory/game ID** (not row position), and purge validation/test boards whose ±1-ply (and any declared ±k-ply) neighbours appear in training. Keep separate train, validation, and untouched final test splits; do not reuse the test set for checkpoint selection.
3. Regenerate DAgger/extra-validation sets disjointly rather than reusing training trajectories or duplicating another validation file.
4. Clean up label semantics in the raw data: current source keeps the legality BCE mask over all legal moves while using a separate policy mask that excludes unlabeled legal moves from the policy softmax partition/logits gradient, rejects terminal records, and reports label coverage, but `-128` still conflates "illegal" and "unlabeled"; regenerate with explicit semantics and exhaustive labels or documented top-k masks.
5. Bind the checkpoint to a dataset digest, training config/seed, code commit, optimizer/schedule, and selection criterion in a sidecar or manifest.
6. Recompute `data/SHA256SUMS.txt`, `weights/SHA256SUMS.txt` (if the checkpoint changes), and this manifest; update `MODEL_CARD.md`/`CITATION.cff`; obtain legal review for third-party-derived data/weights before redistribution.
7. Run the audit below on every candidate bundle and resolve every `--strict` failure.

## 10. Audit command

Run the strict, standard-library audit from the repository root:

```bash
python3 tools/audit_dataset.py --data-dir data --strict
```

The audit verifies the four SHA-256 digests, exact headers/sizes/counts, EGD4/SOT8 record invariants, label coverage, duplicate groups, and exact/D4/color/1-ply overlap/lineage, and prints/warns about provenance gaps. On the shipped bundle, the **default** mode (`python3 tools/audit_dataset.py --data-dir data`) exits 0 because file/schema/record integrity passes while printing known data defects; `--strict` exits nonzero because the known contamination and sparse-label defects above are present; add `--json` for machine-readable output. A raw hash-only check remains:

```bash
(cd data && sha256sum -c SHA256SUMS.txt)
(cd weights && sha256sum -c SHA256SUMS.txt)
```
