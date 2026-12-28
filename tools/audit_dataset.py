#!/usr/bin/env python3
"""Strict, dependency-free audit of the Mars v4 data bundle.

The tool parses the EGD4 distillation records and SOT8 Tier1 probe records with
exact size and count bounds, verifies SHA-256 entries in data/SHA256SUMS.txt,
checks record invariants, and reports label coverage, duplicate groups,
exact/D4/color overlaps, 1-ply lineage adjacency, and known dataset defects.

Exit status:
  0  Integrity checks pass. Known data defects and warnings are printed but
     do not fail unless --strict is supplied.
  1  An integrity check failed (missing file, hash mismatch, malformed header,
     truncated/oversized payload, or a record invariant violation), or
     --strict was supplied and known contamination/label defects were found.

No third-party packages are required. All paths are derived from --data-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections import Counter, namedtuple

MASK64 = (1 << 64) - 1
EGD4_MAGIC = 0x34444745  # "EGD4" little-endian
EGD4_HEADER = struct.Struct("<4I")
EGD4_RECORD_SIZE = 88
EGD4_RECORD = struct.Struct("<QQ64bbBBB4s")
PROBE_MAGIC = 0x38544F53  # "SOT8" little-endian
PROBE_HEADER = struct.Struct("<4I")
PROBE_RECORD_SIZE = 304
PROBE_RECORD = struct.Struct("<4QfBB2s65f4s")

EGD4_MAIN = "eg_master_v4_clean_v4.egd4"
EGD4_CLEAN = "val_l22_clean.egd4"
EGD4_DAGGER = "val_l22_dagger_1k.egd4"
PROBE_FILE = "othello8_val_probe_400.bin"
MANIFEST_FILE = "SHA256SUMS.txt"
REQUIRED_FILES = (EGD4_MAIN, EGD4_CLEAN, EGD4_DAGGER, PROBE_FILE)

assert EGD4_RECORD.size == EGD4_RECORD_SIZE
assert PROBE_RECORD.size == PROBE_RECORD_SIZE

EgdRecord = namedtuple(
    "EgdRecord",
    "my opp move_score best_score best_sq empty_cnt src_tag legal",
)
ProbeRecord = namedtuple(
    "ProbeRecord",
    "my opp legal_mask near_mask value best_sq empty_cnt policy",
)

# Othello geometry and move generation.
DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
NEIGH = []
for _sq in range(64):
    _r, _c = divmod(_sq, 8)
    _per = []
    for _dr, _dc in DIRS:
        _rr, _cc = _r + _dr, _c + _dc
        _run = []
        while 0 <= _rr < 8 and 0 <= _cc < 8:
            _run.append(_rr * 8 + _cc)
            _rr += _dr
            _cc += _dc
        _per.append(tuple(_run))
    NEIGH.append(tuple(_per))

if hasattr(int, "bit_count"):
    def popcount(x):
        return x.bit_count()
else:  # pragma: no cover - compatibility for older Python 3
    def popcount(x):
        return bin(x).count("1")


def flips(my, opp, sq):
    """Return the bitboard of opponent stones flipped by my at sq."""
    out = 0
    for run in NEIGH[sq]:
        k = 0
        n = len(run)
        while k < n and ((opp >> run[k]) & 1):
            k += 1
        if k and k < n and ((my >> run[k]) & 1):
            for j in range(k):
                out |= 1 << run[j]
    return out


def legal_mask(my, opp):
    empty = (~(my | opp)) & MASK64
    out = 0
    while empty:
        bit = empty & -empty
        sq = bit.bit_length() - 1
        empty ^= bit
        if flips(my, opp, sq):
            out |= bit
    return out


def successor_list(my, opp, legal):
    out = []
    x = legal
    while x:
        bit = x & -x
        sq = bit.bit_length() - 1
        x ^= bit
        f = flips(my, opp, sq)
        # New state is from the next player's point of view.
        out.append((opp ^ f, my | bit | f))
    return out


def predecessor_states(my, opp):
    """Return all legal previous states (my_prev, opp_prev) reaching (my, opp)."""
    out = set()
    b = opp
    while b:
        bit = b & -b
        sq = bit.bit_length() - 1
        b ^= bit
        opts = []
        for run in NEIGH[sq]:
            runbits = 0
            segs = []
            length = 0
            for pos in run:
                if (opp >> pos) & 1:
                    length += 1
                    runbits |= 1 << pos
                    segs.append(runbits)
                else:
                    break
            if length >= 2:
                opts.append([0] + segs[: length - 1])
        if not opts:
            continue
        combos = [0]
        for choices in opts:
            nxt = []
            for base in combos:
                for ch in choices:
                    nxt.append(base | ch)
            combos = nxt
        for f in combos:
            if not f:
                continue
            b_before = opp ^ bit ^ f
            a_before = my | f
            if flips(b_before, a_before, sq) == f:
                out.add((b_before, a_before))
    return out


# D4 bitboard transforms and matching square maps.
def hflip_bits(x):
    x = ((x & 0x5555555555555555) << 1) | ((x >> 1) & 0x5555555555555555)
    x = ((x & 0x3333333333333333) << 2) | ((x >> 2) & 0x3333333333333333)
    x = ((x & 0x0F0F0F0F0F0F0F0F) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0F)
    return x & MASK64


def transpose_bits(x):
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AA
    x = x ^ t ^ (t << 7)
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCC
    x = x ^ t ^ (t << 14)
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0
    x = x ^ t ^ (t << 28)
    return x & MASK64


def _t_pair(my, opp):
    return transpose_bits(my), transpose_bits(opp)


def _h_pair(my, opp):
    return hflip_bits(my), hflip_bits(opp)


def d4_pairs(my, opp):
    """Return the 8 ordered D4 images of (my, opp)."""
    p0 = (my, opp)
    p1 = _t_pair(*p0)
    p2 = _h_pair(*p0)
    p3 = _t_pair(*p2)
    p4 = _h_pair(*p1)
    p5 = _t_pair(*p4)
    p6 = _h_pair(*p3)
    p7 = _t_pair(*p6)
    return (p0, p1, p2, p3, p4, p5, p6, p7)


_T_SQ = tuple((s % 8) * 8 + s // 8 for s in range(64))
_H_SQ = tuple((s // 8) * 8 + 7 - (s % 8) for s in range(64))
_ID_SQ = tuple(range(64))


def _compose(outer, inner):
    return tuple(outer[inner[s]] for s in range(64))


_D4_MAPS = (
    _ID_SQ,
    _T_SQ,
    _H_SQ,
    _compose(_T_SQ, _H_SQ),
    _compose(_H_SQ, _T_SQ),
    _compose(_T_SQ, _compose(_H_SQ, _T_SQ)),
    _compose(_H_SQ, _compose(_T_SQ, _H_SQ)),
    _compose(_T_SQ, _compose(_H_SQ, _compose(_T_SQ, _H_SQ))),
)
D4_SQUARE_MAPS = _D4_MAPS


def inverse_square_map(m):
    inv = [0] * 64
    for s in range(64):
        inv[m[s]] = s
    return tuple(inv)


D4_INVERSE_MAPS = tuple(inverse_square_map(m) for m in D4_SQUARE_MAPS)


def key_of(my, opp):
    return (my << 64) | opp


def d4_match_info(my, opp, keys):
    """Return (sym_index, matched_key) for the first D4 hit, or (-1, None)."""
    for idx, (m, o) in enumerate(d4_pairs(my, opp)):
        k = (m << 64) | o
        if k in keys:
            return idx, k
    return -1, None


def exact_or_d4_overlap(my, opp, keys):
    """Return (exact_hit, d4_hit, color_d4_hit) for one board."""
    k = key_of(my, opp)
    if k in keys:
        return True, True, True
    if d4_match_info(my, opp, keys)[0] >= 0:
        return False, True, True
    if key_of(opp, my) in keys:
        return False, False, True
    if d4_match_info(opp, my, keys)[0] >= 0:
        return False, False, True
    return False, False, False


class Issues:
    def __init__(self, limit=20):
        self.count = 0
        self.samples = []
        self.limit = limit

    def add(self, msg):
        self.count += 1
        if len(self.samples) < self.limit:
            self.samples.append(msg)

    def as_dict(self):
        return {
            "count": self.count,
            "samples": list(self.samples),
        }


class Stats:
    def __init__(self):
        self.records = 0
        self.legal_cells = 0
        self.labeled_cells = 0
        self.boards_with_unlabeled = 0
        self.le6_full = 0
        self.ge7_cap6 = 0
        self.ge7_full = 0
        self.ge7_other = 0
        self.terminal_records = 0
        self.empty_hist = [0] * 65
        self.tag_hist = Counter()

    def add_record(self, legal, labeled, best_sq, best, empty_cnt, tag):
        self.records += 1
        n_legal = popcount(legal)
        self.legal_cells += n_legal
        self.labeled_cells += labeled
        if labeled < n_legal:
            self.boards_with_unlabeled += 1
        if n_legal <= 6:
            if labeled == n_legal:
                self.le6_full += 1
        else:
            if labeled == 6:
                self.ge7_cap6 += 1
            elif labeled == n_legal:
                self.ge7_full += 1
            else:
                self.ge7_other += 1
        if n_legal == 0:
            self.terminal_records += 1
        if 0 <= empty_cnt <= 64:
            self.empty_hist[empty_cnt] += 1
        self.tag_hist[tag] += 1

    def merge(self, other):
        self.records += other.records
        self.legal_cells += other.legal_cells
        self.labeled_cells += other.labeled_cells
        self.boards_with_unlabeled += other.boards_with_unlabeled
        self.le6_full += other.le6_full
        self.ge7_cap6 += other.ge7_cap6
        self.ge7_full += other.ge7_full
        self.ge7_other += other.ge7_other
        self.terminal_records += other.terminal_records
        for i in range(65):
            self.empty_hist[i] += other.empty_hist[i]
        self.tag_hist.update(other.tag_hist)

    def as_dict(self):
        unlabeled = self.legal_cells - self.labeled_cells
        recs = max(1, self.records)
        legal = max(1, self.legal_cells)
        empty_ge48 = sum(self.empty_hist[48:])
        return {
            "records": self.records,
            "legal_cells": self.legal_cells,
            "labeled_legal_cells": self.labeled_cells,
            "unlabeled_legal_cells": unlabeled,
            "unlabeled_legal_pct": round(100.0 * unlabeled / legal, 2),
            "boards_with_unlabeled_legal": self.boards_with_unlabeled,
            "boards_with_unlabeled_legal_pct": round(100.0 * self.boards_with_unlabeled / recs, 1),
            "records_le6_full_labeled": self.le6_full,
            "records_ge7_cap6": self.ge7_cap6,
            "records_ge7_full_labeled": self.ge7_full,
            "records_ge7_other_partial": self.ge7_other,
            "terminal_records": self.terminal_records,
            "empty_ge48": empty_ge48,
            "empty_ge48_pct": round(100.0 * empty_ge48 / recs, 2),
            "src_tag_counts": {str(k): self.tag_hist[k] for k in sorted(self.tag_hist)},
        }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_sha256_manifest(path):
    entries = {}
    errors = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            m = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?([^\s]+)", line)
            if not m:
                errors.append(f"manifest line {lineno}: malformed entry")
                continue
            digest = m.group(1).lower()
            name = m.group(2)
            if (
                name.startswith("/")
                or name.startswith("\\")
                or "\\" in name
                or ".." in name.split("/")
                or ":" in name
            ):
                errors.append(f"manifest line {lineno}: unsafe relative path rejected")
                continue
            if name in entries:
                errors.append(f"manifest line {lineno}: duplicate entry for {name}")
                continue
            entries[name] = digest
    return entries, errors


def parse_egd4_header(data, display_name):
    if len(data) < 16:
        raise ValueError(f"{display_name}: truncated EGD4 header ({len(data)} bytes)")
    magic, field1, count, recsize = EGD4_HEADER.unpack_from(data, 0)
    if magic != EGD4_MAGIC:
        raise ValueError(f"{display_name}: bad EGD4 magic 0x{magic:08x}")
    if recsize != EGD4_RECORD_SIZE:
        raise ValueError(f"{display_name}: bad EGD4 record size {recsize}")
    if count == 0:
        raise ValueError(f"{display_name}: zero EGD4 record count")
    expected = 16 + count * EGD4_RECORD_SIZE
    if len(data) != expected:
        raise ValueError(
            f"{display_name}: size mismatch ({len(data)} bytes, expected {expected} for {count} records)"
        )
    return {
        "magic": "EGD4",
        "field_1": field1,
        "count": count,
        "record_size": recsize,
        "size_bytes": len(data),
    }


def parse_egd4(data, display_name, split_at=None, collect_records=False):
    header = parse_egd4_header(data, display_name)
    count = header["count"]
    inv = Issues()
    stats_all = Stats()
    stats_train = Stats()
    stats_tail = Stats()
    train_keys = set()
    dup_keys = set()
    tail_unique = set()
    records = []
    tail_records = []

    if split_at is None:
        stats_train = None
        stats_tail = None
    else:
        if split_at <= 0 or split_at > count:
            raise ValueError(f"{display_name}: invalid train/tail split {split_at} for {count} records")

    for i in range(count):
        off = 16 + i * EGD4_RECORD_SIZE
        rec = EGD4_RECORD.unpack_from(data, off)
        my = rec[0]
        opp = rec[1]
        ms = rec[2:66]
        best = rec[66]
        bsq = rec[67]
        emp = rec[68]
        tag = rec[69]
        pad = rec[70]

        if my & opp:
            inv.add(f"record {i}: overlapping my/opp bitboards")
        if pad != b"\x00\x00\x00\x00":
            inv.add(f"record {i}: non-zero reserved pad")
        if emp != 64 - popcount(my | opp):
            inv.add(f"record {i}: empty_cnt mismatch")

        legal = legal_mask(my, opp)
        n_legal = popcount(legal)
        labeled = 0
        max_label = -129
        for sq in range(64):
            v = ms[sq]
            if (legal >> sq) & 1:
                if v != -128:
                    labeled += 1
                    if v < -64 or v > 64:
                        inv.add(f"record {i}: labeled move_score out of range at square {sq}")
                    if v > max_label:
                        max_label = v
            elif v != -128:
                inv.add(f"record {i}: non-sentinel move_score on illegal square {sq}")

        if n_legal == 0:
            if labeled != 0:
                inv.add(f"record {i}: terminal record has labeled moves")
            if best != -128:
                inv.add(f"record {i}: terminal record best_score is not -128")
            if bsq not in (64, 255):
                inv.add(f"record {i}: terminal record invalid best_sq")
        else:
            if labeled == 0:
                inv.add(f"record {i}: no labeled legal move")
            elif best != max_label:
                inv.add(f"record {i}: best_score does not match labeled maximum")
            if bsq >= 64 or not ((legal >> bsq) & 1):
                inv.add(f"record {i}: best_sq is not a legal move")
            elif ms[bsq] != best:
                inv.add(f"record {i}: best_sq score does not match best_score")
            if best < -64 or best > 64:
                inv.add(f"record {i}: best_score out of range")

        if split_at is None:
            stats_all.add_record(legal, labeled, bsq, best, emp, tag)
            if collect_records:
                records.append(EgdRecord(my, opp, ms, best, bsq, emp, tag, legal))
        else:
            k = key_of(my, opp)
            if i < split_at:
                stats_train.add_record(legal, labeled, bsq, best, emp, tag)
                if k in train_keys:
                    dup_keys.add(k)
                else:
                    train_keys.add(k)
                if collect_records:
                    records.append(EgdRecord(my, opp, ms, best, bsq, emp, tag, legal))
            else:
                stats_tail.add_record(legal, labeled, bsq, best, emp, tag)
                tail_unique.add(k)
                tail_records.append(EgdRecord(my, opp, ms, best, bsq, emp, tag, legal))
                if collect_records:
                    records.append(EgdRecord(my, opp, ms, best, bsq, emp, tag, legal))

    if split_at is not None:
        stats_all = Stats()
        stats_all.merge(stats_train)
        stats_all.merge(stats_tail)

    duplicate_info = None
    if split_at is not None:
        dup_counts = Counter()
        dup_first = {}
        byte_identical = True
        for i in range(split_at):
            off = 16 + i * EGD4_RECORD_SIZE
            my, opp = struct.unpack_from("<QQ", data, off)
            k = (my << 64) | opp
            if k in dup_keys:
                raw = data[off:off + EGD4_RECORD_SIZE]
                dup_counts[k] += 1
                if k not in dup_first:
                    dup_first[k] = raw
                elif dup_first[k] != raw:
                    byte_identical = False
        group_hist = Counter(dup_counts.values())
        tag_groups = Counter()
        tag_rows = Counter()
        for k, raw in dup_first.items():
            tag_groups[raw[83]] += 1
            tag_rows[raw[83]] += dup_counts[k]
        duplicate_info = {
            "train_records": split_at,
            "unique_train_boards": len(train_keys),
            "duplicate_group_count": len(dup_counts),
            "rows_in_duplicate_groups": sum(dup_counts.values()),
            "extra_rows_over_unique": sum(dup_counts.values()) - len(dup_counts),
            "group_size_histogram": {str(sz): group_hist[sz] for sz in sorted(group_hist)},
            "all_duplicate_records_byte_identical": byte_identical,
            "groups_by_src_tag": {str(t): tag_groups[t] for t in sorted(tag_groups)},
            "rows_by_src_tag": {str(t): tag_rows[t] for t in sorted(tag_rows)},
            "tail_unique_boards": len(tail_unique),
        }

    return {
        "header": header,
        "stats_all": stats_all,
        "stats_train": stats_train,
        "stats_tail": stats_tail,
        "records": records,
        "tail_records": tail_records,
        "train_keys": train_keys,
        "duplicate_info": duplicate_info,
        "invariants": inv,
    }


def extract_train_records(data, train_count, wanted_keys):
    """Fetch full EGD4 records for wanted keys from the training prefix."""
    wanted = set(wanted_keys)
    out = {}
    if not wanted:
        return out
    for i in range(train_count):
        off = 16 + i * EGD4_RECORD_SIZE
        my, opp = struct.unpack_from("<QQ", data, off)
        k = (my << 64) | opp
        if k in wanted and k not in out:
            rec = EGD4_RECORD.unpack_from(data, off)
            ms = rec[2:66]
            out[k] = EgdRecord(
                rec[0], rec[1], ms, rec[66], rec[67], rec[68], rec[69],
                legal_mask(rec[0], rec[1]),
            )
    return out


def analyze_overlap_and_lineage(name, records, train_keys):
    overlap = {"records": len(records), "exact": 0, "d4": 0, "color_d4": 0}
    lineage = {
        "successor_exact": 0,
        "successor_d4": 0,
        "predecessor_exact": 0,
        "predecessor_d4": 0,
        "either_exact": 0,
        "either_d4": 0,
        "successor_exact_pct": 0.0,
        "successor_d4_pct": 0.0,
        "predecessor_exact_pct": 0.0,
        "predecessor_d4_pct": 0.0,
        "either_exact_pct": 0.0,
        "either_d4_pct": 0.0,
    }
    for rec in records:
        my, opp = rec.my, rec.opp
        ex_hit, d4_hit, c_hit = exact_or_d4_overlap(my, opp, train_keys)
        overlap["exact"] += 1 if ex_hit else 0
        overlap["d4"] += 1 if d4_hit else 0
        overlap["color_d4"] += 1 if c_hit else 0

        s_ex = False
        s_d4 = False
        for my2, opp2 in successor_list(my, opp, rec.legal):
            if key_of(my2, opp2) in train_keys:
                s_ex = True
                s_d4 = True
                break
            if not s_d4 and d4_match_info(my2, opp2, train_keys)[0] >= 0:
                s_d4 = True

        p_ex = False
        p_d4 = False
        for pm, po in predecessor_states(my, opp):
            if key_of(pm, po) in train_keys:
                p_ex = True
                p_d4 = True
                break
            if not p_d4 and d4_match_info(pm, po, train_keys)[0] >= 0:
                p_d4 = True

        lineage["successor_exact"] += 1 if s_ex else 0
        lineage["successor_d4"] += 1 if s_d4 else 0
        lineage["predecessor_exact"] += 1 if p_ex else 0
        lineage["predecessor_d4"] += 1 if p_d4 else 0
        lineage["either_exact"] += 1 if (s_ex or p_ex) else 0
        lineage["either_d4"] += 1 if (s_d4 or p_d4) else 0

    n = max(1, len(records))
    for key in (
        "successor_exact",
        "successor_d4",
        "predecessor_exact",
        "predecessor_d4",
        "either_exact",
        "either_d4",
    ):
        lineage[key + "_pct"] = round(100.0 * lineage[key] / n, 2)
    return overlap, lineage


def parse_probe(data, display_name):
    if len(data) < 16:
        raise ValueError(f"{display_name}: truncated SOT8 probe header ({len(data)} bytes)")
    magic, version, count, recsize = PROBE_HEADER.unpack_from(data, 0)
    if magic != PROBE_MAGIC:
        raise ValueError(f"{display_name}: bad SOT8 probe magic 0x{magic:08x}")
    if version != 1:
        raise ValueError(f"{display_name}: unsupported SOT8 probe version {version}")
    if recsize != PROBE_RECORD_SIZE:
        raise ValueError(f"{display_name}: bad SOT8 probe record size {recsize}")
    if count == 0:
        raise ValueError(f"{display_name}: zero SOT8 probe record count")
    expected = 16 + count * PROBE_RECORD_SIZE
    if len(data) != expected:
        raise ValueError(
            f"{display_name}: size mismatch ({len(data)} bytes, expected {expected} for {count} records)"
        )
    inv = Issues()
    warnings = []
    records = []
    empty_hist = [0] * 65
    near_empty_rows = 0
    top_matches_best = 0
    near_contains_best = 0
    near_subset_policy_ok = 0
    policy_sum_max_err = 0.0
    value_min = math.inf
    value_max = -math.inf
    pass_nonzero = 0
    tail_pad_nonzero = 0
    for i in range(count):
        off = 16 + i * PROBE_RECORD_SIZE
        rec = PROBE_RECORD.unpack_from(data, off)
        my, opp, leg, near = rec[0], rec[1], rec[2], rec[3]
        value = rec[4]
        bsq, emp = rec[5], rec[6]
        pad2 = rec[7]
        policy = rec[8:73]
        tail4 = rec[73]

        if my & opp:
            inv.add(f"record {i}: overlapping my/opp bitboards")
        if pad2 != b"\x00\x00":
            inv.add(f"record {i}: non-zero reserved pad")
        if tail4 != b"\x00\x00\x00\x00":
            tail_pad_nonzero += 1
        if emp != 64 - popcount(my | opp):
            inv.add(f"record {i}: empty_cnt mismatch")
        lm = legal_mask(my, opp)
        if leg != lm:
            inv.add(f"record {i}: legal_mask mismatch")
        if near & ~lm:
            inv.add(f"record {i}: near_mask not a subset of legal moves")
        if not math.isfinite(value):
            inv.add(f"record {i}: non-finite value")
        if value < -1.000001 or value > 1.000001:
            inv.add(f"record {i}: value out of range")
        if lm:
            if bsq >= 64 or not ((lm >> bsq) & 1):
                inv.add(f"record {i}: best_sq not legal")
        elif bsq not in (64, 255):
            inv.add(f"record {i}: invalid pass best_sq")

        psum = 0.0
        nonzero_policy_mask = 0
        legal_zero_ok = True
        for sq in range(64):
            p = policy[sq]
            if not math.isfinite(p):
                inv.add(f"record {i}: non-finite policy at square {sq}")
            elif p < -1e-6:
                inv.add(f"record {i}: negative policy at square {sq}")
            elif p > 0.0:
                nonzero_policy_mask |= 1 << sq
                if not ((lm >> sq) & 1):
                    legal_zero_ok = False
            psum += p
        if not legal_zero_ok:
            inv.add(f"record {i}: non-zero policy on illegal square")
        ppass = policy[64]
        if not math.isfinite(ppass):
            inv.add(f"record {i}: non-finite pass policy")
        elif ppass > 0.0:
            pass_nonzero += 1
        psum += ppass
        policy_sum_max_err = max(policy_sum_max_err, abs(psum - 1.0))
        if abs(psum - 1.0) > 1e-4:
            inv.add(f"record {i}: policy sum off unit by {abs(psum - 1.0):.3g}")
        if not near:
            near_empty_rows += 1
        if near & ~nonzero_policy_mask:
            inv.add(f"record {i}: near_mask has zero-policy moves")
        else:
            near_subset_policy_ok += 1
        if bsq < 64 and ((near >> bsq) & 1):
            near_contains_best += 1
        pol_argmax = max(range(64), key=lambda s: policy[s])
        if pol_argmax == bsq:
            top_matches_best += 1
        if 0 <= emp <= 64:
            empty_hist[emp] += 1
        value_min = min(value_min, value)
        value_max = max(value_max, value)
        records.append(ProbeRecord(my, opp, leg, near, value, bsq, emp, policy))

    if tail_pad_nonzero:
        warnings.append(f"{display_name}: {tail_pad_nonzero} records have non-zero trailing struct padding")
    if top_matches_best != count:
        warnings.append(f"{display_name}: best_sq equals policy argmax on {top_matches_best}/{count} records")
    if near_contains_best != count:
        warnings.append(f"{display_name}: near_mask contains best_sq on {near_contains_best}/{count} records")
    if pass_nonzero:
        warnings.append(f"{display_name}: pass policy nonzero on {pass_nonzero}/{count} records")

    return {
        "header": {
            "magic": "SOT8",
            "version": version,
            "count": count,
            "record_size": recsize,
            "size_bytes": len(data),
        },
        "records": records,
        "invariants": inv,
        "warnings": warnings,
        "empty_hist": empty_hist,
        "empty_ge48": sum(empty_hist[48:]),
        "empty_min": min(i for i, v in enumerate(empty_hist) if v) if count else None,
        "empty_max": max(i for i, v in enumerate(empty_hist) if v) if count else None,
        "near_empty_rows": near_empty_rows,
        "top_matches_best": top_matches_best,
        "near_contains_best": near_contains_best,
        "near_subset_policy_ok": near_subset_policy_ok,
        "policy_sum_max_err": policy_sum_max_err,
        "value_min": value_min,
        "value_max": value_max,
        "pass_nonzero": pass_nonzero,
    }


def format_pct(num, den):
    if not den:
        return "0.0%"
    return f"{100.0 * num / den:.1f}%"


def render_human(result):
    lines = []
    lines.append("Mars v4 dataset audit")
    lines.append(f"Data directory: {result['data_dir']}")
    lines.append("")
    lines.append("SHA-256 manifest:")
    man = result["sha256_manifest"]
    lines.append(
        f"  {man['path']}: ok={man['ok']} entries={man['entry_count']} problems={len(man['problems'])}"
    )
    for p in man["problems"]:
        lines.append(f"    [ERROR] {p}")
    for name in REQUIRED_FILES:
        fi = result["files"].get(name)
        if fi is None:
            continue
        state = "OK" if fi["sha256_ok"] else "MISMATCH"
        inv = fi["invariants"]
        lines.append(
            f"  {fi['path']}: {fi['size_bytes']} bytes | {fi['format']} | "
            f"records={fi['header']['count']} | sha256={state} | "
            f"invariants={'OK' if inv['count'] == 0 else 'FAIL(' + str(inv['count']) + ')'}"
        )
        hdr = fi["header"]
        extra = (
            f"field_1={hdr['field_1']}"
            if "field_1" in hdr
            else f"version={hdr.get('version')}"
        )
        lines.append(
            f"    header: magic={hdr['magic']} {extra} "
            f"count={hdr['count']} record_size={hdr['record_size']}"
        )
        for s in inv["samples"]:
            lines.append(f"    [ERROR] {s}")

    lines.append("")
    lines.append("Label coverage:")
    for key, label in (
        ("train", "main train (first 676,608)"),
        ("tail", "main tail (last 4,000)"),
        ("clean", "val_l22_clean"),
        ("dagger", "val_l22_dagger_1k"),
    ):
        st = result["label_coverage"].get(key)
        if not st:
            continue
        lines.append(
            f"  {label}: records={st['records']} legal_cells={st['legal_cells']} "
            f"labeled={st['labeled_legal_cells']} unlabeled={st['unlabeled_legal_cells']} "
            f"({st['unlabeled_legal_pct']:.2f}%) boards_with_unlabeled="
            f"{st['boards_with_unlabeled_legal']} ({st['boards_with_unlabeled_legal_pct']:.1f}%) "
            f"ge7_cap6={st['records_ge7_cap6']} ge7_full={st['records_ge7_full_labeled']}"
        )

    dup = result.get("duplicates")
    if dup:
        lines.append("")
        lines.append("Duplicate groups in main train:")
        lines.append(
            f"  groups={dup['duplicate_group_count']} rows={dup['rows_in_duplicate_groups']} "
            f"extra_rows={dup['extra_rows_over_unique']} "
            f"sizes={dup['group_size_histogram']} "
            f"byte_identical={dup['all_duplicate_records_byte_identical']} "
            f"groups_by_src_tag={dup['groups_by_src_tag']}"
        )

    lines.append("")
    lines.append("Overlap and 1-ply lineage:")
    ov = result.get("overlap", {})
    ln = result.get("lineage", {})
    for key in ("tail", "clean", "dagger"):
        if key not in ov:
            continue
        o = ov[key]
        lin = ln[key]
        lines.append(
            f"  {key} vs main-train: exact={o['exact']} d4={o['d4']} color_d4={o['color_d4']} "
            f"of {o['records']}"
        )
        lines.append(
            f"    1-ply: successor exact={lin['successor_exact']} d4={lin['successor_d4']} "
            f"({lin['successor_d4_pct']:.1f}%); predecessor exact={lin['predecessor_exact']} "
            f"d4={lin['predecessor_d4']} ({lin['predecessor_d4_pct']:.1f}%); "
            f"either exact={lin['either_exact']} d4={lin['either_d4']} ({lin['either_d4_pct']:.1f}%)"
        )

    extra = result.get("extra_overlaps", {})
    if "dagger_clean_exact_board_duplicates" in extra:
        lines.append(
            f"  val_l22_dagger_1k vs val_l22_clean: exact_board_duplicates="
            f"{extra['dagger_clean_exact_board_duplicates']} "
            f"byte_identical={extra.get('dagger_clean_byte_identical', 0)} "
            f"of {extra.get('dagger_records', 0)}"
        )
    if "dagger_train_label_conflicts" in extra:
        c = extra["dagger_train_label_conflicts"]
        lines.append(
            f"  dagger D4 matches={c['d4_matches']} (exact={c['exact_matches']}): "
            f"best_score_diff={c['best_score_diff']} best_sq_diff={c['best_sq_diff']} "
            f"move_score_diff={c['move_score_diff']} rows_any_conflict={c['rows_any_conflict']} "
            f"(exact move_score identical {c['exact_move_score_same']}/{c['exact_matches']})"
        )

    pr = result.get("probe")
    if pr:
        lines.append("")
        lines.append("Probe:")
        lines.append(
            f"  records={pr['records']} empty>=48={pr['empty_ge48']} "
            f"({pr['empty_ge48_pct']:.2f}%) empty_range={pr['empty_min']}..{pr['empty_max']} "
            f"d4_train={pr['d4_train_overlap']} color_d4_train={pr['color_d4_train_overlap']} "
            f"d4_dagger={pr['d4_dagger_overlap']} train_empty_range_on_overlap="
            f"{pr['train_overlap_empty_min']}..{pr['train_overlap_empty_max']}"
        )
        lines.append(
            f"  policy_sum_max_err={pr['policy_sum_max_err']:.3g} "
            f"near_subset_policy_ok={pr['near_subset_policy']} "
            f"best_sq_policy_argmax={pr['top_matches_best']}/{pr['records']} "
            f"train_best_sq_conflicts={pr['train_best_sq_conflicts']}/{pr['d4_train_overlap']} "
            f"dagger_best_sq_conflicts={pr['dagger_best_sq_conflicts']}/{pr['d4_dagger_overlap']}"
        )

    lines.append("")
    if result["known_defects"]:
        lines.append(f"Known data defects ({len(result['known_defects'])}) [strict failures]:")
        for d in result["known_defects"]:
            lines.append(f"  - {d['id']}: {d['detail']}")
    else:
        lines.append("Known data defects: none")
    if result["warnings"]:
        lines.append(f"Warnings ({len(result['warnings'])}):")
        for w in result["warnings"]:
            lines.append(f"  - {w}")
    else:
        lines.append("Warnings: none")
    if result["integrity_errors"]:
        lines.append(f"Integrity errors ({len(result['integrity_errors'])}):")
        for e in result["integrity_errors"]:
            lines.append(f"  - {e}")
        lines.append("Result: FAIL (integrity errors)")
    elif result["strict"] and result["known_defects"]:
        lines.append("Result: STRICT FAIL (known contamination/label defects)")
    elif result["known_defects"]:
        lines.append("Result: PASS WITH WARNINGS (integrity valid; use --strict to fail on known defects)")
    else:
        lines.append("Result: PASS")
    return "\n".join(lines)


def run_audit(data_dir, strict):
    errors = []
    warnings = []
    known_defects = []

    def add_error(msg):
        errors.append(msg)

    def add_warning(msg):
        warnings.append(msg)

    def add_defect(did, detail):
        known_defects.append({"id": did, "detail": detail})

    manifest_path = os.path.join(data_dir, MANIFEST_FILE)
    manifest_entries = {}
    manifest_problems = []
    manifest_ok = False
    if not os.path.isdir(data_dir):
        add_error(f"data directory not found: {data_dir}")
    else:
        try:
            manifest_entries, mprobs = load_sha256_manifest(manifest_path)
            manifest_problems.extend(mprobs)
            for p in mprobs:
                add_error(p)
            manifest_ok = True
        except OSError as exc:
            add_error(f"cannot read SHA-256 manifest: {exc}")

    file_bytes = {}
    file_info = {}
    for name in REQUIRED_FILES:
        path = os.path.join(data_dir, name)
        rel = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            add_error(f"missing required data file: {rel}")
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            digest = sha256_file(path)
        except OSError as exc:
            add_error(f"cannot read {rel}: {exc}")
            continue
        file_bytes[name] = data
        mdigest = manifest_entries.get(name)
        sha_ok = mdigest is not None and mdigest == digest
        if mdigest is None:
            add_error(f"SHA-256 manifest has no entry for {name}")
        elif not sha_ok:
            add_error(f"SHA-256 mismatch for {name}: expected {mdigest}, got {digest}")
        file_info[name] = {
            "path": rel,
            "format": "SOT8" if name == PROBE_FILE else "EGD4",
            "size_bytes": len(data),
            "sha256": digest,
            "manifest_sha256": mdigest,
            "sha256_ok": sha_ok,
            "header": {},
            "invariants": {"count": 0, "samples": []},
        }

    # Verify any additional manifest entries beyond the required four.
    for name, expected in manifest_entries.items():
        if name in REQUIRED_FILES:
            continue
        p = os.path.join(data_dir, name)
        if not os.path.isfile(p):
            manifest_problems.append(f"manifest entry missing on disk: {name}")
            add_error(f"manifest entry missing on disk: {name}")
            continue
        try:
            actual = sha256_file(p)
        except OSError as exc:
            manifest_problems.append(f"cannot hash manifest entry {name}: {exc}")
            add_error(f"cannot hash manifest entry {name}: {exc}")
            continue
        if actual != expected:
            manifest_problems.append(f"SHA-256 mismatch for manifest entry {name}")
            add_error(f"SHA-256 mismatch for manifest entry {name}")

    manifest_ok = manifest_ok and not manifest_problems

    result = {
        "tool": "tools/audit_dataset.py",
        "data_dir": data_dir,
        "strict": bool(strict),
        "sha256_manifest": {
            "path": manifest_path,
            "ok": manifest_ok,
            "entry_count": len(manifest_entries),
            "problems": manifest_problems,
        },
        "files": file_info,
        "label_coverage": {},
        "duplicates": None,
        "overlap": {},
        "lineage": {},
        "extra_overlaps": {},
        "probe": None,
        "known_defects": known_defects,
        "warnings": warnings,
        "integrity_errors": errors,
        "status": "ok",
    }

    main_data = file_bytes.get(EGD4_MAIN)
    clean_data = file_bytes.get(EGD4_CLEAN)
    dagger_data = file_bytes.get(EGD4_DAGGER)
    probe_data = file_bytes.get(PROBE_FILE)
    train_keys = set()
    tail_records = []
    split_at = 0
    main_ok = False

    if main_data is not None:
        try:
            if len(main_data) < 16:
                raise ValueError("truncated EGD4 header")
            count = EGD4_HEADER.unpack_from(main_data, 0)[2]
            n_val = min(count, min(4000, max(500, count // 20)))
            split_at = count - n_val
            if split_at <= 0 or split_at > count:
                raise ValueError(f"invalid positional split for {count} records")
            parsed = parse_egd4(
                main_data, EGD4_MAIN, split_at=split_at, collect_records=False,
            )
            train_keys = parsed["train_keys"]
            tail_records = parsed["tail_records"]
            file_info[EGD4_MAIN]["header"] = parsed["header"]
            file_info[EGD4_MAIN]["invariants"] = parsed["invariants"].as_dict()
            if parsed["invariants"].count:
                add_error(f"{EGD4_MAIN}: {parsed['invariants'].count} record invariant violation(s)")
                for s in parsed["invariants"].samples:
                    add_error(f"{EGD4_MAIN}: {s}")
            result["label_coverage"]["train"] = parsed["stats_train"].as_dict()
            result["label_coverage"]["tail"] = parsed["stats_tail"].as_dict()
            result["duplicates"] = parsed["duplicate_info"]
            result["overlap"]["tail"] = {}
            result["lineage"]["tail"] = {}
        except ValueError as exc:
            add_error(f"{EGD4_MAIN}: {exc}")
            train_keys = set()
            tail_records = []
            main_ok = False
        else:
            main_ok = True

    clean_records = []
    if clean_data is not None:
        try:
            parsed = parse_egd4(clean_data, EGD4_CLEAN, collect_records=True)
            clean_records = parsed["records"]
            file_info[EGD4_CLEAN]["header"] = parsed["header"]
            file_info[EGD4_CLEAN]["invariants"] = parsed["invariants"].as_dict()
            if parsed["invariants"].count:
                add_error(f"{EGD4_CLEAN}: {parsed['invariants'].count} record invariant violation(s)")
                for s in parsed["invariants"].samples:
                    add_error(f"{EGD4_CLEAN}: {s}")
            result["label_coverage"]["clean"] = parsed["stats_all"].as_dict()
        except ValueError as exc:
            add_error(f"{EGD4_CLEAN}: {exc}")

    dagger_records = []
    dagger_keys = set()
    if dagger_data is not None:
        try:
            parsed = parse_egd4(dagger_data, EGD4_DAGGER, collect_records=True)
            dagger_records = parsed["records"]
            dagger_keys = set(key_of(r.my, r.opp) for r in dagger_records)
            file_info[EGD4_DAGGER]["header"] = parsed["header"]
            file_info[EGD4_DAGGER]["invariants"] = parsed["invariants"].as_dict()
            if parsed["invariants"].count:
                add_error(f"{EGD4_DAGGER}: {parsed['invariants'].count} record invariant violation(s)")
                for s in parsed["invariants"].samples:
                    add_error(f"{EGD4_DAGGER}: {s}")
            result["label_coverage"]["dagger"] = parsed["stats_all"].as_dict()
        except ValueError as exc:
            add_error(f"{EGD4_DAGGER}: {exc}")

    probe_parsed = None
    if probe_data is not None:
        try:
            probe_parsed = parse_probe(probe_data, PROBE_FILE)
            file_info[PROBE_FILE]["header"] = probe_parsed["header"]
            file_info[PROBE_FILE]["invariants"] = probe_parsed["invariants"].as_dict()
            if probe_parsed["invariants"].count:
                add_error(f"{PROBE_FILE}: {probe_parsed['invariants'].count} record invariant violation(s)")
                for s in probe_parsed["invariants"].samples:
                    add_error(f"{PROBE_FILE}: {s}")
            for w in probe_parsed["warnings"]:
                add_warning(w)
        except ValueError as exc:
            add_error(f"{PROBE_FILE}: {exc}")
            probe_parsed = None

    # Overlap and lineage against the main training prefix.
    if main_ok and train_keys:
        if tail_records:
            ov, ln = analyze_overlap_and_lineage("tail", tail_records, train_keys)
            result["overlap"]["tail"] = ov
            result["lineage"]["tail"] = ln
        if clean_records:
            ov, ln = analyze_overlap_and_lineage("clean", clean_records, train_keys)
            result["overlap"]["clean"] = ov
            result["lineage"]["clean"] = ln
        if dagger_records:
            ov, ln = analyze_overlap_and_lineage("dagger", dagger_records, train_keys)
            result["overlap"]["dagger"] = ov
            result["lineage"]["dagger"] = ln

    result["extra_overlaps"]["dagger_records"] = len(dagger_records)
    # Dagger vs clean duplicates and dagger vs train label conflicts.
    train_lookup = {}
    if main_ok and main_data is not None:
        # Collect matched train keys from dagger and probe first.
        wanted_train_keys = set()
        dagger_match_info = {}
        if dagger_records and train_keys:
            for idx, rec in enumerate(dagger_records):
                sym_idx, tkey = d4_match_info(rec.my, rec.opp, train_keys)
                dagger_match_info[idx] = (sym_idx, tkey)
                if sym_idx >= 0:
                    wanted_train_keys.add(tkey)
        probe_match_info = {}
        probe_color_d4_train = 0
        probe_d4_dagger = 0
        probe_dagger_match_info = {}
        if probe_parsed is not None:
            for idx, rec in enumerate(probe_parsed["records"]):
                sym_idx, tkey = d4_match_info(rec.my, rec.opp, train_keys)
                probe_match_info[idx] = (sym_idx, tkey)
                if sym_idx >= 0:
                    wanted_train_keys.add(tkey)
                if sym_idx >= 0 or d4_match_info(rec.opp, rec.my, train_keys)[0] >= 0:
                    probe_color_d4_train += 1
                if dagger_keys:
                    dsym, dkey = d4_match_info(rec.my, rec.opp, dagger_keys)
                    probe_dagger_match_info[idx] = (dsym, dkey)
                    if dsym >= 0:
                        probe_d4_dagger += 1
        if wanted_train_keys:
            train_lookup = extract_train_records(main_data, split_at, wanted_train_keys)

        # Dagger vs train conflicts.
        if dagger_records and train_keys:
            exact_matches = 0
            exact_bsq_diff = 0
            exact_best_diff = 0
            exact_ms_same = 0
            exact_ms_diff = 0
            d4_matches = 0
            bs_diff = 0
            bsq_diff = 0
            ms_diff = 0
            ms_same = 0
            any_conflict = 0
            for idx, rec in enumerate(dagger_records):
                exact_key = key_of(rec.my, rec.opp)
                exact_hit = exact_key in train_keys
                sym_idx, tkey = dagger_match_info.get(idx, (-1, None))
                if exact_hit:
                    exact_matches += 1
                    trec = train_lookup.get(exact_key)
                    if trec is not None:
                        if trec.best_score != rec.best_score:
                            exact_best_diff += 1
                        if trec.best_sq != rec.best_sq:
                            exact_bsq_diff += 1
                        if trec.move_score == rec.move_score:
                            exact_ms_same += 1
                        else:
                            exact_ms_diff += 1
                if sym_idx >= 0:
                    d4_matches += 1
                    trec = train_lookup.get(tkey)
                    if trec is not None:
                        sym = D4_SQUARE_MAPS[sym_idx]
                        inv = D4_INVERSE_MAPS[sym_idx]
                        bconf = trec.best_score != rec.best_score
                        qconf = trec.best_sq != sym[rec.best_sq]
                        mconf = any(
                            trec.move_score[s] != rec.move_score[inv[s]] for s in range(64)
                        )
                        if bconf:
                            bs_diff += 1
                        if qconf:
                            bsq_diff += 1
                        if mconf:
                            ms_diff += 1
                        else:
                            ms_same += 1
                        if bconf or qconf or mconf:
                            any_conflict += 1
            result["extra_overlaps"]["dagger_train_label_conflicts"] = {
                "exact_matches": exact_matches,
                "exact_best_score_diff": exact_best_diff,
                "exact_best_sq_diff": exact_bsq_diff,
                "exact_move_score_same": exact_ms_same,
                "exact_move_score_diff": exact_ms_diff,
                "d4_matches": d4_matches,
                "best_score_diff": bs_diff,
                "best_sq_diff": bsq_diff,
                "move_score_diff": ms_diff,
                "move_score_same": ms_same,
                "rows_any_conflict": any_conflict,
            }

        # Dagger vs clean exact board duplicates.
        if dagger_records and clean_records:
            clean_by_key = {key_of(r.my, r.opp): r for r in clean_records}
            exact_board_dups = 0
            byte_identical = 0
            for rec in dagger_records:
                c = clean_by_key.get(key_of(rec.my, rec.opp))
                if c is not None:
                    exact_board_dups += 1
                    if (
                        c.my == rec.my
                        and c.opp == rec.opp
                        and c.move_score == rec.move_score
                        and c.best_score == rec.best_score
                        and c.best_sq == rec.best_sq
                        and c.empty_cnt == rec.empty_cnt
                        and c.src_tag == rec.src_tag
                    ):
                        byte_identical += 1
            result["extra_overlaps"]["dagger_clean_exact_board_duplicates"] = exact_board_dups
            result["extra_overlaps"]["dagger_clean_byte_identical"] = byte_identical

        # Probe overlap summary and label conflicts.
        if probe_parsed is not None:
            pre = probe_parsed["records"]
            d4_train = sum(1 for v in probe_match_info.values() if v[0] >= 0)
            overlap_empties = [pre[i].empty_cnt for i, v in probe_match_info.items() if v[0] >= 0]
            train_best_conflicts = 0
            for idx, (sym_idx, tkey) in probe_match_info.items():
                if sym_idx >= 0:
                    trec = train_lookup.get(tkey)
                    if trec is not None:
                        sym = D4_SQUARE_MAPS[sym_idx]
                        if trec.best_sq != sym[pre[idx].best_sq]:
                            train_best_conflicts += 1
            dagger_best_conflicts = 0
            for idx, (sym_idx, dkey) in probe_dagger_match_info.items():
                if sym_idx >= 0:
                    # find dagger record for dkey
                    drec = None
                    for r in dagger_records:
                        if key_of(r.my, r.opp) == dkey:
                            drec = r
                            break
                    if drec is not None:
                        sym = D4_SQUARE_MAPS[sym_idx]
                        if drec.best_sq != sym[pre[idx].best_sq]:
                            dagger_best_conflicts += 1
            n_probe = len(pre)
            result["probe"] = {
                "records": n_probe,
                "empty_ge48": probe_parsed["empty_ge48"],
                "empty_ge48_pct": round(100.0 * probe_parsed["empty_ge48"] / max(1, n_probe), 2),
                "empty_min": probe_parsed["empty_min"],
                "empty_max": probe_parsed["empty_max"],
                "d4_train_overlap": d4_train,
                "color_d4_train_overlap": probe_color_d4_train,
                "d4_dagger_overlap": probe_d4_dagger,
                "color_d4_dagger_overlap": sum(
                    1
                    for idx, rec in enumerate(pre)
                    if probe_dagger_match_info.get(idx, (-1, None))[0] >= 0
                    or d4_match_info(rec.opp, rec.my, dagger_keys)[0] >= 0
                ) if dagger_keys else 0,
                "train_overlap_empty_min": min(overlap_empties) if overlap_empties else None,
                "train_overlap_empty_max": max(overlap_empties) if overlap_empties else None,
                "train_best_sq_conflicts": train_best_conflicts,
                "dagger_best_sq_conflicts": dagger_best_conflicts,
                "policy_sum_max_err": probe_parsed["policy_sum_max_err"],
                "near_subset_policy": probe_parsed["near_subset_policy_ok"],
                "top_matches_best": probe_parsed["top_matches_best"],
                "near_contains_best": probe_parsed["near_contains_best"],
                "near_empty_rows": probe_parsed["near_empty_rows"],
                "value_min": probe_parsed["value_min"],
                "value_max": probe_parsed["value_max"],
            }
            # Phase comparison against training empty>=48 rate.
            train_st = result["label_coverage"].get("train")
            if train_st:
                result["probe"]["train_empty_ge48_pct"] = train_st["empty_ge48_pct"]
                if (
                    train_st["empty_ge48_pct"] > 0
                    and result["probe"]["empty_ge48_pct"] > 2.0 * train_st["empty_ge48_pct"]
                ):
                    add_warning(
                        "probe is phase-shifted toward openings: empty>=48 on "
                        f"{result['probe']['empty_ge48_pct']:.2f}% of probe rows vs "
                        f"{train_st['empty_ge48_pct']:.2f}% of train rows"
                    )

    # Known defects (strict failures).
    lc = result["label_coverage"]
    if lc:
        unlabeled_total = sum(
            lc[k]["unlabeled_legal_cells"] for k in ("train", "tail", "clean", "dagger") if k in lc
        )
        if unlabeled_total:
            tr = lc.get("train", {})
            add_defect(
                "sparse_labels",
                "legal cells with -128 sentinel: "
                f"train {tr.get('unlabeled_legal_cells', 0)}/{tr.get('legal_cells', 0)} "
                f"({tr.get('unlabeled_legal_pct', 0.0):.2f}%) across "
                f"{tr.get('boards_with_unlabeled_legal', 0)}/{tr.get('records', 0)} train boards; "
                "source documents -128 as illegal but also uses it for unlabeled legal moves",
            )
    if result["duplicates"] and result["duplicates"]["duplicate_group_count"]:
        d = result["duplicates"]
        add_defect(
            "duplicate_training_rows",
            f"{d['duplicate_group_count']} duplicate board groups "
            f"({d['rows_in_duplicate_groups']} rows; sizes {d['group_size_histogram']}) "
            "in the training split; no depth/horizon metadata distinguishes them",
        )
    for key, label in (("tail", "main validation tail"), ("clean", "val_l22_clean")):
        ov = result["overlap"].get(key)
        ln = result["lineage"].get(key)
        if ov and (ov["exact"] or ov["d4"] or ov["color_d4"]):
            add_defect(
                f"{key}_train_identity_overlap",
                f"{label} has exact={ov['exact']} d4={ov['d4']} color_d4={ov['color_d4']} "
                "overlaps with training prefix",
            )
        if ln and (ln["either_d4"] or ln["either_exact"]):
            add_defect(
                f"{key}_lineage_adjacency",
                f"{label} has 1-ply lineage adjacency to training prefix: "
                f"successor exact={ln['successor_exact']} d4={ln['successor_d4']} "
                f"({ln['successor_d4_pct']:.1f}%), predecessor exact={ln['predecessor_exact']} "
                f"d4={ln['predecessor_d4']} ({ln['predecessor_d4_pct']:.1f}%), "
                f"either d4={ln['either_d4']} ({ln['either_d4_pct']:.1f}%)",
            )
    dov = result["overlap"].get("dagger")
    if dov and (dov["exact"] or dov["d4"] or dov["color_d4"]):
        add_defect(
            "dagger_train_overlap",
            f"val_l22_dagger_1k overlaps training prefix: exact={dov['exact']} "
            f"d4={dov['d4']} color_d4={dov['color_d4']} of {dov['records']}",
        )
    ext = result["extra_overlaps"]
    if ext.get("dagger_clean_exact_board_duplicates"):
        add_defect(
            "dagger_clean_duplicates",
            f"val_l22_dagger_1k has {ext['dagger_clean_exact_board_duplicates']} exact board "
            f"duplicates in val_l22_clean ({ext.get('dagger_clean_byte_identical', 0)} byte-identical)",
        )
    dc = ext.get("dagger_train_label_conflicts")
    if dc and (dc["best_score_diff"] or dc["best_sq_diff"] or dc["move_score_diff"]):
        add_defect(
            "dagger_label_conflicts",
            "labels disagree on D4-matched boards between val_l22_dagger_1k and train: "
            f"best_score diff={dc['best_score_diff']}, best_sq diff={dc['best_sq_diff']}, "
            f"move_score diff={dc['move_score_diff']} of {dc['d4_matches']} matches "
            f"(exact-match move_score identical {dc['exact_move_score_same']}/{dc['exact_matches']})",
        )
    pr = result["probe"]
    if pr:
        if pr["d4_train_overlap"] or pr["color_d4_train_overlap"]:
            add_defect(
                "probe_train_overlap",
                f"probe has {pr['d4_train_overlap']}/{pr['records']} D4 overlaps "
                f"({pr['color_d4_train_overlap']}/{pr['records']} color+D4) with training prefix, "
                f"empties {pr['train_overlap_empty_min']}..{pr['train_overlap_empty_max']}",
            )
        if pr["d4_dagger_overlap"]:
            add_defect(
                "probe_dagger_overlap",
                f"probe has {pr['d4_dagger_overlap']}/{pr['records']} D4 overlaps with "
                "val_l22_dagger_1k",
            )
        if pr["train_best_sq_conflicts"]:
            add_defect(
                "probe_label_conflicts",
                f"probe best_sq disagrees with D4-aligned train best_sq on "
                f"{pr['train_best_sq_conflicts']}/{pr['d4_train_overlap']} overlap rows",
            )

    # Provenance and schema warnings.
    for name in (EGD4_MAIN, EGD4_CLEAN, EGD4_DAGGER):
        fi = file_info.get(name)
        if fi and fi["header"]:
            add_warning(
                f"{name}: EGD4 field_1={fi['header']['field_1']} is undocumented in the repository "
                "and ignored by older loaders; no teacher/version/horizon metadata is stored"
            )
    if result["duplicates"]:
        add_warning(
            "EGD4 src_tag values are undocumented and unused for splitting; "
            f"duplicate groups span src_tag values {result['duplicates']['groups_by_src_tag']}"
        )
    if probe_parsed is not None:
        add_warning(
            "SOT8 probe near_mask semantics and provenance (teacher/version/horizon) are "
            "undocumented; record values are consistent with near_mask containing best_sq "
            "and a subset of nonzero-policy legal moves"
        )
    add_warning(
        "dataset/checkpoint provenance (teacher scripts, version, horizon, seed, license) is "
        "not included; see NOTICE.md and data/SPLIT_MANIFEST.md"
    )

    if errors:
        result["status"] = "integrity_error"
    elif strict and known_defects:
        result["status"] = "strict_failure"
    else:
        result["status"] = "ok"
    result["integrity_errors"] = errors
    result["warnings"] = warnings
    result["known_defects"] = known_defects
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit Mars v4 EGD4/SOT8 datasets, hashes, labels, and lineage."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing the data files and SHA256SUMS.txt (default: data)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the human-readable summary",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit nonzero if known contamination/label defects are present",
    )
    args = parser.parse_args(argv)
    result = run_audit(args.data_dir, args.strict)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(render_human(result))
    if result["integrity_errors"]:
        return 1
    if args.strict and result["known_defects"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
