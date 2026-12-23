#!/usr/bin/env python3
"""Round-level W-TinyLFU expert cache simulator for Gate 3 (Rev 4.0).

Reads router_trace.bin (raw uint8 [N_tokens, 40, 8], 320 B/tok) OR generates a
synthetic Zipf trace for offline validation. Matches qwen4_engine.c's exact
8-bit saturating W-TinyLFU frequency counter (halving every 32,768 ops),
frequency+LRU victim eviction, and unique-expert deduplication per verify round.

Uses an O(log cap) heapq min-heap with lazy deletion and epoch rebuild on
halving so 20K-token sweeps run in seconds.

Usage:
    python scripts/sim_wtinylfu.py --verify-heap
    python scripts/sim_wtinylfu.py --trace results/router_trace.bin --manifest results/gate3_trace_manifest.json --dram-bw 46.0 --ufs-bw 2.14
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
TOTAL_KEYS = N_LAYERS * N_EXPERTS  # 10,240

PROFILE_SLAB_MB = {
    "Q4_0": 1.77,
    "B-T (4.0b)": 1.57,
    "A-3b (3.0b)": 1.18,
    "A (2.15b)": 0.85,
}
FIXED_DRAM_GB_PER_ROUND = 1.15


def load_trace(path: Path) -> list[list[list[int]]]:
    raw = path.read_bytes()
    rec_sz = N_LAYERS * TOP_K
    if len(raw) < rec_sz:
        raise ValueError(f"Trace too small: {len(raw)} bytes (< {rec_sz})")
    n_tok = len(raw) // rec_sz
    raw = raw[: n_tok * rec_sz]
    if np is not None:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_tok, N_LAYERS, TOP_K)
        return arr.tolist()
    out = []
    idx = 0
    for _ in range(n_tok):
        layers = []
        for _ in range(N_LAYERS):
            layers.append(list(raw[idx : idx + TOP_K]))
            idx += TOP_K
        out.append(layers)
    return out


def gen_synthetic_trace(n_tokens: int, alpha: float, seed: int = 42) -> list[list[list[int]]]:
    """Generate Zipf-distributed MoE routing trace with per-layer permutations."""
    if np is not None:
        rng = np.random.default_rng(seed)
        ranks = np.arange(1, N_EXPERTS + 1, dtype=np.float64)
        base_p = 1.0 / (ranks ** alpha)
        base_p /= base_p.sum()
        perms = [rng.permutation(N_EXPERTS) for _ in range(N_LAYERS)]
        out = np.empty((n_tokens, N_LAYERS, TOP_K), dtype=np.uint8)
        for l in range(N_LAYERS):
            perm = perms[l]
            for t in range(n_tokens):
                picks = rng.choice(N_EXPERTS, size=TOP_K, replace=False, p=base_p)
                out[t, l, :] = perm[picks]
        return out.tolist()
    import random
    rng_py = random.Random(seed)
    weights = [1.0 / ((i + 1) ** alpha) for i in range(N_EXPERTS)]
    out_py = []
    for _ in range(n_tokens):
        layers = []
        for _ in range(N_LAYERS):
            chosen = set()
            while len(chosen) < TOP_K:
                chosen.add(rng_py.choices(range(N_EXPERTS), weights=weights, k=1)[0])
            layers.append(list(chosen))
        out_py.append(layers)
    return out_py


def _simulate_pool_heap(
    trace: list[list[list[int]]],
    cap: int,
    verify_m: int,
    global_elastic: bool,
    admit_2hit: bool,
) -> dict[str, float]:
    n_tokens = len(trace)
    n_rounds = n_tokens // verify_m
    if n_rounds == 0:
        return {"hit_rate": 0.0, "misses_per_round": 0.0, "uniq_per_round": 0.0, "rounds": 0.0}

    key_freq = [0] * TOTAL_KEYS
    freq_ops = 0
    clock = 0
    total_uniq = 0
    total_hits = 0
    total_misses = 0

    n_pools = 1 if global_elastic else N_LAYERS
    caches: list[dict[int, int]] = [{} for _ in range(n_pools)]
    heaps: list[list[tuple[int, int, int]]] = [[] for _ in range(n_pools)]

    def rebuild_heaps() -> None:
        for pi in range(n_pools):
            h = [(key_freq[ck], clru, ck) for ck, clru in caches[pi].items()]
            heapq.heapify(h)
            heaps[pi] = h

    def touch_freq(key: int) -> None:
        nonlocal freq_ops
        v = key_freq[key] + 1
        key_freq[key] = 255 if v > 255 else v
        freq_ops += 1
        if (freq_ops & 0x7FFF) == 0:
            for i in range(TOTAL_KEYS):
                key_freq[i] >>= 1
            rebuild_heaps()

    def pop_victim(pi: int, pinned: set[int]) -> tuple[int, int]:
        h = heaps[pi]
        c = caches[pi]
        skipped: list[tuple[int, int, int]] = []
        victim = -1
        vf = 999
        while h:
            cf, clru, ck = heapq.heappop(h)
            cur_lru = c.get(ck)
            if cur_lru is None or cur_lru != clru or key_freq[ck] != cf:
                continue
            if ck in pinned:
                skipped.append((cf, clru, ck))
                continue
            victim = ck
            vf = cf
            break
        for item in skipped:
            heapq.heappush(h, item)
        return victim, vf

    for r in range(n_rounds):
        base_t = r * verify_m
        for l in range(N_LAYERS):
            pi = 0 if global_elastic else l
            c = caches[pi]
            uniq_keys: set[int] = set()
            base_k = l * N_EXPERTS
            for b in range(verify_m):
                row = trace[base_t + b][l]
                for e in row:
                    uniq_keys.add(base_k + e)
            clock += 1
            total_uniq += len(uniq_keys)
            pinned: set[int] = set()
            for k in uniq_keys:
                touch_freq(k)
                if k in c:
                    total_hits += 1
                    c[k] = clock
                    heapq.heappush(heaps[pi], (key_freq[k], clock, k))
                    pinned.add(k)
                else:
                    total_misses += 1
                    if len(c) < cap:
                        c[k] = clock
                        heapq.heappush(heaps[pi], (key_freq[k], clock, k))
                        pinned.add(k)
                    else:
                        victim, vf = pop_victim(pi, pinned)
                        if victim >= 0 and (not admit_2hit or key_freq[k] >= vf or key_freq[k] >= 2):
                            del c[victim]
                            c[k] = clock
                            heapq.heappush(heaps[pi], (key_freq[k], clock, k))
                            pinned.add(k)
                        elif victim >= 0:
                            # Keep victim in heap if admission filter rejected newcomer
                            heapq.heappush(heaps[pi], (vf, c[victim], victim))

    return {
        "hit_rate": 100.0 * total_hits / max(1, total_uniq),
        "misses_per_round": total_misses / n_rounds,
        "uniq_per_round": total_uniq / n_rounds,
        "hits": float(total_hits),
        "misses": float(total_misses),
        "rounds": float(n_rounds),
    }


def _simulate_pool_bruteforce(
    trace: list[list[list[int]]],
    cap: int,
    verify_m: int,
    global_elastic: bool,
    admit_2hit: bool,
) -> dict[str, float]:
    """Exact reference O(cap) scan simulator used only by --verify-heap."""
    n_rounds = len(trace) // verify_m
    key_freq = [0] * TOTAL_KEYS
    freq_ops = 0
    clock = 0
    total_uniq = 0
    total_hits = 0
    total_misses = 0
    n_pools = 1 if global_elastic else N_LAYERS
    caches: list[dict[int, int]] = [{} for _ in range(n_pools)]

    for r in range(n_rounds):
        base_t = r * verify_m
        for l in range(N_LAYERS):
            c = caches[0 if global_elastic else l]
            uniq_keys: set[int] = set()
            base_k = l * N_EXPERTS
            for b in range(verify_m):
                for e in trace[base_t + b][l]:
                    uniq_keys.add(base_k + e)
            clock += 1
            total_uniq += len(uniq_keys)
            pinned: set[int] = set()
            for k in uniq_keys:
                v = key_freq[k] + 1
                key_freq[k] = 255 if v > 255 else v
                freq_ops += 1
                if (freq_ops & 0x7FFF) == 0:
                    for i in range(TOTAL_KEYS):
                        key_freq[i] >>= 1
                if k in c:
                    total_hits += 1
                    c[k] = clock
                    pinned.add(k)
                else:
                    total_misses += 1
                    if len(c) < cap:
                        c[k] = clock
                        pinned.add(k)
                    else:
                        victim = -1
                        vf = 999
                        vlru = 1 << 62
                        for ck, clru in c.items():
                            if ck in pinned:
                                continue
                            cf = key_freq[ck]
                            if cf < vf or (cf == vf and clru < vlru) or (cf == vf and clru == vlru and ck < victim):
                                vf = cf
                                vlru = clru
                                victim = ck
                        if victim >= 0 and (not admit_2hit or key_freq[k] >= vf or key_freq[k] >= 2):
                            del c[victim]
                            c[k] = clock
                            pinned.add(k)
    return {
        "hits": float(total_hits),
        "misses": float(total_misses),
        "rounds": float(n_rounds),
    }


def simulate_wtinylfu(
    trace: list[list[list[int]]],
    ram_per_layer: int,
    verify_m: int,
    global_elastic: bool = True,
    admit_2hit: bool = False,
) -> dict[str, float]:
    cap = (N_LAYERS * ram_per_layer) if global_elastic else ram_per_layer
    return _simulate_pool_heap(trace, cap, verify_m, global_elastic, admit_2hit)


def project_tok_s(misses_round: float, uniq_round: float, slab_mb: float, dram_bw: float, ufs_bw: float, tau: float) -> float:
    miss_gb = (misses_round * slab_mb) / 1000.0
    dram_gb = FIXED_DRAM_GB_PER_ROUND + (uniq_round * slab_mb) / 1000.0
    t_ufs = miss_gb / max(0.1, ufs_bw)
    t_dram = dram_gb / max(1.0, dram_bw)
    t_round = max(t_dram, t_ufs) + 0.15 * min(t_dram, t_ufs)
    return tau / max(1e-6, t_round)


def print_table(
    label: str,
    trace: list[list[list[int]]],
    ram_list: list[int],
    m_list: list[int],
    dram_bw: float,
    ufs_bw: float,
    tau: float,
    global_elastic: bool,
    admit_2hit: bool,
) -> None:
    print(f"\n### {label} ({len(trace)} tokens)")
    print("| R (exp/L) | M | Uniq/rnd | Miss/rnd | Hit% | Q4_0 MB/r | B-T MB/r | A-3b MB/r | A MB/r | A-3b tok/s |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    mb_r65_m3_bt = None
    mb_r87_m3_a3b = None

    for r in ram_list:
        for m in m_list:
            st = simulate_wtinylfu(trace, r, m, global_elastic=global_elastic, admit_2hit=admit_2hit)
            mr = st["misses_per_round"]
            ur = st["uniq_per_round"]
            mb_q4 = mr * PROFILE_SLAB_MB["Q4_0"]
            mb_bt = mr * PROFILE_SLAB_MB["B-T (4.0b)"]
            mb_a3b = mr * PROFILE_SLAB_MB["A-3b (3.0b)"]
            mb_a = mr * PROFILE_SLAB_MB["A (2.15b)"]
            tps_a3b = project_tok_s(mr, ur, PROFILE_SLAB_MB["A-3b (3.0b)"], dram_bw, ufs_bw, tau)

            if r == 65 and m == 3:
                mb_r65_m3_bt = mb_bt
            if r == 87 and m == 3:
                mb_r87_m3_a3b = mb_a3b

            print(
                f"| {r:4d} | {m} | {ur:6.1f} | {mr:6.1f} | {st['hit_rate']:5.1f} "
                f"| {mb_q4:7.1f} | {mb_bt:7.1f} | {mb_a3b:7.1f} | {mb_a:6.1f} | {tps_a3b:6.1f} |"
            )

    print(f"\n=== GATE 3 GO / NO-GO CHECK [{label}, M=3] ===")
    if mb_r65_m3_bt is not None and mb_r65_m3_bt < 95.0:
        print(f"  PASS Profile B-T (4.0b): {mb_r65_m3_bt:.1f} MB/round at 65R (< 95 MB/round)")
    elif mb_r87_m3_a3b is not None and mb_r87_m3_a3b < 80.0:
        print(f"  PASS Profile A-3b (EXL3-MCG3 3.0b): {mb_r87_m3_a3b:.1f} MB/round at 87R (< 80 MB/round)")
    elif mb_r87_m3_a3b is not None and mb_r87_m3_a3b > 155.0:
        print(f"  FALLBACK Profile A (2.15b): flat route ({mb_r87_m3_a3b:.1f} MB/round at 87R > 155)")
    else:
        val = mb_r87_m3_a3b if mb_r87_m3_a3b is not None else float("nan")
        print(f"  BORDERLINE: {val:.1f} MB/round at 87R (between 80 and 155 MB/round)")


def verify_heap() -> int:
    trace = gen_synthetic_trace(250, alpha=1.15, seed=7)
    for global_elastic in (True, False):
        for admit_2hit in (False, True):
            for r in (32, 65):
                for m in (2, 3):
                    cap = N_LAYERS * r if global_elastic else r
                    a = _simulate_pool_heap(trace, cap, m, global_elastic, admit_2hit)
                    b = _simulate_pool_bruteforce(trace, cap, m, global_elastic, admit_2hit)
                    assert a["hits"] == b["hits"] and a["misses"] == b["misses"], (
                        f"Mismatch ge={global_elastic} a2={admit_2hit} r={r} m={m}: heap={a} bf={b}"
                    )
    print("[OK] sim_wtinylfu --verify-heap: 0 discrepancies across 16 configs (global/per-layer x 2-hit x R x M)")
    return 0


def parse_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 3 round-level W-TinyLFU simulator.")
    ap.add_argument("--trace", default=None, help="Path to router_trace.bin")
    ap.add_argument("--manifest", default=None, help="Optional gate3_trace_manifest.json for Chat/Code slice breakdown")
    ap.add_argument("--synthetic", type=int, default=0, help="Generate synthetic Zipf trace with N tokens")
    ap.add_argument("--alpha", type=float, default=1.15, help="Zipf exponent for synthetic trace")
    ap.add_argument("--ram-list", default="65,75,87,100,121", help="Comma-separated RAM experts/layer")
    ap.add_argument("--m-list", default="2,3,4,6", help="Comma-separated verify widths M")
    ap.add_argument("--dram-bw", type=float, default=46.0, help="Sustained Dual-PU DRAM BW (GB/s)")
    ap.add_argument("--ufs-bw", type=float, default=3.0, help="Sustained UFS 4.0 O_DIRECT BW (GB/s)")
    ap.add_argument("--tau", type=float, default=2.10, help="Expected accepted tokens per round")
    ap.add_argument("--per-layer", action="store_true", help="Use fixed per-layer slots instead of global elastic pool")
    ap.add_argument("--admit-2hit", action="store_true", help="Enable 2-hit admission filter")
    ap.add_argument("--verify-heap", action="store_true", help="Verify O(log cap) heap matches brute-force scan")
    args = ap.parse_args()

    if args.verify_heap:
        return verify_heap()

    if args.trace:
        trace_path = Path(args.trace)
        trace = load_trace(trace_path)
        src = f"{trace_path} ({len(trace)} tokens)"
    else:
        n = args.synthetic if args.synthetic > 0 else 2000
        trace = gen_synthetic_trace(n, args.alpha)
        src = f"synthetic Zipf(alpha={args.alpha:.2f}, {n} tokens)"

    ram_list = parse_ints(args.ram_list)
    m_list = parse_ints(args.m_list)
    pool_mode = "per-layer" if args.per_layer else "global-elastic"
    print(
        f"Source: {src} | Pool: {pool_mode} | Admit2Hit: {args.admit_2hit} | "
        f"DRAM: {args.dram_bw} GB/s | UFS: {args.ufs_bw} GB/s | tau: {args.tau}"
    )

    print_table(
        "COMBINED",
        trace,
        ram_list,
        m_list,
        args.dram_bw,
        args.ufs_bw,
        args.tau,
        global_elastic=(not args.per_layer),
        admit_2hit=args.admit_2hit,
    )

    if args.manifest and Path(args.manifest).exists():
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        chat_idx: list[list[list[int]]] = []
        code_idx: list[list[list[int]]] = []
        for seg in manifest.get("segments", []):
            s0 = int(seg["start_tok"])
            s1 = min(len(trace), int(seg["end_tok"]))
            if s1 <= s0:
                continue
            src_name = seg.get("source", "")
            if src_name in ("wildbench", "mt_bench"):
                chat_idx.extend(trace[s0:s1])
            elif src_name in ("bigcodebench", "swebench"):
                code_idx.extend(trace[s0:s1])
        if len(chat_idx) >= 60:
            print_table(
                "CHAT ONLY (WildBench + MT-Bench)",
                chat_idx,
                ram_list,
                m_list,
                args.dram_bw,
                args.ufs_bw,
                args.tau,
                global_elastic=(not args.per_layer),
                admit_2hit=args.admit_2hit,
            )
        if len(code_idx) >= 60:
            print_table(
                "CODE ONLY (BigCodeBench + SWE-bench)",
                code_idx,
                ram_list,
                m_list,
                args.dram_bw,
                args.ufs_bw,
                args.tau,
                global_elastic=(not args.per_layer),
                admit_2hit=args.admit_2hit,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
