#!/usr/bin/env python3
"""Offline MoE-CORE 40-layer slot optimizer & co-activation analyzer (Rev 5.0 M2).

Streaming / low-RAM (< 400 MB RSS) analyzer for results/router_trace.bin
(raw uint8 [N_tokens, 40, 8], 320 B/token).

Outputs packed/qwen4_moecore_slots.bin ("Q4MCOR01", 41,136 B):
  - magic[8]        = "Q4MCOR01"
  - uint32 header   = (n_layers=40, n_experts=256, ref_slots=3500, reserved=0)
  - float  share[40] (K_l / S_ref summing to 1.0)
  - uint32 counts[40 * 256] (exact trace frequency counts for LBA pre-warming)

Usage:
    python scripts/offline_prep.py --trace results/router_trace.bin --out packed/qwen4_moecore_slots.bin
"""
from __future__ import annotations

import argparse
import heapq
import struct
from pathlib import Path

N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
REC_BYTES = N_LAYERS * TOP_K
MAGIC = b"Q4MCOR01"


def analyze_trace(trace_path: Path, ref_slots: int = 3500, verify_m: int = 5) -> tuple[list[list[int]], list[list[dict[tuple[int, int], int]]]]:
    """Stream router_trace.bin token-by-token (peak RSS < 20 MB)."""
    freq = [[0] * N_EXPERTS for _ in range(N_LAYERS)]
    # Track per-layer pair co-activations within M=5 verify rounds for Part B
    # Store only sparse dict counts per layer (tiny: <= 32k pairs max per layer)
    coact: list[dict[tuple[int, int], int]] = [{} for _ in range(N_LAYERS)]
    round_sets: list[set[int]] = [set() for _ in range(N_LAYERS)]
    round_uniq_lists: list[list[list[int]]] = [[] for _ in range(N_LAYERS)]
    n_tok = 0
    in_round = 0

    with trace_path.open("rb") as f:
        while True:
            buf = f.read(REC_BYTES)
            if len(buf) < REC_BYTES:
                break
            n_tok += 1
            off = 0
            for l in range(N_LAYERS):
                fl = freq[l]
                rs = round_sets[l]
                for _ in range(TOP_K):
                    e = buf[off]
                    fl[e] += 1
                    rs.add(e)
                    off += 1
            in_round += 1
            if in_round == verify_m:
                for l in range(N_LAYERS):
                    ulist = sorted(round_sets[l])
                    round_sets[l].clear()
                    # Keep up to 1,250 rounds for contiguous run-length eval
                    if len(round_uniq_lists[l]) < 1500:
                        round_uniq_lists[l].append(ulist)
                    cl = coact[l]
                    m = len(ulist)
                    for i in range(m):
                        a = ulist[i]
                        for j in range(i + 1, m):
                            b = ulist[j]
                            key = (a, b)
                            cl[key] = cl.get(key, 0) + 1
                in_round = 0

    print(f"Loaded trace: {n_tok} tokens ({n_tok // verify_m} M={verify_m} rounds) from {trace_path}")
    return freq, round_uniq_lists, coact  # type: ignore[return-value]


def moecore_allocate(freq: list[list[int]], total_slots: int, min_k: int = 8) -> tuple[list[int], float, float]:
    """Greedy marginal-gain donor-receiver allocation across 40 layers."""
    sorted_f = [sorted(freq[l], reverse=True) for l in range(N_LAYERS)]
    K = [min_k] * N_LAYERS
    # Max-heap of (-next_marginal_gain, layer_idx)
    heap: list[tuple[int, int]] = []
    for l in range(N_LAYERS):
        if K[l] < N_EXPERTS:
            heapq.heappush(heap, (-sorted_f[l][K[l]], l))
    cur = sum(K)
    while cur < total_slots and heap:
        neg_gain, l = heapq.heappop(heap)
        K[l] += 1
        cur += 1
        if K[l] < N_EXPERTS:
            heapq.heappush(heap, (-sorted_f[l][K[l]], l))

    total_hits_all = sum(sum(fl) for fl in freq) or 1
    mc_hits = sum(sum(sorted_f[l][: K[l]]) for l in range(N_LAYERS))
    uni_k = max(1, min(N_EXPERTS, total_slots // N_LAYERS))
    uni_hits = sum(sum(sorted_f[l][:uni_k]) for l in range(N_LAYERS))
    return K, 100.0 * mc_hits / total_hits_all, 100.0 * uni_hits / total_hits_all


def greedy_coact_order(coact_l: dict[tuple[int, int], int], freq_l: list[int]) -> list[int]:
    """Build a greedy nearest-neighbor permutation maximizing adjacent co-activation weight."""
    adj: list[dict[int, int]] = [{} for _ in range(N_EXPERTS)]
    for (a, b), w in coact_l.items():
        adj[a][b] = w
        adj[b][a] = w
    visited = [False] * N_EXPERTS
    # Start from hottest expert
    cur = max(range(N_EXPERTS), key=lambda e: freq_l[e])
    order = [cur]
    visited[cur] = True
    for _ in range(N_EXPERTS - 1):
        best = -1
        best_w = -1
        for nb, w in adj[cur].items():
            if not visited[nb] and w > best_w:
                best_w = w
                best = nb
        if best < 0:
            for e in range(N_EXPERTS):
                if not visited[e]:
                    best = e
                    break
        visited[best] = True
        order.append(best)
        cur = best
    return order


def avg_run_length(round_lists: list[list[list[int]]], perms: list[list[int]]) -> float:
    """Average contiguous run length of active unique experts per layer per round."""
    runs = 0
    total = 0
    for l in range(N_LAYERS):
        inv = [0] * N_EXPERTS
        for pos, e in enumerate(perms[l]):
            inv[e] = pos
        for ulist in round_lists[l]:
            if not ulist:
                continue
            ps = sorted(inv[e] for e in ulist)
            total += len(ps)
            r = 1
            for i in range(1, len(ps)):
                if ps[i] != ps[i - 1] + 1:
                    r += 1
            runs += r
    return total / max(1, runs)


def write_moecore_bin(out_path: Path, K: list[int], freq: list[list[int]], ref_slots: int) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tot_k = float(sum(K))
    shares = [k / tot_k for k in K]
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", N_LAYERS, N_EXPERTS, ref_slots, 0))
        f.write(struct.pack(f"<{N_LAYERS}f", *shares))
        for l in range(N_LAYERS):
            f.write(struct.pack(f"<{N_EXPERTS}I", *freq[l]))
    return out_path.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline MoE-CORE & co-activation analyzer.")
    ap.add_argument("--trace", required=True, help="Path to results/router_trace.bin")
    ap.add_argument("--out", default="packed/qwen4_moecore_slots.bin", help="Output binary path")
    ap.add_argument("--ref-slots", type=int, default=3500, help="Reference total RAM slot budget")
    args = ap.parse_args()

    freq, round_lists, coact = analyze_trace(Path(args.trace), args.ref_slots)  # type: ignore[misc]

    print("\n=== Part A: MoE-CORE Greedy Donor-Receiver Allocation ===")
    for s in (3144, args.ref_slots, 3600):
        K, mc_hit, uni_hit = moecore_allocate(freq, s)
        Ks = sorted(K)
        print(
            f"  S={s:4d} | uniform={uni_hit:6.2f}% vs MoE-CORE={mc_hit:6.2f}% "
            f"(+{mc_hit - uni_hit:4.2f} pp) | K_l min={Ks[0]} med={Ks[20]} max={Ks[-1]}"
        )

    K_ref, mc_hit, uni_hit = moecore_allocate(freq, args.ref_slots)
    sz = write_moecore_bin(Path(args.out), K_ref, freq, args.ref_slots)
    print(f"Wrote {args.out} ({sz} bytes)")

    print("\n=== Part B: Co-Activation Adjacency Analysis (M=5 rounds) ===")
    nat_perms = [list(range(N_EXPERTS)) for _ in range(N_LAYERS)]
    co_perms = [greedy_coact_order(coact[l], freq[l]) for l in range(N_LAYERS)]
    nat_run = avg_run_length(round_lists, nat_perms)
    co_run = avg_run_length(round_lists, co_perms)
    ratio = co_run / max(1e-9, nat_run)
    print(f"  Natural ID avg run length : {nat_run:.3f} experts/run")
    print(f"  Co-act perm avg run length: {co_run:.3f} experts/run")
    print(f"  Coalescing ratio          : {ratio:.3f}x")
    if ratio > 1.5:
        print("  RECOMMENDATION: > 1.5x gain — offline repack worth considering.")
    else:
        print("  RECOMMENDATION: <= 1.5x gain — keep natural order (avoid 13 GiB UFS repack wear).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
