#!/usr/bin/env python3
"""Offline CSV-Decode centroid & radius builder for certified exact top_k=20 lm_head.

Computes K-means cluster centroids mu_c and exact upper-bound radii:
    R_c = max_{i in c} ||W_i - mu_c||_2
plus conservative FP16 accumulation safety margin eps_acc so that:
    <W_i, h_t> <= <mu_c, h_t> + (R_c + eps_acc) * ||h_t||_2
holds with mathematical certainty for every token i in cluster c.

Binary format (Q4CSVD01, 128B aligned):
    Header: magic[8]="Q4CSVD01", u32 V, u32 D, u32 C, f32 eps_acc, u32 offsets_off,
            u32 token_ids_off, u32 centroids_off, u32 radii_off
    offsets[C+1] (u32 CSR), token_ids[V] (u32), centroids[C*D] (f32), radii[C] (f32)

Usage:
    python scripts/build_csv_centroids.py --synthetic-test build/test_csv.bin
    python scripts/build_csv_centroids.py --from-lm-head-dir packed/lm_head_q6 --out packed/qwen4_csv_centroids.bin --clusters 2048 --iters 12 --eps-acc 0.02
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = b"Q4CSVD01"


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_lm_head_q6_g64(lm_dir: Path, vocab_n: int = 248320, dim: int = 2048) -> np.ndarray:
    """Dequantize Q6_g64 weight/scales/biases matching repack_q6s_row in src/qwen4_engine.c."""
    ng = dim // 64
    row_u32 = ng * 12  # 384 uint32 = 1536 bytes
    w_path = lm_dir / "weight.bin"
    s_path = lm_dir / "scales.bin"
    b_path = lm_dir / "biases.bin"
    w_raw = np.fromfile(w_path, dtype=np.uint32)
    s_raw = np.fromfile(s_path, dtype=np.uint16)
    b_raw = np.fromfile(b_path, dtype=np.uint16)
    expected_w = vocab_n * row_u32
    expected_sb = vocab_n * ng
    if w_raw.size != expected_w or s_raw.size != expected_sb or b_raw.size != expected_sb:
        raise ValueError(
            f"Unexpected sizes in {lm_dir}: w={w_raw.size} (exp {expected_w}), "
            f"s={s_raw.size} (exp {expected_sb}), b={b_raw.size} (exp {expected_sb})"
        )
    w_raw = w_raw.reshape(vocab_n, ng, 4, 3)
    scales = bf16_to_f32(s_raw.reshape(vocab_n, ng))
    biases = bf16_to_f32(b_raw.reshape(vocab_n, ng))

    out = np.empty((vocab_n, dim), dtype=np.float32)
    chunk = 8192
    for r0 in range(0, vocab_n, chunk):
        r1 = min(r0 + chunk, vocab_n)
        tri = w_raw[r0:r1]
        w0 = tri[..., 0]
        w1 = tri[..., 1]
        w2 = tri[..., 2]
        u = np.empty((r1 - r0, ng, 4, 16), dtype=np.uint8)
        u[..., 0] = w0 & 63
        u[..., 1] = (w0 >> 6) & 63
        u[..., 2] = (w0 >> 12) & 63
        u[..., 3] = (w0 >> 18) & 63
        u[..., 4] = (w0 >> 24) & 63
        u[..., 5] = ((w0 >> 30) | (w1 << 2)) & 63
        u[..., 6] = (w1 >> 4) & 63
        u[..., 7] = (w1 >> 10) & 63
        u[..., 8] = (w1 >> 16) & 63
        u[..., 9] = (w1 >> 22) & 63
        u[..., 10] = ((w1 >> 28) | (w2 << 4)) & 63
        u[..., 11] = (w2 >> 2) & 63
        u[..., 12] = (w2 >> 8) & 63
        u[..., 13] = (w2 >> 14) & 63
        u[..., 14] = (w2 >> 20) & 63
        u[..., 15] = (w2 >> 26) & 63
        uf = u.reshape(r1 - r0, ng, 64).astype(np.float32)
        uf *= scales[r0:r1, :, None]
        uf += biases[r0:r1, :, None]
        out[r0:r1] = uf.reshape(r1 - r0, dim)
    return out


def kmeans_numpy(w: np.ndarray, n_clusters: int, n_iters: int = 12, seed: int = 42, verbose: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = w.shape
    c_idx = rng.choice(n, size=n_clusters, replace=False)
    centroids = w[c_idx].copy().astype(np.float32)
    labels = np.zeros(n, dtype=np.int32)
    for it in range(n_iters):
        t0 = time.perf_counter()
        c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T
        new_c = np.zeros_like(centroids)
        for s in range(0, n, 4096):
            e = min(s + 4096, n)
            chunk = w[s:e]
            dots = chunk @ centroids.T
            lbl = np.argmin(c_norm2 - 2.0 * dots, axis=1).astype(np.int32)
            labels[s:e] = lbl
            np.add.at(new_c, lbl, chunk)
        counts = np.bincount(labels, minlength=n_clusters)
        non_empty = counts > 0
        new_c[non_empty] /= counts[non_empty, None]
        empty = np.where(~non_empty)[0]
        if len(empty) > 0:
            new_c[empty] = w[rng.choice(n, size=len(empty), replace=False)]
        centroids = new_c
        if verbose:
            dt = time.perf_counter() - t0
            print(f"  [kmeans] iter {it + 1}/{n_iters} done in {dt:.2f}s (empty={len(empty)}, min_cnt={int(counts.min())}, max_cnt={int(counts.max())})", flush=True)
    return centroids, labels


def compute_radii(w: np.ndarray, centroids: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    radii = np.zeros(n_clusters, dtype=np.float32)
    for c in range(n_clusters):
        mask = labels == c
        if np.any(mask):
            diffs = w[mask] - centroids[c]
            radii[c] = float(np.max(np.linalg.norm(diffs, axis=1)))
    return radii


def write_csv_bin(
    out_path: Path,
    centroids: np.ndarray,
    radii: np.ndarray,
    labels: np.ndarray,
    eps_acc: float,
) -> None:
    n_clusters, dim = centroids.shape
    vocab_n = labels.shape[0]
    order = np.argsort(labels, kind="stable").astype(np.uint32)
    counts = np.bincount(labels, minlength=n_clusters).astype(np.uint32)
    offsets = np.zeros(n_clusters + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum(counts)

    def align128(x: int) -> int:
        return (x + 127) & ~127

    hdr_sz = align128(8 + 8 * 4)
    off_offsets = hdr_sz
    off_tids = align128(off_offsets + offsets.nbytes)
    off_cent = align128(off_tids + order.nbytes)
    off_rad = align128(off_cent + centroids.astype(np.float32).nbytes)

    hdr = struct.pack(
        "<8sIIIfIIII",
        MAGIC,
        vocab_n,
        dim,
        n_clusters,
        float(eps_acc),
        off_offsets,
        off_tids,
        off_cent,
        off_rad,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(b"\x00" * (off_offsets - len(hdr)))
        f.write(offsets.tobytes())
        f.write(b"\x00" * (off_tids - (off_offsets + offsets.nbytes)))
        f.write(order.tobytes())
        f.write(b"\x00" * (off_cent - (off_tids + order.nbytes)))
        f.write(centroids.astype(np.float32).tobytes())
        f.write(b"\x00" * (off_rad - (off_cent + centroids.astype(np.float32).nbytes)))
        f.write(radii.astype(np.float32).tobytes())


def verify_exact_topk(
    w: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
    labels: np.ndarray,
    eps_acc: float,
    k: int = 20,
    n_queries: int = 16,
) -> tuple[float, float]:
    rng = np.random.default_rng(999)
    n_clusters, dim = centroids.shape
    members = [np.where(labels == c)[0] for c in range(n_clusters)]
    pruned_fracs = []
    exact_matches = 0
    for _ in range(n_queries):
        h = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
        h_norm = float(np.linalg.norm(h))
        bounds = centroids @ h + (radii + eps_acc) * h_norm
        order = np.argsort(-bounds)
        top_vals: list[float] = []
        top_ids: list[int] = []
        evaluated = 0
        for c in order:
            if len(top_vals) == k and bounds[c] < top_vals[-1]:
                break
            mids = members[c]
            evaluated += len(mids)
            dots = w[mids] @ h
            for tid, val in zip(mids, dots):
                fv = float(val)
                if len(top_vals) < k or fv > top_vals[-1]:
                    top_vals.append(fv)
                    top_ids.append(int(tid))
                    paired = sorted(zip(top_vals, top_ids), key=lambda p: -p[0])[:k]
                    top_vals = [p[0] for p in paired]
                    top_ids = [p[1] for p in paired]
        full = w @ h
        ref_ids = set(np.argsort(-full)[:k].tolist())
        if set(top_ids) == ref_ids:
            exact_matches += 1
        pruned_fracs.append(1.0 - evaluated / w.shape[0])
    return 100.0 * exact_matches / n_queries, 100.0 * float(np.mean(pruned_fracs))


def synthetic_test(out_path: Path) -> int:
    rng = np.random.default_rng(11)
    n_clusters, per_c, dim = 64, 64, 64
    centers = rng.normal(0.0, 3.0, size=(n_clusters, dim)).astype(np.float32)
    w = np.vstack([c + rng.normal(0.0, 0.12, size=(per_c, dim)).astype(np.float32) for c in centers])
    centroids, labels = kmeans_numpy(w, n_clusters=n_clusters, n_iters=10)
    radii = compute_radii(w, centroids, labels, n_clusters)
    eps_acc = 1e-4
    write_csv_bin(out_path, centroids, radii, labels, eps_acc)
    match_pct, pruned_pct = verify_exact_topk(w, centroids, radii, labels, eps_acc, k=20, n_queries=16)
    assert match_pct == 100.0, f"Expected 100% exact top-20 match, got {match_pct}%"
    print(f"[OK] build_csv_centroids synthetic: exact_top20={match_pct:.1f}%, avg_pruned={pruned_pct:.1f}% -> {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Q4CSVD01 CSV-Decode centroids & radii.")
    ap.add_argument("--synthetic-test", default=None, help="Run synthetic clustered lm_head test")
    ap.add_argument("--from-lm-head-dir", default=None, help="Directory with Q6_g64 weight.bin, scales.bin, biases.bin")
    ap.add_argument("--out", default="packed/qwen4_csv_centroids.bin", help="Output Q4CSVD01 binary path")
    ap.add_argument("--clusters", type=int, default=2048, help="Number of K-means clusters")
    ap.add_argument("--iters", type=int, default=12, help="Number of K-means iterations")
    ap.add_argument("--eps-acc", type=float, default=0.02, help="Conservative FP32/INT8 dot error margin")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--verify-queries", type=int, default=32)
    args = ap.parse_args()
    if args.synthetic_test:
        return synthetic_test(Path(args.synthetic_test))
    if args.from_lm_head_dir:
        lm_dir = Path(args.from_lm_head_dir)
        out_path = Path(args.out)
        t0 = time.perf_counter()
        print(f"[CSV] Dequantizing Q6_g64 lm_head from {lm_dir} ({args.vocab}x{args.dim})...", flush=True)
        w = dequant_lm_head_q6_g64(lm_dir, vocab_n=args.vocab, dim=args.dim)
        row_norms = np.linalg.norm(w, axis=1)
        print(f"[CSV] Dequantized in {time.perf_counter()-t0:.2f}s | row_norm min={row_norms.min():.4f} mean={row_norms.mean():.4f} max={row_norms.max():.4f}", flush=True)
        print(f"[CSV] Running K-means C={args.clusters}, iters={args.iters}...", flush=True)
        centroids, labels = kmeans_numpy(w, n_clusters=args.clusters, n_iters=args.iters, seed=42, verbose=True)
        t1 = time.perf_counter()
        radii = compute_radii(w, centroids, labels, args.clusters)
        print(f"[CSV] Radii computed in {time.perf_counter()-t1:.2f}s | R_c min={radii.min():.4f} median={np.median(radii):.4f} max={radii.max():.4f}", flush=True)
        write_csv_bin(out_path, centroids, radii, labels, args.eps_acc)
        print(f"[CSV] Wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB)", flush=True)
        match_pct, pruned_pct = verify_exact_topk(w, centroids, radii, labels, args.eps_acc, k=20, n_queries=args.verify_queries)
        print(f"[CSV] Offline verify ({args.verify_queries} random Gaussian queries, eps_acc={args.eps_acc}): exact_top20={match_pct:.1f}%, avg_pruned={pruned_pct:.1f}%", flush=True)
        assert match_pct == 100.0, f"Expected 100% exact top-20 match, got {match_pct}%"
        return 0
    ap.error("Specify --synthetic-test or --from-lm-head-dir")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
