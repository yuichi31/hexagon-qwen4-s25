#!/usr/bin/env python3
"""Streaming ACE (80 KiB) Global Spectral Proxy (GSP) + Router-Conditioned Refinement (RCR) generator.

Reads qwen4_experts_q3.bin (Q4Q3G641, 4096 B header, 1,376,256 B/expert) one expert at a time
(peak RSS << 400 MB) plus optional --dense qwen4_dense_q4.bin (Q4DENSE1) for BF16 mlp.gate norms.

Output format ("Q4ACE001", 81,984 B total):
  [0..7]   magic = b"Q4ACE001"
  [8..11]  version = 1 (uint32 LE)
  [12..15] n_layers = 40 (uint32 LE)
  [16..19] n_experts = 256 (uint32 LE)
  [20..23] flags (bit 0 = has_rcr_from_dense)
  [24..63] reserved (zeros)
  [64..41023]     float32 gsp[40][256]  (layer-mean normalized to 1.0)
  [41024..81983]  float32 rcr[40][256]  (layer-mean normalized to 1.0)

Usage:
  python scripts/gen_ace_table.py --self-test
  python scripts/gen_ace_table.py --experts packed/qwen4_experts_q3.bin [--dense packed/qwen4_dense_q4.bin] --out packed/qwen4_ace.bin
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

Q3_MAGIC = b"Q4Q3G641"
Q3_HDR_BYTES = 4096
Q3_PROJ_W2 = 262144
Q3_PROJ_W1 = 131072
Q3_PROJ_S = 32768
Q3_PROJ_B = 32768
Q3_PROJ_BYTES = 458752
Q3_SLAB_BYTES = 1376256

ACE_MAGIC = b"Q4ACE001"
ACE_HDR_BYTES = 64
N_LAYERS = 40
N_EXPERTS = 256


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_q3_proj(proj: bytes | np.ndarray, M: int, K: int) -> np.ndarray:
    """Vectorized unpack matching src/qwen4_q3_g64.h:q4_q3_unpack_one exactly."""
    buf = np.frombuffer(proj, dtype=np.uint8) if isinstance(proj, (bytes, bytearray, memoryview)) else proj
    w_lo2 = buf[0:Q3_PROJ_W2]
    w_hi1 = buf[Q3_PROJ_W2:Q3_PROJ_W2 + Q3_PROJ_W1]
    s_u16 = buf[Q3_PROJ_W2 + Q3_PROJ_W1:Q3_PROJ_W2 + Q3_PROJ_W1 + Q3_PROJ_S].view(np.uint16)
    b_u16 = buf[Q3_PROJ_W2 + Q3_PROJ_W1 + Q3_PROJ_S:Q3_PROJ_BYTES].view(np.uint16)
    ng = K // 64
    sc = bf16_u16_to_f32(s_u16).reshape(M, ng, 1)
    bi = bf16_u16_to_f32(b_u16).reshape(M, ng, 1)

    if K == 2048:
        # w_lo2: [M, 4, 128]; shift_lo = (cs*2 + is_odd)*2 for cs in 0..1, is_odd in 0..1
        lo = w_lo2.reshape(M, 4, 128)
        lo_u = np.stack([(lo >> 0) & 3, (lo >> 2) & 3, (lo >> 4) & 3, (lo >> 6) & 3], axis=2)
        # shape: [M, 4(j), 4(cs,odd), 128(b)] -> [M, 4(j), 2(cs), 2(odd), 128(b)] -> transpose to [M, j, cs, b, odd]
        lo_u = lo_u.reshape(M, 4, 2, 2, 128).transpose(0, 1, 2, 4, 3).reshape(M, ng, 64)

        # w_hi1: [M, 2, 128]; shift_hi = ch*2 + is_odd for ch in 0..3, is_odd in 0..1
        hi = w_hi1.reshape(M, 2, 128)
        hi_u = np.stack([(hi >> s) & 1 for s in range(8)], axis=2)
        hi_u = hi_u.reshape(M, 2, 4, 2, 128).transpose(0, 1, 2, 4, 3).reshape(M, ng, 64)
    elif K == 512:
        # w_lo2: [M, 128]; shift_lo = (c*2 + is_odd)*2
        lo = w_lo2.reshape(M, 128)
        lo_u = np.stack([(lo >> 0) & 3, (lo >> 2) & 3, (lo >> 4) & 3, (lo >> 6) & 3], axis=1)
        lo_u = lo_u.reshape(M, 2, 2, 128).transpose(0, 1, 3, 2).reshape(M, ng, 64)

        # w_hi1: [M/2, 128]; shift_hi = rp*4 + c*2 + is_odd
        hi = w_hi1.reshape(M // 2, 128)
        hi_u = np.stack([(hi >> s) & 1 for s in range(8)], axis=1)
        hi_u = hi_u.reshape(M // 2, 2, 2, 2, 128).transpose(0, 1, 2, 4, 3).reshape(M, ng, 64)
    else:
        raise ValueError(f"Unsupported K={K}")

    q = (lo_u | (hi_u << 2)).astype(np.float32)
    return (q * sc + bi).reshape(M, K)


def scalar_unpack_q3_one(proj: bytes, M: int, K: int, r: int, k: int) -> float:
    c = k >> 8
    in_blk = k & 255
    b = in_blk >> 1
    is_odd = in_blk & 1
    if K == 2048:
        j = c >> 1
        cs = c & 1
        byte_lo = proj[r * 512 + j * 128 + b]
        shift_lo = (cs * 2 + is_odd) * 2
        q_lo = (byte_lo >> shift_lo) & 3
        h = c >> 2
        ch = c & 3
        byte_hi = proj[Q3_PROJ_W2 + r * 256 + h * 128 + b]
        shift_hi = ch * 2 + is_odd
        q_hi = (byte_hi >> shift_hi) & 1
    else:
        byte_lo = proj[r * 128 + b]
        shift_lo = (c * 2 + is_odd) * 2
        q_lo = (byte_lo >> shift_lo) & 3
        p = r >> 1
        rp = r & 1
        byte_hi = proj[Q3_PROJ_W2 + p * 128 + b]
        shift_hi = rp * 4 + c * 2 + is_odd
        q_hi = (byte_hi >> shift_hi) & 1
    q = q_lo | (q_hi << 2)
    ng = K >> 6
    g = k >> 6
    s_u16 = struct.unpack_from("<H", proj, Q3_PROJ_W2 + Q3_PROJ_W1 + (r * ng + g) * 2)[0]
    b_u16 = struct.unpack_from("<H", proj, Q3_PROJ_W2 + Q3_PROJ_W1 + Q3_PROJ_S + (r * ng + g) * 2)[0]
    sc = struct.unpack("<f", struct.pack("<I", s_u16 << 16))[0]
    bi = struct.unpack("<f", struct.pack("<I", b_u16 << 16))[0]
    return float(q) * sc + bi


def expert_gsp_score(slab: bytes) -> float:
    """Compute Global Spectral Proxy for one expert slab (gate, up, down)."""
    gate = dequant_q3_proj(slab[0:Q3_PROJ_BYTES], 512, 2048)
    up = dequant_q3_proj(slab[Q3_PROJ_BYTES:2 * Q3_PROJ_BYTES], 512, 2048)
    down = dequant_q3_proj(slab[2 * Q3_PROJ_BYTES:3 * Q3_PROJ_BYTES], 2048, 512)
    fn_g2 = float(np.sum(gate * gate))
    fn_u2 = float(np.sum(up * up))
    fn_d = math.sqrt(max(float(np.sum(down * down)), 1e-12))
    return fn_d * math.sqrt(max(fn_g2 + fn_u2, 1e-12))


def load_dense_rcr(dense_path: Path, n_layers: int, n_experts: int) -> np.ndarray | None:
    """Read BF16 mlp.gate.weight [256, 2048] row norms per layer from Q4DENSE1."""
    if not dense_path.exists():
        return None
    with open(dense_path, "rb") as f:
        magic = f.read(8)
        if magic != b"Q4DENSE1":
            raise ValueError(f"Bad dense magic: {magic!r}")
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        ents = json.loads(f.read(hdr_len).decode("utf-8"))
        idx = {e["name"]: e for e in ents}
        rcr = np.ones((n_layers, n_experts), dtype=np.float32)
        found = 0
        for l in range(n_layers):
            name = f"language_model.model.layers.{l}.mlp.gate.weight"
            e = idx.get(name)
            if not e:
                continue
            f.seek(int(e["offset"]))
            raw = f.read(int(e["size"]))
            w = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(n_experts, -1)
            norms = np.linalg.norm(w, axis=1).astype(np.float32)
            mean_n = float(np.mean(norms))
            rcr[l] = norms / max(mean_n, 1e-8)
            found += 1
        return rcr if found == n_layers else None


def write_ace_bin(out_path: Path, gsp: np.ndarray, rcr: np.ndarray, flags: int) -> None:
    n_layers, n_experts = gsp.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<8sIIII", ACE_MAGIC, 1, n_layers, n_experts, flags)
    hdr = hdr.ljust(ACE_HDR_BYTES, b"\x00")
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(gsp.astype(np.float32).tobytes())
        f.write(rcr.astype(np.float32).tobytes())


def read_ace_bin(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    data = path.read_bytes()
    magic, ver, nl, ne, flags = struct.unpack_from("<8sIIII", data, 0)
    if magic != ACE_MAGIC or ver != 1:
        raise ValueError(f"Invalid ACE header: magic={magic!r} ver={ver}")
    n = nl * ne
    gsp = np.frombuffer(data, dtype=np.float32, count=n, offset=ACE_HDR_BYTES).reshape(nl, ne).copy()
    rcr = np.frombuffer(data, dtype=np.float32, count=n, offset=ACE_HDR_BYTES + n * 4).reshape(nl, ne).copy()
    return gsp, rcr, flags


def run_self_test() -> int:
    rng = np.random.default_rng(42)
    slab = bytearray(Q3_SLAB_BYTES)
    for p_off, (M, K) in enumerate(((512, 2048), (512, 2048), (2048, 512))):
        base = p_off * Q3_PROJ_BYTES
        w2 = rng.integers(0, 256, size=Q3_PROJ_W2, dtype=np.uint8)
        w1 = rng.integers(0, 256, size=Q3_PROJ_W1, dtype=np.uint8)
        s = np.full(Q3_PROJ_S // 2, 0x3C23, dtype=np.uint16)  # ~0.01 BF16-ish
        b = np.full(Q3_PROJ_B // 2, 0xBC00, dtype=np.uint16)  # negative BF16 bias
        slab[base:base + Q3_PROJ_W2] = w2.tobytes()
        slab[base + Q3_PROJ_W2:base + Q3_PROJ_W2 + Q3_PROJ_W1] = w1.tobytes()
        slab[base + Q3_PROJ_W2 + Q3_PROJ_W1:base + Q3_PROJ_W2 + Q3_PROJ_W1 + Q3_PROJ_S] = s.tobytes()
        slab[base + Q3_PROJ_W2 + Q3_PROJ_W1 + Q3_PROJ_S:base + Q3_PROJ_BYTES] = b.tobytes()

        mat = dequant_q3_proj(bytes(slab[base:base + Q3_PROJ_BYTES]), M, K)
        for r, k in [(0, 0), (0, 1), (0, 63), (0, 64), (1, 129), (17, 255), (M - 1, K - 1)]:
            ref = scalar_unpack_q3_one(bytes(slab[base:base + Q3_PROJ_BYTES]), M, K, r, k)
            got = float(mat[r, k])
            if abs(got - ref) > 1e-7:
                raise AssertionError(f"Mismatch K={K} r={r} k={k}: got={got} ref={ref}")

    score = expert_gsp_score(bytes(slab))
    assert math.isfinite(score) and score > 0.0, f"Bad GSP score: {score}"

    gsp = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float32)
    rcr = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float32)
    gsp[0, 0] = score
    gsp[0] /= float(np.mean(gsp[0]))
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "qwen4_ace.bin"
        write_ace_bin(out_p, gsp, rcr, flags=0)
        assert out_p.stat().st_size == ACE_HDR_BYTES + N_LAYERS * N_EXPERTS * 8
        g2, r2, fl = read_ace_bin(out_p)
        assert fl == 0 and np.allclose(gsp, g2) and np.allclose(rcr, r2)

    print(f"gen_ace_table.py SELF-TEST: PASS (size={ACE_HDR_BYTES + N_LAYERS * N_EXPERTS * 8} B, gsp_sample={score:.4f})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 80 KiB ACE table from qwen4_experts_q3.bin")
    ap.add_argument("--experts", type=Path, help="Path to qwen4_experts_q3.bin (Q4Q3G641)")
    ap.add_argument("--dense", type=Path, default=None, help="Optional qwen4_dense_q4.bin for RCR router norms")
    ap.add_argument("--out", type=Path, default=Path("packed/qwen4_ace.bin"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.experts or not args.experts.exists():
        ap.error("--experts must point to an existing Q4Q3G641 file (or use --self-test)")

    gsp = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    with open(args.experts, "rb") as f:
        hdr = f.read(Q3_HDR_BYTES)
        magic, ver, nl, ne, slab_sz, proj_sz, gs = struct.unpack_from("<8sIIIIII", hdr, 0)
        if magic != Q3_MAGIC or ver != 1 or nl != N_LAYERS or ne != N_EXPERTS or slab_sz != Q3_SLAB_BYTES:
            raise ValueError(f"Unexpected Q3 header: {magic!r} v={ver} {nl}x{ne} slab={slab_sz}")
        for l in range(N_LAYERS):
            for e in range(N_EXPERTS):
                slab = f.read(Q3_SLAB_BYTES)
                if len(slab) != Q3_SLAB_BYTES:
                    raise EOFError(f"Short read at l={l} e={e}")
                gsp[l, e] = expert_gsp_score(slab)
            mean_g = float(np.mean(gsp[l]))
            if mean_g > 1e-8:
                gsp[l] /= mean_g
            print(f"[ACE] layer {l:2d}/{N_LAYERS} done (min={gsp[l].min():.3f} max={gsp[l].max():.3f})", flush=True)

    rcr = None
    flags = 0
    if args.dense:
        rcr = load_dense_rcr(args.dense, N_LAYERS, N_EXPERTS)
        if rcr is not None:
            flags |= 1
            print(f"[ACE] Loaded RCR router norms from {args.dense}")
    if rcr is None:
        rcr = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float32)

    write_ace_bin(args.out, gsp, rcr, flags=flags)
    print(f"[ACE] Wrote {args.out} ({os.path.getsize(args.out)} bytes, flags=0x{flags:x})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
