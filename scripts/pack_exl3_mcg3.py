#!/usr/bin/env python3
"""Streaming shard-by-shard repacker for 0xSero/Qwen4-35B-A3B-EXL3-MCG3.

Target layout (Rev 4.0 Profile A-3b):
  - Header (4,096 B):
      struct.pack("<8sIIIIIII", b"Q4EXL301", 1, 40, 256, 3, 0xCBAC1FED, 1196032, 398336)
  - 40 layers x 256 experts = 10,240 experts
  - Per-expert slab (1,196,032 B = 292 * 4096 B, exact O_DIRECT 4 KiB alignment):
      gate_proj (398,336 B): trellis [128,32,48] int16 (393,216 B) + suh [2048] fp16 (4,096 B) + svh [512] fp16 (1,024 B)
      up_proj   (398,336 B): trellis [128,32,48] int16 (393,216 B) + suh [2048] fp16 (4,096 B) + svh [512] fp16 (1,024 B)
      down_proj (398,336 B): trellis [32,128,48] int16 (393,216 B) + suh [512]  fp16 (1,024 B) + svh [2048] fp16 (4,096 B)
      pad       (1,024 B zeros)
  - Total packed file: 4096 + 10240 * 1196032 = 12,247,371,776 B (~11.41 GiB)

Usage:
    python scripts/pack_exl3_mcg3.py --pack-hf-stream --out packed/qwen4_experts_exl3.bin \
        --shard-dir packed/exl3_tmp --shards 1 --dump-ref-l0e0 tests/exl3_ref_l0_e0
    python scripts/pack_exl3_mcg3.py --pack-hf-stream --out packed/qwen4_experts_exl3.bin \
        --shard-dir packed/exl3_tmp --shards 2,3,4,5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

MAGIC = b"Q4EXL301"
MCG_MULT = 0xCBAC1FED
N_LAYERS = 40
N_EXPERTS = 256
TOTAL_EXPERTS = N_LAYERS * N_EXPERTS
HDR_BYTES = 4096
EXL3_PROJ_BYTES = 393216 + 4096 + 1024  # 398,336 B
EXL3_SLAB_BYTES = 1196032               # 292 * 4096 B (exact O_DIRECT aligned)
TOTAL_FILE_BYTES = HDR_BYTES + TOTAL_EXPERTS * EXL3_SLAB_BYTES
HF_BASE = "https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3/resolve/main/"

RE_EXP = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mcg)$"
)

# ---------------- Exact ExLlamaV3 MCG3 Reference Decoder ----------------

def _build_sylvester_128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


H128 = _build_sylvester_128()


def _mcg_lut_f32() -> np.ndarray:
    s = np.arange(65536, dtype=np.uint32)
    x = (s * np.uint32(MCG_MULT)) & np.uint32(0xFFFFFFFF)
    x = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (x & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((x >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    return (lo + hi).astype(np.float32)


def _dq_tile_16x16_indices(packed_u32: np.ndarray) -> np.ndarray:
    """Extract 256 16-bit trellis state indices for one 16x16 tile (K=3, words=24) in row-major order.

    Exact match to exllamav3 exl3_dq.cuh::dq8<3, 1, 4> + reconstruct.cu::reconstruct_tile.
    packed_u32 shape: (..., 24) uint32 (equivalent to 48 uint16).
    Returns shape: (..., 16, 16) uint16.
    """
    words = 24
    bits = 3
    lead_shape = packed_u32.shape[:-1]
    out = np.empty(lead_shape + (16, 16), dtype=np.uint16)
    lut_mask = np.uint32(0xFFFF)

    for lane_id in range(32):
        t_offset = lane_id << 3
        b1 = (t_offset + 257) * bits
        b0 = b1 - 16
        b2 = b1 + bits * 7
        i0 = (b0 >> 5) % words
        i2 = ((b2 - 1) >> 5) % words
        s2 = (-b2) & 31
        a = packed_u32[..., i0].astype(np.uint64)
        b = packed_u32[..., i2].astype(np.uint64)
        merged = (a << np.uint64(32)) | b
        w = []
        for idx in range(8):
            sh = s2 + bits * (7 - idx)
            val = ((merged >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16)
            w.append(val)
        # Map lane_id, (frag_i, half_pos) to exact row-major (r, c) per reconstruct_tile:
        #   n0 = shfl_down_sync(frag[0][0], 4) pairs lane L (L&4==0) with lane L+4.
        #   In reconstruct_tile:
        #     r0 = (L&3)*2, r1 = r0+1, r2 = r0+8, r3 = r0+9
        #     c0 = L>>3,    c1 = c0+4
        #     m0=(L.w0, L4.w0), m1=(L.w1, L4.w1), m2=(L.w2, L4.w2), m3=(L.w3, L4.w3)
        #     m4=(L.w4, L4.w4), m5=(L.w5, L4.w5), m6=(L.w6, L4.w6), m7=(L.w7, L4.w7)
        #   Wait: each half2 pair sits in row r and columns (2*c, 2*c+1) because tile is half2[16][8][8] -> half[16][8][16]!
        base_r = (lane_id & 3) << 1
        c_grp = lane_id >> 3
        col = (c_grp << 1) + (1 if (lane_id & 4) else 0)
        # frag[0][0] -> (w0, w1), frag[0][1] -> (w2, w3), frag[1][0] -> (w4, w5), frag[1][1] -> (w6, w7)
        out[..., base_r + 0, col + 0] = w[0]
        out[..., base_r + 1, col + 0] = w[1]
        out[..., base_r + 8, col + 0] = w[2]
        out[..., base_r + 9, col + 0] = w[3]
        out[..., base_r + 0, col + 8] = w[4]
        out[..., base_r + 1, col + 8] = w[5]
        out[..., base_r + 8, col + 8] = w[6]
        out[..., base_r + 9, col + 8] = w[7]
    return out


def dequant_exl3_proj(proj_blob: bytes, K: int, N: int, lut: np.ndarray | None = None) -> np.ndarray:
    """Reconstruct exact FP32 weight matrix W[K, N] matching LinearEXL3.get_weight_tensor()."""
    if lut is None:
        lut = _mcg_lut_f32()
    tk = K // 16
    tn = N // 16
    t_bytes = tk * tn * 48 * 2
    trellis_u32 = np.frombuffer(proj_blob[:t_bytes], dtype=np.uint32).reshape(tk, tn, 24)
    suh = np.frombuffer(proj_blob[t_bytes : t_bytes + K * 2], dtype=np.float16).astype(np.float32)
    svh = np.frombuffer(proj_blob[t_bytes + K * 2 : t_bytes + (K + N) * 2], dtype=np.float16).astype(np.float32)

    idx = _dq_tile_16x16_indices(trellis_u32)  # [tk, tn, 16, 16]
    w = lut[idx].transpose(0, 2, 1, 3).reshape(K, N)
    # Match LinearEXL3.get_weight_tensor():
    #   w = preapply_had_l_(w, 128); w *= suh[:, None]; w = preapply_had_r_(w, 128); w *= svh[None, :]
    w = (H128 @ w.reshape(K // 128, 128, N)).reshape(K, N)
    w *= suh[:, None]
    w = (w.reshape(K, N // 128, 128) @ H128).reshape(K, N)
    w *= svh[None, :]
    return w


def dequant_q4_g64_proj(q4_blob: bytes, K: int, N: int) -> np.ndarray:
    """Dequantize one Q4_g64 projection (W[N, K/2] + S[N, K/64] bf16 + B[N, K/64] bf16) -> [K, N]."""
    w_sz = N * (K // 2)
    s_sz = N * (K // 64) * 2
    w_u8 = np.frombuffer(q4_blob[:w_sz], dtype=np.uint8).reshape(N, K // 64, 32)
    lo = (w_u8 & 0x0F).astype(np.float32)
    hi = (w_u8 >> 4).astype(np.float32)
    # qwen4 Q4_g64 packs uint32 words: lower nibble = even? Let's match exact unpack (lo0..lo31 then hi0..hi31)
    q = np.empty((N, K // 64, 64), dtype=np.float32)
    q[..., :32] = lo
    q[..., 32:] = hi
    s = (np.frombuffer(q4_blob[w_sz : w_sz + s_sz], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, K // 64, 1)
    b = (np.frombuffer(q4_blob[w_sz + s_sz : w_sz + 2 * s_sz], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, K // 64, 1)
    w_nk = (q * s + b).reshape(N, K)
    return w_nk.T  # [K, N]


def dequant_q4_g64_proj_interleaved(q4_blob: bytes, K: int, N: int) -> np.ndarray:
    """Alternate Q4_g64 nibble unpack check: even/odd interleaved (low nibble = elem 2i, high = 2i+1)."""
    w_sz = N * (K // 2)
    s_sz = N * (K // 64) * 2
    w_u8 = np.frombuffer(q4_blob[:w_sz], dtype=np.uint8).reshape(N, K // 64, 32)
    q = np.empty((N, K // 64, 64), dtype=np.float32)
    q[..., 0::2] = (w_u8 & 0x0F).astype(np.float32)
    q[..., 1::2] = (w_u8 >> 4).astype(np.float32)
    s = (np.frombuffer(q4_blob[w_sz : w_sz + s_sz], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, K // 64, 1)
    b = (np.frombuffer(q4_blob[w_sz + s_sz : w_sz + 2 * s_sz], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, K // 64, 1)
    return (q * s + b).reshape(N, K).T


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


# ---------------- Streaming Safetensors Reader & Packer ----------------

def read_safetensors_header(fp: Path) -> tuple[int, dict]:
    with open(fp, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def download_shard(shard_idx: int, shard_dir: Path) -> Path:
    fname = f"model-{shard_idx:05d}-of-00005.safetensors"
    dst = shard_dir / fname
    url = HF_BASE + fname
    shard_dir.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000_000:
        print(f"[DL] Using existing {dst} ({dst.stat().st_size / 1e9:.3f} GB)", flush=True)
        return dst
    print(f"[DL] Downloading {fname}...", flush=True)
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "hexagon-qwen4-packer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_log = t0
        while True:
            buf = resp.read(8 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            now = time.perf_counter()
            if now - last_log >= 5.0 or (total and done == total):
                pct = (100.0 * done / total) if total else 0.0
                mbps = (done / (1024 * 1024)) / max(now - t0, 1e-6)
                print(f"  {fname}: {done/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%) @ {mbps:.1f} MB/s", flush=True)
                last_log = now
    print(f"[DL] Finished {fname} in {time.perf_counter()-t0:.1f}s", flush=True)
    return dst


def ensure_output_file(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        hdr = struct.pack("<8sIIIIIII", MAGIC, 1, N_LAYERS, N_EXPERTS, 3, MCG_MULT, EXL3_SLAB_BYTES, EXL3_PROJ_BYTES)
        with open(out_path, "wb") as f:
            f.write(hdr)
            f.write(b"\x00" * (HDR_BYTES - len(hdr)))
            f.seek(TOTAL_FILE_BYTES - 1)
            f.write(b"\x00")
        print(f"[PACK] Pre-allocated {out_path} ({TOTAL_FILE_BYTES / (1024**3):.2f} GiB)", flush=True)


def pack_hf_stream(out_path: Path, shard_dir: Path, shards: list[int], dump_ref_dir: Path | None, keep_shards: bool) -> int:
    ensure_output_file(out_path)
    stage_dir = shard_dir / "partial"
    stage_dir.mkdir(parents=True, exist_ok=True)
    packed_count = 0
    mcg_checked = 0

    with open(out_path, "r+b") as out_f:
        for sidx in shards:
            sf_path = download_shard(sidx, shard_dir)
            base_off, hdr = read_safetensors_header(sf_path)
            t0 = time.perf_counter()
            grouped: dict[tuple[int, int, str], dict[str, tuple[int, int]]] = {}
            with open(sf_path, "rb") as sf:
                for name, info in hdr.items():
                    if name == "__metadata__":
                        continue
                    m = RE_EXP.match(name)
                    if not m:
                        continue
                    l_idx, e_idx, proj, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                    if l_idx >= N_LAYERS or e_idx >= N_EXPERTS:
                        continue
                    off0, off1 = info["data_offsets"]
                    if kind == "mcg":
                        sf.seek(base_off + off0)
                        val = struct.unpack("<I", sf.read(4))[0]
                        if val != MCG_MULT:
                            raise ValueError(f"Bad mcg marker for {name}: 0x{val:08X} != 0x{MCG_MULT:08X}")
                        mcg_checked += 1
                        continue
                    grouped.setdefault((l_idx, e_idx, proj), {})[kind] = (off0, off1)

                # Stage any partial projections and write complete (layer, expert) slabs
                by_exp: dict[tuple[int, int], dict[str, bytes]] = {}
                for (l_idx, e_idx, proj), kinds in grouped.items():
                    p_dir = stage_dir / f"l{l_idx}_e{e_idx}_{proj}"
                    if set(kinds.keys()) == {"trellis", "suh", "svh"} and not p_dir.exists():
                        sf.seek(base_off + kinds["trellis"][0]); bt = sf.read(kinds["trellis"][1] - kinds["trellis"][0])
                        sf.seek(base_off + kinds["suh"][0]);     bs = sf.read(kinds["suh"][1] - kinds["suh"][0])
                        sf.seek(base_off + kinds["svh"][0]);     bv = sf.read(kinds["svh"][1] - kinds["svh"][0])
                        blob = bt + bs + bv
                        assert len(blob) == EXL3_PROJ_BYTES, f"Bad proj len {len(blob)}"
                        by_exp.setdefault((l_idx, e_idx), {})[proj] = blob
                    else:
                        p_dir.mkdir(parents=True, exist_ok=True)
                        for k, (off0, off1) in kinds.items():
                            sf.seek(base_off + off0)
                            (p_dir / f"{k}.bin").write_bytes(sf.read(off1 - off0))
                        if all((p_dir / f"{k}.bin").exists() for k in ("trellis", "suh", "svh")):
                            blob = (p_dir / "trellis.bin").read_bytes() + (p_dir / "suh.bin").read_bytes() + (p_dir / "svh.bin").read_bytes()
                            assert len(blob) == EXL3_PROJ_BYTES
                            by_exp.setdefault((l_idx, e_idx), {})[proj] = blob
                            for k in ("trellis", "suh", "svh"):
                                (p_dir / f"{k}.bin").unlink()
                            p_dir.rmdir()

            # Check if any staged complete projections complete an expert
            exp_stage = stage_dir / "complete_projs"
            exp_stage.mkdir(parents=True, exist_ok=True)
            for (l_idx, e_idx), projs in sorted(by_exp.items()):
                if set(projs.keys()) == {"gate_proj", "up_proj", "down_proj"}:
                    slab = projs["gate_proj"] + projs["up_proj"] + projs["down_proj"] + b"\x00" * (EXL3_SLAB_BYTES - 3 * EXL3_PROJ_BYTES)
                    assert len(slab) == EXL3_SLAB_BYTES
                    out_f.seek(HDR_BYTES + (l_idx * N_EXPERTS + e_idx) * EXL3_SLAB_BYTES)
                    out_f.write(slab)
                    packed_count += 1
                    if dump_ref_dir and l_idx == 0 and e_idx == 0:
                        dump_ref_l0_e0(slab, dump_ref_dir)
                else:
                    for pj, blob in projs.items():
                        (exp_stage / f"l{l_idx}_e{e_idx}_{pj}.bin").write_bytes(blob)

            # Sweep exp_stage for completed experts across shard boundaries
            ready_keys = set()
            for fn in exp_stage.glob("*.bin"):
                parts = fn.stem.split("_")
                l_idx = int(parts[0][1:])
                e_idx = int(parts[1][1:])
                ready_keys.add((l_idx, e_idx))
            for (l_idx, e_idx) in sorted(ready_keys):
                paths = [exp_stage / f"l{l_idx}_e{e_idx}_{pj}.bin" for pj in ("gate_proj", "up_proj", "down_proj")]
                if all(p.exists() for p in paths):
                    slab = paths[0].read_bytes() + paths[1].read_bytes() + paths[2].read_bytes() + b"\x00" * (EXL3_SLAB_BYTES - 3 * EXL3_PROJ_BYTES)
                    out_f.seek(HDR_BYTES + (l_idx * N_EXPERTS + e_idx) * EXL3_SLAB_BYTES)
                    out_f.write(slab)
                    for p in paths:
                        p.unlink()
                    packed_count += 1
                    if dump_ref_dir and l_idx == 0 and e_idx == 0:
                        dump_ref_l0_e0(slab, dump_ref_dir)

            out_f.flush()
            print(f"[PACK] Shard {sidx}: packed_total={packed_count}, mcg_checked={mcg_checked} in {time.perf_counter()-t0:.1f}s", flush=True)
            if not keep_shards:
                sf_path.unlink(missing_ok=True)
                print(f"[PACK] Deleted temp shard {sf_path.name}", flush=True)

    rem_partial = list(stage_dir.rglob("*.bin"))
    print(f"[DONE] Packed {packed_count} experts (mcg_checked={mcg_checked}, remaining_partial_files={len(rem_partial)}) -> {out_path}", flush=True)
    return 0


def dump_ref_l0_e0(slab: bytes, ref_dir: Path) -> None:
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "expert_l0_e0.bin").write_bytes(slab)
    lut = _mcg_lut_f32()
    wg = dequant_exl3_proj(slab[0 * EXL3_PROJ_BYTES : 1 * EXL3_PROJ_BYTES], 2048, 512, lut)
    wu = dequant_exl3_proj(slab[1 * EXL3_PROJ_BYTES : 2 * EXL3_PROJ_BYTES], 2048, 512, lut)
    wd = dequant_exl3_proj(slab[2 * EXL3_PROJ_BYTES : 3 * EXL3_PROJ_BYTES], 512, 2048, lut)

    rng = np.random.default_rng(12345)
    x_in = rng.normal(0.0, 0.5, size=(6, 2048)).astype(np.float32)
    h = silu(x_in @ wg) * (x_in @ wu)
    y_ref = (h @ wd).astype(np.float32)
    (ref_dir / "x_in.bin").write_bytes(x_in.tobytes())
    (ref_dir / "y_ref.bin").write_bytes(y_ref.tobytes())
    print(f"[REF] Wrote golden l0_e0 to {ref_dir} | y_ref norm={np.linalg.norm(y_ref[0]):.4f} max={np.abs(y_ref).max():.4f}", flush=True)

    q4_path = ref_dir / "q4_l0_e0.bin"
    if q4_path.exists() and q4_path.stat().st_size == 1769472:
        q4 = q4_path.read_bytes()
        for label, fn in [("half-split", dequant_q4_g64_proj), ("interleaved", dequant_q4_g64_proj_interleaved)]:
            cg = float(np.dot(wg.ravel(), fn(q4[0:589824], 2048, 512).ravel()) / (np.linalg.norm(wg) * np.linalg.norm(fn(q4[0:589824], 2048, 512))))
            cu = float(np.dot(wu.ravel(), fn(q4[589824:1179648], 2048, 512).ravel()) / (np.linalg.norm(wu) * np.linalg.norm(fn(q4[589824:1179648], 2048, 512))))
            cd = float(np.dot(wd.ravel(), fn(q4[1179648:1769472], 512, 2048).ravel()) / (np.linalg.norm(wd) * np.linalg.norm(fn(q4[1179648:1769472], 512, 2048))))
            print(f"[PARITY vs Q4 l0_e0 ({label})] gate={cg:.5f}  up={cu:.5f}  down={cd:.5f}", flush=True)


def inspect_dir(src_dir: Path) -> int:
    files = sorted(glob.glob(str(src_dir / "*.safetensors")))
    if not files:
        print(f"No .safetensors found in {src_dir}")
        return 1
    for fp in files:
        _, hdr = read_safetensors_header(Path(fp))
        print(f"=== {Path(fp).name} ({len(hdr) - 1} tensors) ===")
        for name in sorted(k for k in hdr if k != "__metadata__")[:30]:
            info = hdr[name]
            print(f"  {name:65s} {info['dtype']:6s} {info['shape']}")
    return 0


def synthetic_test(out_path: Path) -> int:
    rng = np.random.default_rng(33)
    n_test_experts = 2
    tile_words = 128
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        hdr = struct.pack("<8sIIIIIII", MAGIC, 1, 1, n_test_experts, 3, MCG_MULT, 4096, tile_words * 2)
        f.write(hdr)
        f.write(b"\x00" * (4096 - len(hdr)))
        for _ in range(n_test_experts):
            trellis = rng.integers(0, 65536, size=(tile_words,), dtype=np.uint16).tobytes()
            suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(128,)).tobytes()
            svh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(128,)).tobytes()
            blob = trellis + suh + svh
            f.write(blob + b"\x00" * (4096 - len(blob)))
    print(f"[OK] pack_exl3_mcg3 synthetic -> {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Streaming EXL3-MCG3 expert repacker.")
    ap.add_argument("--inspect", default=None)
    ap.add_argument("--synthetic-test", default=None)
    ap.add_argument("--pack-hf-stream", action="store_true")
    ap.add_argument("--out", default="hexagon-qwen4-s25/packed/qwen4_experts_exl3.bin")
    ap.add_argument("--shard-dir", default="hexagon-qwen4-s25/packed/exl3_tmp")
    ap.add_argument("--shards", default="all", help="Comma-separated shard indices 1..5 or 'all'")
    ap.add_argument("--dump-ref-l0e0", default=None)
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()
    if args.synthetic_test:
        return synthetic_test(Path(args.synthetic_test))
    if args.inspect:
        return inspect_dir(Path(args.inspect))
    if args.pack_hf_stream:
        shards = [1, 2, 3, 4, 5] if args.shards == "all" else [int(x) for x in args.shards.split(",")]
        return pack_hf_stream(
            Path(args.out),
            Path(args.shard_dir),
            shards,
            Path(args.dump_ref_l0e0) if args.dump_ref_l0e0 else None,
            args.keep_shards,
        )
    ap.error("Specify --pack-hf-stream, --inspect, or --synthetic-test")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
