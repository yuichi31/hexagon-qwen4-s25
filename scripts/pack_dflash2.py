#!/usr/bin/env python3
"""Pack RadixArk/Qwen4-35B-A3B-Dflash2 (81 BF16 tensors, 790.32 MB) into Q4DFL201 binary.

Quantization policy (targets ~236 MB, under Rev 4.0's 263 MiB budget):
  - W4_g64 affine (4-bit + BF16 scale/bias per 64 weights):
      layers.*.self_attn.{q,k,v,o}_proj.weight
      layers.*.mlp.{gate,up,down}_proj.weight
      candidate_selector.{predecessor,successor}_codebook
  - Q8_g64 affine (8-bit + BF16 scale/bias per 64 weights):
      fc.weight
      layers.*.{attention_conv,mlp_conv}.kernel_projection.weight
      candidate_selector.hidden_projection.weight
  - BF16 preserved:
      hidden_norm.weight, norm.weight
      layers.*.{input_layernorm,post_attention_layernorm}.weight
      layers.*.self_attn.{q_norm,k_norm}.weight
      layers.*.{attention_conv,mlp_conv}.base_kernel

Usage:
    python scripts/pack_dflash2.py --inspect packed/dflash2_hf
    python scripts/pack_dflash2.py --src packed/dflash2_hf --out packed/qwen4_dflash2.bin
    python scripts/pack_dflash2.py --synthetic-test build/test_dflash2.bin
"""
from __future__ import annotations

import argparse
import glob
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"Q4DFL201"
ALIGN = 128


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even
    lsb = (u32 >> 16) & 1
    bf16 = ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)
    return bf16.tobytes()


def quantize_affine_g64(arr: np.ndarray, bits: int) -> tuple[bytes, bytes, bytes]:
    """Row-wise affine group quantization (group_size=64) matching qwen4-spec.md."""
    x = np.asarray(arr, dtype=np.float32)
    last = x.shape[-1]
    assert last % 64 == 0, f"Last dim {last} must be divisible by 64"
    g = x.reshape(-1, 64)
    qmax = float((1 << bits) - 1)
    vmin = g.min(axis=1, keepdims=True)
    vmax = g.max(axis=1, keepdims=True)
    diff = vmax - vmin
    scale = np.where(diff > 1e-12, diff / qmax, 1.0).astype(np.float32)
    bias = vmin.astype(np.float32)
    q = np.clip(np.round((g - bias) / scale), 0, qmax).astype(np.uint8)
    if bits == 4:
        # Interleaved low=even, high=odd matching qwen4_engine.c gemv_q4_g64
        lo = q[:, 0::2]
        hi = q[:, 1::2]
        w_bytes = (lo | (hi << 4)).astype(np.uint8).tobytes()
    elif bits == 8:
        w_bytes = q.tobytes()
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return w_bytes, f32_to_bf16_bytes(scale.reshape(-1)), f32_to_bf16_bytes(bias.reshape(-1))


def classify_tensor(name: str, shape: list[int]) -> str:
    """Return 'w4_g64', 'q8_g64', or 'bf16'."""
    low = name.lower()
    if len(shape) < 2 or shape[-1] % 64 != 0:
        return "bf16"
    if "norm" in low or "base_kernel" in low:
        return "bf16"
    if "fc.weight" in low or "kernel_projection" in low or "hidden_projection" in low:
        return "q8_g64"
    if any(k in low for k in (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "predecessor_codebook", "successor_codebook",
    )):
        return "w4_g64"
    return "q8_g64"


def write_container(out_path: Path, tensors: list[dict[str, Any]], payloads: list[bytes]) -> None:
    # Two-pass offset computation for exact 4096-aligned data_base
    hdr_json = json.dumps(tensors, separators=(",", ":")).encode("utf-8")
    data_base = align_up(16 + len(hdr_json) + 512, 4096)
    for t in tensors:
        t["offset"] += data_base
    hdr_json = json.dumps(tensors, separators=(",", ":")).encode("utf-8")
    assert 16 + len(hdr_json) <= data_base, f"Header overflow: {16 + len(hdr_json)} > {data_base}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hdr_json)))
        f.write(hdr_json)
        f.write(b"\x00" * (data_base - (16 + len(hdr_json))))
        pos = data_base
        for meta, raw in zip(tensors, payloads):
            if pos < meta["offset"]:
                f.write(b"\x00" * (meta["offset"] - pos))
                pos = meta["offset"]
            f.write(raw)
            pos += len(raw)
        end_pad = align_up(pos, ALIGN) - pos
        if end_pad:
            f.write(b"\x00" * end_pad)


def read_container_index(path: Path) -> list[dict[str, Any]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen).decode("utf-8"))


def inspect_safetensors(src_dir: Path) -> int:
    files = sorted(glob.glob(str(src_dir / "*.safetensors")))
    if not files:
        print(f"No .safetensors files found in {src_dir}")
        return 1
    total_bytes = 0
    for fp in files:
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        print(f"=== {Path(fp).name} ===")
        for name in sorted(k for k in hdr if k != "__metadata__"):
            info = hdr[name]
            off0, off1 = info["data_offsets"]
            sz = off1 - off0
            total_bytes += sz
            mode = classify_tensor(name, info["shape"])
            print(f"  {name:58s} {info['dtype']:6s} {str(info['shape']):18s} {mode:6s} {sz/1e6:7.2f} MB")
    print(f"Total BF16/raw size: {total_bytes/1e6:.2f} MB")
    return 0


def pack_safetensors(src_dir: Path, out_path: Path) -> int:
    t0 = time.monotonic()
    sf_path = src_dir / "model.safetensors"
    if not sf_path.exists():
        files = sorted(glob.glob(str(src_dir / "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"No safetensors in {src_dir}")
        sf_path = Path(files[0])

    entries: list[dict[str, Any]] = []
    payloads: list[bytes] = []
    cur = 0
    counts = {"w4_g64": 0, "q8_g64": 0, "bf16": 0}

    def add_blob(name: str, fmt: str, shape: list[int], data: bytes) -> None:
        nonlocal cur
        entries.append({"name": name, "fmt": fmt, "shape": shape, "offset": cur, "size": len(data)})
        payloads.append(data)
        cur = align_up(cur + len(data), ALIGN)

    with open(sf_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_start = 8 + hlen
        tensor_names = sorted(k for k in hdr if k != "__metadata__")
        for i, name in enumerate(tensor_names, 1):
            info = hdr[name]
            dtype = info["dtype"]
            shape = list(info["shape"])
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            mode = classify_tensor(name, shape)
            counts[mode] += 1

            base_name = name[:-7] if name.endswith(".weight") else name
            if mode == "bf16":
                if dtype == "BF16":
                    add_blob(name, "BF16", shape, raw)
                else:
                    raise ValueError(f"Unexpected dtype {dtype} for {name}")
            else:
                arr = bf16_bytes_to_f32(raw, shape)
                bits = 4 if mode == "w4_g64" else 8
                fmt = "Q4_G64" if bits == 4 else "Q8_G64"
                w, s, b = quantize_affine_g64(arr, bits)
                sb_shape = shape[:-1] + [shape[-1] // 64]
                add_blob(f"{base_name}.weight", fmt, shape, w)
                add_blob(f"{base_name}.scales", "BF16", sb_shape, s)
                add_blob(f"{base_name}.biases", "BF16", sb_shape, b)
            if i % 20 == 0 or i == len(tensor_names):
                print(f"  packed {i:2d}/{len(tensor_names)} tensors ({cur/1e6:.1f} MB)", flush=True)

    write_container(out_path, entries, payloads)
    idx = read_container_index(out_path)
    assert len(idx) == len(entries)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    dt = time.monotonic() - t0
    print(
        f"[OK] Packed {len(tensor_names)} source tensors -> {len(idx)} entries "
        f"(w4={counts['w4_g64']}, q8={counts['q8_g64']}, bf16={counts['bf16']}) "
        f"=> {out_path} ({sz_mb:.2f} MiB) in {dt:.1f}s"
    )
    return 0


def synthetic_test(out_path: Path) -> int:
    rng = np.random.default_rng(7)
    specs = [
        ("fc.weight", (64, 320)),
        ("hidden_norm.weight", (64,)),
        ("layers.0.self_attn.q_proj.weight", (64, 64)),
        ("layers.0.mlp.gate_proj.weight", (128, 64)),
        ("candidate_selector.successor_codebook", (256, 64)),
    ]
    entries: list[dict[str, Any]] = []
    payloads: list[bytes] = []
    cur = 0

    def add_blob(name: str, fmt: str, shape: list[int], data: bytes) -> None:
        nonlocal cur
        entries.append({"name": name, "fmt": fmt, "shape": shape, "offset": cur, "size": len(data)})
        payloads.append(data)
        cur = align_up(cur + len(data), ALIGN)

    for name, shape in specs:
        arr = rng.normal(0.0, 0.25, size=shape).astype(np.float32)
        mode = classify_tensor(name, list(shape))
        base_name = name[:-7] if name.endswith(".weight") else name
        if mode == "w4_g64":
            w, s, b = quantize_affine_g64(arr, 4)
            add_blob(f"{base_name}.weight", "Q4_G64", list(shape), w)
            add_blob(f"{base_name}.scales", "BF16", [shape[0], shape[1] // 64], s)
            add_blob(f"{base_name}.biases", "BF16", [shape[0], shape[1] // 64], b)
        elif mode == "q8_g64":
            w, s, b = quantize_affine_g64(arr, 8)
            add_blob(f"{base_name}.weight", "Q8_G64", list(shape), w)
            add_blob(f"{base_name}.scales", "BF16", [shape[0], shape[1] // 64], s)
            add_blob(f"{base_name}.biases", "BF16", [shape[0], shape[1] // 64], b)
        else:
            add_blob(name, "BF16", list(shape), f32_to_bf16_bytes(arr))

    write_container(out_path, entries, payloads)
    idx = read_container_index(out_path)
    assert len(idx) == len(entries)
    print(f"[OK] pack_dflash2 synthetic roundtrip: {len(idx)} entries -> {out_path} ({out_path.stat().st_size} B)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack DFlash2 BF16 safetensors into Q4DFL201 binary.")
    ap.add_argument("--inspect", default=None, help="Inspect safetensors tensor names/shapes in directory")
    ap.add_argument("--src", default=None, help="Source HF model directory")
    ap.add_argument("--out", default="packed/qwen4_dflash2.bin", help="Output .bin path")
    ap.add_argument("--synthetic-test", default=None, help="Run synthetic roundtrip pack to given output path")
    args = ap.parse_args()

    if args.synthetic_test:
        return synthetic_test(Path(args.synthetic_test))
    if args.inspect:
        return inspect_safetensors(Path(args.inspect))
    if not args.src:
        ap.error("Provide --inspect, --src, or --synthetic-test")
    return pack_safetensors(Path(args.src), Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
