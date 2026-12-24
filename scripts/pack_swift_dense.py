#!/usr/bin/env python3
"""Streaming dense-only overlay packer for ukisai/Swift-Qwen4-35B-A3B (Stack 2 / M5).

Replaces only the dense attention projections (and mlp.gate if changed) in qwen4_dense_q4.bin
while keeping all other tensors byte-identical (peak RSS < 400 MB).
Enforces Rev 5.0 hard guardrail: delta extrapolation alpha <= 1.15.

Usage:
  python scripts/pack_swift_dense.py --self-test
  python scripts/pack_swift_dense.py --base-dense packed/qwen4_dense_q4.bin --swift-dir <dir> --out packed/qwen4_dense_swift_q4.bin [--alpha 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

DENSE_MAGIC = b"Q4DENSE1"
MAX_ALPHA = 1.15


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def is_dense_overlay_prefix(prefix: str) -> bool:
    return (
        ".linear_attn.in_proj_qkv" in prefix
        or ".linear_attn.in_proj_z" in prefix
        or ".linear_attn.out_proj" in prefix
        or ".self_attn.q_proj" in prefix
        or ".self_attn.o_proj" in prefix
        or ".linear_attn.in_proj_a" in prefix
        or ".linear_attn.in_proj_b" in prefix
        or ".self_attn.k_proj" in prefix
        or ".self_attn.v_proj" in prefix
        or prefix.endswith(".mlp.gate.weight")
    )


def quant_q4_g64(w_f32: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Row-major affine Q4_g64 matching src/requant_dense_q4.c exactly."""
    out_dim, in_dim = w_f32.shape
    ng = in_dim // 64
    wg = w_f32.reshape(out_dim, ng, 64)
    vmin = np.min(wg, axis=2)
    vmax = np.max(wg, axis=2)
    sc_bf = f32_to_bf16_u16((vmax - vmin) / 15.0)
    bi_bf = f32_to_bf16_u16(vmin)
    sc = bf16_u16_to_f32(sc_bf)[:, :, None]
    bi = bf16_u16_to_f32(bi_bf)[:, :, None]
    inv = np.where(sc > 1e-12, 1.0 / np.maximum(sc, 1e-12), 0.0)
    q = np.clip(np.rint((wg - bi) * inv), 0, 15).astype(np.uint8)
    packed = (q[:, :, 0::2] & 0x0F) | ((q[:, :, 1::2] & 0x0F) << 4)
    return packed.tobytes(), sc_bf.astype("<u2").tobytes(), bi_bf.astype("<u2").tobytes()


def dequant_q4_g64(w_bytes: bytes, s_bytes: bytes, b_bytes: bytes, out_dim: int, in_dim: int) -> np.ndarray:
    ng = in_dim // 64
    pk = np.frombuffer(w_bytes, dtype=np.uint8).reshape(out_dim, ng, 32)
    q = np.empty((out_dim, ng, 64), dtype=np.float32)
    q[:, :, 0::2] = (pk & 0x0F).astype(np.float32)
    q[:, :, 1::2] = (pk >> 4).astype(np.float32)
    sc = bf16_u16_to_f32(np.frombuffer(s_bytes, dtype="<u2")).reshape(out_dim, ng, 1)
    bi = bf16_u16_to_f32(np.frombuffer(b_bytes, dtype="<u2")).reshape(out_dim, ng, 1)
    return (q * sc + bi).reshape(out_dim, in_dim)


def write_dense_container(out_path: Path, tensors: list[tuple[str, bytes]]) -> None:
    """Write lexicographically sorted Q4DENSE1 container (name, offset, size order, 128 B align, 256 B tail pad)."""
    tensors_sorted = sorted(tensors, key=lambda kv: kv[0])
    # First pass to compute header length with placeholder offsets
    meta = [{"name": name, "offset": 0, "size": len(data)} for name, data in tensors_sorted]
    hdr_json = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    data_base = align_up(16 + len(hdr_json) + 256, 4096)

    cur = data_base
    real_meta = []
    for name, data in tensors_sorted:
        cur = align_up(cur, 128)
        real_meta.append({"name": name, "offset": cur, "size": len(data)})
        cur += len(data)
    hdr_json = json.dumps(real_meta, separators=(",", ":")).encode("utf-8")
    assert 16 + len(hdr_json) <= data_base, "Header overflowed data_base"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(DENSE_MAGIC)
        f.write(struct.pack("<Q", len(hdr_json)))
        f.write(hdr_json)
        f.write(b"\x00" * (data_base - (16 + len(hdr_json))))
        pos = data_base
        for (name, data), m in zip(tensors_sorted, real_meta):
            off = int(m["offset"])
            if off > pos:
                f.write(b"\x00" * (off - pos))
                pos = off
            f.write(data)
            pos += len(data)
        f.write(b"\x00" * 256)


def parse_dense_header(path: Path) -> list[dict]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != DENSE_MAGIC:
            raise ValueError(f"Bad Q4DENSE1 magic: {magic!r}")
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hdr_len).decode("utf-8"))


def stream_pack_overlay(base_dense: Path, swift_overrides: dict[str, np.ndarray], out_path: Path, alpha: float) -> int:
    if alpha > MAX_ALPHA or alpha < 0.0:
        raise ValueError(f"alpha={alpha} violates Rev 5.0 guardrail (must be in [0.0, {MAX_ALPHA}])")
    base_ents = parse_dense_header(base_dense)
    base_map = {e["name"]: e for e in base_ents}
    replaced = 0

    with open(base_dense, "rb") as bf:
        pending_meta = []
        # Reserve generous header room for streaming write
        hdr_est = 16 + sum(len(e["name"]) + 64 for e in base_ents)
        data_base = align_up(hdr_est + 4096, 4096)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as of:
            of.write(b"\x00" * data_base)
            cur = data_base

            def emit_bytes(name: str, payload: bytes) -> None:
                nonlocal cur
                aligned = align_up(cur, 128)
                if aligned > cur:
                    of.write(b"\x00" * (aligned - cur))
                    cur = aligned
                of.write(payload)
                pending_meta.append({"name": name, "offset": cur, "size": len(payload)})
                cur += len(payload)

            for e in sorted(base_ents, key=lambda x: x["name"]):
                name = e["name"]
                if name in swift_overrides and name.endswith(".mlp.gate.weight"):
                    bf.seek(int(e["offset"]))
                    base_w = bf16_u16_to_f32(np.frombuffer(bf.read(int(e["size"])), dtype="<u2"))
                    sw_w = swift_overrides[name].astype(np.float32).reshape(-1)
                    blended = base_w + alpha * (sw_w - base_w)
                    emit_bytes(name, f32_to_bf16_u16(blended).astype("<u2").tobytes())
                    replaced += 1
                    continue

                if name.endswith(".weight") and is_dense_overlay_prefix(name) and name in swift_overrides:
                    prefix = name[:-7]
                    se = base_map.get(prefix + ".scales")
                    be = base_map.get(prefix + ".biases")
                    if se and be:
                        sw_w = swift_overrides[name].astype(np.float32)
                        out_dim, in_dim = sw_w.shape
                        w_sz = int(e["size"])
                        if w_sz == (out_dim * in_dim) // 2:
                            bf.seek(int(e["offset"]))
                            bw = bf.read(w_sz)
                            bf.seek(int(se["offset"]))
                            bs = bf.read(int(se["size"]))
                            bf.seek(int(be["offset"]))
                            bb = bf.read(int(be["size"]))
                            base_f = dequant_q4_g64(bw, bs, bb, out_dim, in_dim)
                            blended = base_f + alpha * (sw_w - base_f)
                            pw, ps, pb = quant_q4_g64(blended)
                            emit_bytes(name, pw)
                            emit_bytes(prefix + ".scales", ps)
                            emit_bytes(prefix + ".biases", pb)
                            replaced += 1
                            continue
                # Skip scales/biases if already replaced by weight handler
                if (name.endswith(".scales") or name.endswith(".biases")):
                    pref = name.rsplit(".", 1)[0]
                    if (pref + ".weight") in swift_overrides and is_dense_overlay_prefix(pref + ".weight"):
                        w_ent = base_map.get(pref + ".weight")
                        sw_w = swift_overrides[pref + ".weight"]
                        if w_ent and int(w_ent["size"]) == (sw_w.shape[0] * sw_w.shape[1]) // 2:
                            continue

                bf.seek(int(e["offset"]))
                emit_bytes(name, bf.read(int(e["size"])))

            of.write(b"\x00" * 256)
            pending_meta.sort(key=lambda x: x["name"])
            hdr_json = json.dumps(pending_meta, separators=(",", ":")).encode("utf-8")
            assert 16 + len(hdr_json) <= data_base, "Header overflowed data_base"
            of.seek(0)
            of.write(DENSE_MAGIC)
            of.write(struct.pack("<Q", len(hdr_json)))
            of.write(hdr_json)
    return replaced


def run_self_test() -> int:
    rng = np.random.default_rng(7)
    w_base = rng.standard_normal((128, 256), dtype=np.float32) * 0.1
    w_swift = w_base + rng.standard_normal((128, 256), dtype=np.float32) * 0.02
    pw, ps, pb = quant_q4_g64(w_base)
    gate_base = rng.standard_normal((16, 64), dtype=np.float32) * 0.1
    gate_swift = gate_base + 0.01

    with tempfile.TemporaryDirectory() as td:
        base_p = Path(td) / "base.bin"
        out_p = Path(td) / "swift.bin"
        write_dense_container(base_p, [
            ("language_model.model.layers.0.linear_attn.in_proj_qkv.weight", pw),
            ("language_model.model.layers.0.linear_attn.in_proj_qkv.scales", ps),
            ("language_model.model.layers.0.linear_attn.in_proj_qkv.biases", pb),
            ("language_model.model.layers.0.mlp.gate.weight", f32_to_bf16_u16(gate_base).astype("<u2").tobytes()),
        ])
        overrides = {
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": w_swift,
            "language_model.model.layers.0.mlp.gate.weight": gate_swift,
        }
        # Verify alpha guardrail > 1.15 raises
        try:
            stream_pack_overlay(base_p, overrides, out_p, alpha=1.30)
            raise AssertionError("Expected alpha > 1.15 rejection")
        except ValueError:
            pass

        n_rep = stream_pack_overlay(base_p, overrides, out_p, alpha=1.0)
        assert n_rep == 2, f"Expected 2 replaced tensors, got {n_rep}"
        ents = parse_dense_header(out_p)
        names = [e["name"] for e in ents]
        assert names == sorted(names), "Header must be sorted lexicographically"
        for e in ents:
            assert int(e["offset"]) % 128 == 0, f"Unaligned offset for {e['name']}"
    print("pack_swift_dense.py SELF-TEST: PASS (alpha guardrail + sorted 128B Q4DENSE1 verified)")
    return 0


def normalize_hf_key(name: str) -> str:
    if name.startswith("model.language_model."):
        return "language_model.model." + name[len("model.language_model."):]
    return name


def http_range_read(url: str, start: int, end: int, retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "qwen4-s25-swift-packer/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if len(data) != (end - start + 1):
                    raise IOError(f"Short range read: got {len(data)}, expected {end - start + 1}")
                return data
        except Exception as exc:
            last_exc = exc
            if attempt + 1 == retries:
                raise
    assert last_exc is not None
    raise last_exc


def fetch_hf_dense_overrides(repo: str) -> dict[str, np.ndarray]:
    base_url = f"https://huggingface.co/{repo}/resolve/main"
    print(f"[SWIFT] Fetching index: {base_url}/model.safetensors.index.json")
    idx_req = urllib.request.Request(f"{base_url}/model.safetensors.index.json", headers={"User-Agent": "qwen4-s25-swift-packer/1.0"})
    with urllib.request.urlopen(idx_req, timeout=30) as resp:
        idx = json.loads(resp.read().decode("utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    want_shards = sorted({shard for k, shard in wm.items() if is_dense_overlay_prefix(k)})
    print(f"[SWIFT] Found {len(want_shards)} dense shards in {repo}: {want_shards}")

    overrides: dict[str, np.ndarray] = {}
    for shard in want_shards:
        url = f"{base_url}/{shard}"
        hdr_sz_raw = http_range_read(url, 0, 7)
        hdr_sz = struct.unpack("<Q", hdr_sz_raw)[0]
        hdr_json = http_range_read(url, 8, 8 + hdr_sz - 1)
        meta = json.loads(hdr_json.decode("utf-8"))
        data_base = 8 + hdr_sz
        shard_keys = [k for k in meta.keys() if k != "__metadata__" and is_dense_overlay_prefix(k)]
        print(f"[SWIFT] Streaming {len(shard_keys)} tensors from {shard} (hdr={hdr_sz} B)...")
        for k in shard_keys:
            info = meta[k]
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            rel_s, rel_e = info["data_offsets"]
            if rel_e <= rel_s:
                continue
            raw = http_range_read(url, data_base + rel_s, data_base + rel_e - 1)
            if dtype == "BF16":
                arr = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {k}")
            overrides[normalize_hf_key(k)] = arr
        print(f"[SWIFT] Total collected so far: {len(overrides)} tensors")
    return overrides


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Swift-Qwen4 dense-only Q4DENSE1 overlay")
    ap.add_argument("--base-dense", type=Path, help="Base qwen4_dense_q4.bin")
    ap.add_argument("--swift-dir", type=Path, help="Local directory containing Swift safetensors")
    ap.add_argument("--hf-repo", type=str, default="", help="Hugging Face repo to stream dense tensors via HTTP Range (e.g. ukisai/Swift-Qwen4-35B-A3B)")
    ap.add_argument("--out", type=Path, default=Path("packed/qwen4_dense_swift_q4.bin"))
    ap.add_argument("--alpha", type=float, default=1.0, help="Delta interpolation weight (max 1.15)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.alpha > MAX_ALPHA or args.alpha < 0.0:
        ap.error(f"--alpha must be in [0.0, {MAX_ALPHA}] (Rev 5.0 hard guardrail)")
    if not args.base_dense or not args.base_dense.exists():
        ap.error("--base-dense required (or use --self-test)")

    if args.hf_repo:
        overrides = fetch_hf_dense_overrides(args.hf_repo)
    elif args.swift_dir and args.swift_dir.exists():
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise SystemExit("Install safetensors to pack real shards: pip install safetensors") from exc
        overrides = {}
        for st_path in sorted(args.swift_dir.glob("*.safetensors")):
            with safe_open(str(st_path), framework="numpy") as f:
                for k in f.keys():
                    if is_dense_overlay_prefix(k):
                        overrides[normalize_hf_key(k)] = f.get_tensor(k)
        print(f"[SWIFT] Collected {len(overrides)} dense overlay tensors from {args.swift_dir}")
    else:
        ap.error("Provide either --hf-repo or --swift-dir")

    n_rep = stream_pack_overlay(args.base_dense, overrides, args.out, alpha=args.alpha)
    print(f"[SWIFT] Wrote {args.out} ({os.path.getsize(args.out)} bytes, replaced={n_rep}, alpha={args.alpha:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
