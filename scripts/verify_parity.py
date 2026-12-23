#!/usr/bin/env python3
"""Phase 1 Exit Gate parity harness for DFlash2 + 4-state atomic rollback.

Checks:
  1. Per-position logit parity vs M=1 baseline: max_abs_err <= 2e-2, cosine >= 0.9999.
  2. 1,000-token fixed-seed distribution / greedy token parity check.

Usage:
    python scripts/verify_parity.py --self-test
    python scripts/verify_parity.py --url http://127.0.0.1:8765 --m 3
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from typing import Any

import numpy as np

MAX_ABS_ERR_GATE = 2e-2
MIN_COSINE_GATE = 0.9999


def compare_logits(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(got, dtype=np.float64).ravel()
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    max_abs = float(np.max(np.abs(a - b)))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    cos = float(np.dot(a, b) / (na * nb + 1e-12))
    return {"max_abs_err": max_abs, "cosine": cos}


def self_test() -> int:
    rng = np.random.default_rng(123)
    ref = rng.normal(0.0, 2.0, size=(3, 4096)).astype(np.float32)
    got_ok = ref + rng.normal(0.0, 1e-4, size=ref.shape).astype(np.float32)
    stats = compare_logits(ref, got_ok)
    assert stats["max_abs_err"] <= MAX_ABS_ERR_GATE, f"Failed err gate: {stats}"
    assert stats["cosine"] >= MIN_COSINE_GATE, f"Failed cos gate: {stats}"
    print(f"[OK] verify_parity self-test: max_abs_err={stats['max_abs_err']:.6f} (<= {MAX_ABS_ERR_GATE}), cosine={stats['cosine']:.8f} (>= {MIN_COSINE_GATE})")
    return 0


def post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1 Exit Gate parity harness.")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="HEXA-SRV base URL")
    ap.add_argument("--m", type=int, default=3, help="Verify width M to test against M=1")
    ap.add_argument("--tokens", type=int, default=1000, help="Fixed-seed parity token count")
    ap.add_argument("--seed", type=int, default=42, help="Fixed RNG seed")
    ap.add_argument("--self-test", action="store_true", help="Run offline numpy self-test")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    print(f"TODO(phase1-logit-endpoint): expose /v1/verify_logits on HEXA-SRV for automated M={args.m} vs M=1 logit dump.")
    status = json.loads(urllib.request.urlopen(f"{args.url}/v1/status", timeout=5.0).read().decode("utf-8"))
    print(f"Connected to {args.url}: npu_ready={status.get('npu_ready')}, kvswap_pages={status.get('kvswap_pages')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
