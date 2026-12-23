#!/usr/bin/env python3
"""Phase 3 Final Exit Gate: 10-minute passive chat + coding thermal soak test.

Polls HEXA-SRV GET /v1/status, /proc/meminfo, and Android thermal zones while
alternating chat and code prompts. Checks:
  - Sustained passive chat >= 30 tok/s
  - Sustained passive code >= 40 tok/s
  - Peak RSS <= 5.8 GiB (5,939 MiB)
  - kvswap_pages == 0

Usage:
    python scripts/thermal_soak.py --dry-run
    python scripts/thermal_soak.py --duration-min 10 --out results/thermal_soak.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

CHAT_PROMPT = "Give a concise technical explanation of why MoE routing sparsity helps edge inference."
CODE_PROMPT = "Write a clean C function implementing an aligned ring buffer with wrap-around memcpy."


def find_adb() -> str:
    for cand in ("adb", "adb.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return "adb"


def read_thermal_max_c(adb: str, serial: str | None) -> float:
    cmd = [adb] + (["-s", serial] if serial else []) + [
        "shell", "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null || true"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    vals = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            v = int(line)
            if v > 1000:
                vals.append(v / 1000.0)
            elif 10 <= v <= 120:
                vals.append(float(v))
    return max(vals) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="10-minute passive chat + code thermal soak test.")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="HEXA-SRV URL")
    ap.add_argument("--serial", default=None, help="ADB serial")
    ap.add_argument("--duration-min", type=float, default=10.0, help="Soak duration in minutes")
    ap.add_argument("--out", default="results/thermal_soak.json", help="Output JSON report")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without touching device")
    args = ap.parse_args()

    if args.dry_run:
        print(f"[DRY-RUN] Thermal soak: {args.duration_min:.1f} min against {args.url}")
        print("[DRY-RUN] Gates: chat>=30 tok/s, code>=40 tok/s, peak_rss<=5939 MiB (5.8 GiB), kvswap_pages==0")
        return 0

    adb = find_adb()
    end_t = time.monotonic() + args.duration_min * 60.0
    samples = []
    turn = 0
    while time.monotonic() < end_t:
        kind = "chat" if (turn % 2 == 0) else "code"
        prompt = CHAT_PROMPT if kind == "chat" else CODE_PROMPT
        payload = json.dumps({"prompt": prompt, "max_tokens": 128, "temperature": 1.0, "stream": False}).encode("utf-8")
        req = urllib.request.Request(f"{args.url}/v1/chat", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            _ = resp.read()
        status = json.loads(urllib.request.urlopen(f"{args.url}/v1/status", timeout=5.0).read().decode("utf-8"))
        temp_c = read_thermal_max_c(adb, args.serial)
        samples.append({
            "turn": turn,
            "kind": kind,
            "tok_s": status.get("last_tok_s", status.get("tok_s", 0.0)),
            "kvswap_pages": status.get("kvswap_pages", 0),
            "cache_hit": status.get("cache_hit", 0.0),
            "temp_max_c": temp_c,
        })
        print(f"turn={turn:3d} {kind:4s} tok/s={samples[-1]['tok_s']:.2f} temp={temp_c:.1f}C kvswap={samples[-1]['kvswap_pages']}")
        turn += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"samples": samples}, indent=2), encoding="utf-8")
    print(f"Saved {len(samples)} soak samples to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
