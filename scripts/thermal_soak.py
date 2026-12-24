#!/usr/bin/env python3
"""Thermal soak test for HEXA-SRV (Galaxy S25+).

Alternates chat and code prompts against POST /v1/chat (SSE), polls
GET /v1/status, /proc/<pid>/status (VmRSS), and Android thermal zones.
Prints minute-1 vs steady-state throttle summary and writes JSON report.

Usage:
    python scripts/thermal_soak.py --dry-run
    python scripts/thermal_soak.py --serial R5CY204B9GB --duration-min 5 --out results/baseline_thermal_soak.json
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
from typing import Any

CHAT_PROMPT = "Give a concise technical explanation of why MoE routing sparsity helps edge inference."
CODE_PROMPT = "Write a clean C function implementing an aligned ring buffer with wrap-around memcpy."


def find_adb() -> str:
    for cand in ("adb", "adb.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return "adb"


def run_adb_shell(adb: str, serial: str | None, shell_cmd: str, timeout: int = 10) -> str:
    cmd = [adb] + (["-s", serial] if serial else []) + ["shell", shell_cmd]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return res.stdout


def read_thermal_max_c(adb: str, serial: str | None) -> float:
    out = run_adb_shell(adb, serial, "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null || true")
    vals = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            v = int(line)
            if v > 1000:
                vals.append(v / 1000.0)
            elif 10 <= v <= 120:
                vals.append(float(v))
    return round(max(vals), 1) if vals else 0.0


def read_vmrss_mb(adb: str, serial: str | None) -> int:
    out = run_adb_shell(
        adb,
        serial,
        "pid=$(pidof qwen4_android); if [ -n \"$pid\" ]; then grep VmRSS /proc/$pid/status 2>/dev/null; fi",
    )
    m = re.search(r"VmRSS:\s+(\d+)\s+kB", out)
    return int(m.group(1)) // 1024 if m else 0


def post_chat_sse(url: str, prompt: str, max_tokens: int = 128, timeout: float = 180.0) -> dict[str, Any]:
    payload = json.dumps({
        "message": prompt,
        "max_tokens": max_tokens,
        "temp": 0.0,
        "reset": True,
        "think": False,
        "session_id": "",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    wall_s = time.monotonic() - t0
    done_ev: dict[str, Any] = {}
    for line in raw.splitlines():
        if line.startswith("data: "):
            try:
                ev = json.loads(line[6:].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and ev.get("done") is True:
                done_ev = ev
    return {
        "wall_s": round(wall_s, 3),
        "tokens": int(done_ev.get("tokens", 0)),
        "tok_s": float(done_ev.get("tok_s", 0.0)),
        "mem_avail_mb": int(done_ev.get("mem_avail_mb", 0)),
        "done_ev": done_ev,
    }


def avg(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Passive chat + code thermal soak test.")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="HEXA-SRV URL")
    ap.add_argument("--serial", default=None, help="ADB serial")
    ap.add_argument("--duration-min", type=float, default=10.0, help="Soak duration in minutes")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max tokens per turn")
    ap.add_argument("--out", default="results/thermal_soak.json", help="Output JSON report")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without touching device")
    args = ap.parse_args()

    if args.dry_run:
        print(f"[DRY-RUN] Thermal soak: {args.duration_min:.1f} min against {args.url}")
        return 0

    adb = find_adb()
    start_t = time.monotonic()
    end_t = start_t + args.duration_min * 60.0
    samples: list[dict[str, Any]] = []
    turn = 0

    while time.monotonic() < end_t:
        kind = "chat" if (turn % 2 == 0) else "code"
        prompt = CHAT_PROMPT if kind == "chat" else CODE_PROMPT
        chat_res = post_chat_sse(args.url, prompt, max_tokens=args.max_tokens, timeout=180.0)
        elapsed_s = time.monotonic() - start_t
        status = json.loads(urllib.request.urlopen(f"{args.url}/v1/status", timeout=5.0).read().decode("utf-8"))
        temp_c = read_thermal_max_c(adb, args.serial)
        rss_mb = read_vmrss_mb(adb, args.serial)
        sample = {
            "turn": turn,
            "elapsed_s": round(elapsed_s, 1),
            "kind": kind,
            "tokens": chat_res["tokens"],
            "wall_s": chat_res["wall_s"],
            "tok_s": chat_res["tok_s"] or float(status.get("tok_s", 0.0)),
            "dense_ms": float(status.get("dense_ms", 0.0)),
            "moe_iow_ms": float(status.get("moe_iow_ms", 0.0)),
            "moe_npu_ms": float(status.get("moe_npu_ms", 0.0)),
            "cache_hit": float(status.get("cache_hit", 0.0)),
            "dflash2_accept_pct": float(status.get("dflash2_accept_pct", 0.0)),
            "ram_slots": int(status.get("ram_slots", 0)),
            "mem_avail_mb": int(status.get("mem_avail_mb", chat_res["mem_avail_mb"])),
            "kvswap_pages": int(status.get("kvswap_pages", 0)),
            "vmrss_mb": rss_mb,
            "temp_max_c": temp_c,
        }
        samples.append(sample)
        print(
            f"[{elapsed_s:5.0f}s] turn={turn:2d} {kind:4s} tok={sample['tokens']:3d} "
            f"tok/s={sample['tok_s']:5.2f} dense={sample['dense_ms']:4.1f}ms "
            f"iow={sample['moe_iow_ms']:4.1f}ms hit={sample['cache_hit']:4.1f}% "
            f"df2={sample['dflash2_accept_pct']:4.1f}% temp={temp_c:4.1f}C "
            f"rss={rss_mb}MB avail={sample['mem_avail_mb']}MB kvswap={sample['kvswap_pages']}",
            flush=True,
        )
        turn += 1

    total_s = samples[-1]["elapsed_s"] if samples else 0.0
    min1 = [s["tok_s"] for s in samples if s["elapsed_s"] <= 60.0]
    if not min1 and samples:
        min1 = [samples[0]["tok_s"]]
    steady_cut = max(0.0, total_s - min(180.0, total_s * 0.5))
    steady = [s["tok_s"] for s in samples if s["elapsed_s"] >= steady_cut]
    m1_avg = avg(min1)
    ss_avg = avg(steady)
    drop_pct = ((m1_avg - ss_avg) / m1_avg * 100.0) if m1_avg > 0 else 0.0
    chat_avg = avg([s["tok_s"] for s in samples if s["kind"] == "chat"])
    code_avg = avg([s["tok_s"] for s in samples if s["kind"] == "code"])

    summary = {
        "duration_min": args.duration_min,
        "turns": len(samples),
        "min1_avg_tok_s": round(m1_avg, 2),
        "steady_avg_tok_s": round(ss_avg, 2),
        "throttle_drop_pct": round(drop_pct, 2),
        "chat_avg_tok_s": round(chat_avg, 2),
        "code_avg_tok_s": round(code_avg, 2),
        "max_dense_ms": round(max((s["dense_ms"] for s in samples), default=0.0), 2),
        "peak_vmrss_mb": max((s["vmrss_mb"] for s in samples), default=0),
        "min_mem_avail_mb": min((s["mem_avail_mb"] for s in samples), default=0),
        "max_kvswap_pages": max((s["kvswap_pages"] for s in samples), default=0),
        "max_temp_c": round(max((s["temp_max_c"] for s in samples), default=0.0), 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "samples": samples}, indent=2), encoding="utf-8")
    print("=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved {len(samples)} soak samples to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
