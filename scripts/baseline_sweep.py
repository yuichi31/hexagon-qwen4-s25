#!/usr/bin/env python3
"""Non-destructive baseline CLI sweep for hexagon-qwen4 on Galaxy S25+ over ADB.

Inspects /data/local/tmp/run_qwen4.sh (read-only), sweeps cache/thread/NPU flags
using temporary headless qwen4_android --serve <port> instances with
ADSP_LIBRARY_PATH (NEVER LD_LIBRARY_PATH=/vendor/lib64), logs GET /v1/status,
/proc/meminfo MemAvailable, and VmRSS/VmHWM, and writes JSON + Markdown summary.

Usage:
    python scripts/baseline_sweep.py --dry-run
    python scripts/baseline_sweep.py --inspect-only
    python scripts/baseline_sweep.py --quick
    python scripts/baseline_sweep.py --out results/baseline_sweep.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ADSP_LIB_PATH = "/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
REMOTE_DIR = "/data/local/tmp"
REMOTE_MODEL_DIR = "/data/local/tmp/qwen4"
REMOTE_RUN_SH = "/data/local/tmp/run_qwen4.sh"
REMOTE_BIN = "/data/local/tmp/qwen4_android"
REMOTE_LOG = "/data/local/tmp/hexa_sweep.log"

DEFAULT_WARMUP_PROMPT = "Say hello in one short sentence."
DEFAULT_BENCH_PROMPT = (
    "Explain how a Gated DeltaNet recurrent state differs from standard KV-cache "
    "attention in three concise bullet points with concrete technical details."
)


@dataclass
class SweepConfig:
    name: str
    cache_mb: int
    t2_mb: int
    threads: int
    mtp: int
    spec_p: int
    npu_hc: bool = False
    npu_gemm_out: bool = False
    dense: str = "qwen4_dense_q4.bin"

    def extra_flags(self) -> list[str]:
        flags = [
            "--dir", REMOTE_MODEL_DIR,
            "--dense", self.dense,
            "--npu",
            "--threads", str(self.threads),
            "--cache-mb", str(self.cache_mb),
            "--t2-mb", str(self.t2_mb),
            "--mtp", str(self.mtp),
            "--spec-p", str(self.spec_p),
        ]
        if self.npu_hc:
            flags.append("--npu-hc")
        if self.npu_gemm_out:
            flags.append("--npu-gemm-out")
        return flags

    def remote_cmd(self, port: int) -> str:
        # IMPORTANT (AGENTS.md): NEVER set LD_LIBRARY_PATH=/vendor/lib64 on Android 15/16.
        args_str = " ".join(self.extra_flags() + ["--serve", str(port)])
        return (
            f"unset LD_LIBRARY_PATH; "
            f"setsid env ADSP_LIBRARY_PATH='{ADSP_LIB_PATH}' "
            f"{REMOTE_BIN} {args_str} </dev/null >{REMOTE_LOG} 2>&1 &"
        )


def find_adb() -> str:
    for cand in ("adb", "adb.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return "adb"


def build_configs(quick: bool) -> list[SweepConfig]:
    baseline = SweepConfig(
        name="baseline_live",
        cache_mb=1280,
        t2_mb=1024,
        threads=8,
        mtp=2,
        spec_p=2,
    )
    if quick:
        return [
            baseline,
            SweepConfig("c2048_t1400_th6", 2048, 1400, 6, 2, 2),
            SweepConfig("c2048_t1500_th6_hc", 2048, 1500, 6, 2, 2, npu_hc=True),
            SweepConfig("c2048_t1600_th6_hc_go", 2048, 1600, 6, 2, 2, npu_hc=True, npu_gemm_out=True),
        ]
    configs = [baseline]
    for t2_mb in (1400, 1500, 1600):
        configs.append(SweepConfig(f"c2048_t{t2_mb}_th6", 2048, t2_mb, 6, 2, 2))
        configs.append(SweepConfig(f"c2048_t{t2_mb}_th6_hc", 2048, t2_mb, 6, 2, 2, npu_hc=True))
        configs.append(
            SweepConfig(
                f"c2048_t{t2_mb}_th6_hc_go",
                2048,
                t2_mb,
                6,
                2,
                2,
                npu_hc=True,
                npu_gemm_out=True,
            )
        )
    return configs


def run_adb(adb: str, serial: str | None, args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    cmd = [adb]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def parse_meminfo(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree):\s+(\d+)\s+kB", line)
        if m:
            out[f"{m.group(1).lower()}_mb"] = int(m.group(2)) // 1024
    return out


def parse_proc_status(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^(VmRSS|VmHWM|VmSize):\s+(\d+)\s+kB", line)
        if m:
            out[f"{m.group(1).lower()}_mb"] = int(m.group(2)) // 1024
    return out


def http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def http_post_chat(
    url: str,
    prompt: str,
    max_tokens: int,
    reset: bool = False,
    timeout: float = 180.0,
) -> dict[str, Any]:
    payload = json.dumps({
        "message": prompt,
        "max_tokens": max_tokens,
        "temp": 0.0,
        "reset": reset,
        "session_id": "",
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    wall_s = time.monotonic() - t0
    done_ev: dict[str, Any] = {}
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                ev = json.loads(line[6:].strip())
                if isinstance(ev, dict) and ev.get("done"):
                    done_ev = ev
            except json.JSONDecodeError:
                pass
    return {
        "wall_s": round(wall_s, 3),
        "tokens": int(done_ev.get("tokens", 0)),
        "tok_s": float(done_ev.get("tok_s", 0.0)),
        "pos": int(done_ev.get("pos", 0)),
        "mem_avail_mb": int(done_ev.get("mem_avail_mb", 0)),
        "done_event": done_ev,
    }


def wait_for_server(port: int, timeout_s: float = 90.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            data = http_get_json(f"http://127.0.0.1:{port}/v1/status", timeout=3.0)
            return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = str(exc)
            time.sleep(1.0)
    raise RuntimeError(f"Server did not answer GET /v1/status within {timeout_s}s: {last_err}")


def inspect_run_script(adb: str, serial: str | None) -> str:
    res = run_adb(adb, serial, ["shell", f"cat {REMOTE_RUN_SH} 2>/dev/null || echo 'MISSING:{REMOTE_RUN_SH}'"])
    content = res.stdout.strip()
    print(f"=== {REMOTE_RUN_SH} ===")
    print(content)
    print("=" * 40)
    return content


def run_single(
    adb: str,
    serial: str | None,
    port: int,
    cfg: SweepConfig,
    max_tokens: int,
) -> dict[str, Any]:
    run_adb(adb, serial, ["shell", "killall qwen4_android 2>/dev/null || true; sleep 0.5"])
    mem_before = parse_meminfo(run_adb(adb, serial, ["shell", "cat /proc/meminfo"]).stdout)
    run_adb(adb, serial, ["shell", cfg.remote_cmd(port)])

    rec: dict[str, Any] = {
        "config": asdict(cfg),
        "mem_before": mem_before,
        "flags_warning": [],
    }
    try:
        status_pre = wait_for_server(port, timeout_s=90.0)
        # Warm-up turn triggers lazy model load.
        warmup = http_post_chat(
            f"http://127.0.0.1:{port}/v1/chat",
            DEFAULT_WARMUP_PROMPT,
            max_tokens=16,
            reset=True,
            timeout=180.0,
        )
        bench = http_post_chat(
            f"http://127.0.0.1:{port}/v1/chat",
            DEFAULT_BENCH_PROMPT,
            max_tokens=max_tokens,
            reset=False,
            timeout=240.0,
        )
        status = http_get_json(f"http://127.0.0.1:{port}/v1/status", timeout=5.0)
        pid_out = run_adb(adb, serial, ["shell", "pidof qwen4_android || true"]).stdout.strip().split()
        pid = pid_out[0] if pid_out else ""
        mem_after = parse_meminfo(run_adb(adb, serial, ["shell", "cat /proc/meminfo"]).stdout)
        proc_st = (
            parse_proc_status(run_adb(adb, serial, ["shell", f"cat /proc/{pid}/status 2>/dev/null || true"]).stdout)
            if pid else {}
        )

        # Normalize key fields across server versions
        npu_ready = bool(status.get("npu_ready", False))
        kvswap_pages = int(status.get("kvswap_pages", 0))
        mem_avail_mb = int(mem_after.get("memavailable_mb", 0))

        warnings: list[str] = []
        if not npu_ready:
            warnings.append("npu_ready!=true")
        if kvswap_pages > 0:
            warnings.append(f"kvswap_pages={kvswap_pages}")
        if mem_avail_mb and mem_avail_mb < 800:
            warnings.append(f"low_MemAvailable={mem_avail_mb}MB")

        rec.update({
            "ok": True,
            "pid": pid,
            "status_pre": status_pre,
            "status": status,
            "warmup": warmup,
            "bench": bench,
            "mem_after": mem_after,
            "proc_status": proc_st,
            "wall_s": bench["wall_s"],
            "tokens": bench["tokens"],
            "tok_s": bench["tok_s"] or float(status.get("tok_s", 0.0)),
            "flags_warning": warnings,
        })
    except Exception as exc:
        log_tail = run_adb(adb, serial, ["shell", f"tail -n 25 {REMOTE_LOG} 2>/dev/null || true"]).stdout
        rec.update({"ok": False, "error": str(exc), "log_tail": log_tail})
    finally:
        run_adb(adb, serial, ["shell", "killall qwen4_android 2>/dev/null || true; sleep 0.3"])
    return rec


def print_summary(records: list[dict[str, Any]]) -> None:
    print("\n| Config | NPU | tok/s | T1/T2 | Hit% | MTP% | kvswap | VmRSS (MB) | MemAvail (MB) | Warnings |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    best_safe_rss = 0
    for r in records:
        cfg = r["config"]["name"]
        if not r.get("ok"):
            print(f"| `{cfg}` | ERR | - | - | - | - | - | - | - | {r.get('error', 'failed')[:40]} |")
            continue
        st = r.get("status", {})
        ps = r.get("proc_status", {})
        ma = r.get("mem_after", {})
        rss = ps.get("vmrss_mb", 0)
        mavail = ma.get("memavailable_mb", 0)
        warns = ",".join(r.get("flags_warning", [])) or "OK"
        if warns == "OK" and rss > best_safe_rss:
            best_safe_rss = rss
        print(
            f"| `{cfg}` | {'Y' if st.get('npu_ready') else 'N'} "
            f"| {st.get('last_tok_s', st.get('tok_s', 0.0)):.2f} "
            f"| {st.get('t1_slots', 0)}/{st.get('t2_slots', 0)} "
            f"| {st.get('cache_hit', 0.0):.1f} "
            f"| {st.get('mtp_accept', 0.0):.1f} "
            f"| {st.get('kvswap_pages', 0)} "
            f"| {rss} | {mavail} | {warns} |"
        )
    if best_safe_rss > 0:
        gib = best_safe_rss / 1024.0
        rec_ceiling = "6.4 GiB" if gib >= 5.9 else "5.8 GiB"
        print(f"\nRecommended safe RSS ceiling: **{rec_ceiling}** (max clean VmRSS: {best_safe_rss} MiB / {gib:.2f} GiB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Non-destructive baseline flag sweep for hexagon-qwen4 on S25+.")
    ap.add_argument("--serial", default=None, help="ADB device serial (optional)")
    ap.add_argument("--port", type=int, default=8765, help="HEXA-SRV port (default: 8765)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Decode tokens per benchmark turn")
    ap.add_argument("--quick", action="store_true", help="Run 4-point quick sweep instead of full 10-point matrix")
    ap.add_argument("--inspect-only", action="store_true", help="Only read /data/local/tmp/run_qwen4.sh")
    ap.add_argument("--dry-run", action="store_true", help="Print sweep matrix and remote commands without touching ADB")
    ap.add_argument("--out", default="results/baseline_sweep.json", help="Output JSON path")
    args = ap.parse_args()

    configs = build_configs(args.quick)
    if args.dry_run:
        print(f"[DRY-RUN] {len(configs)} configs (ADSP_LIBRARY_PATH='{ADSP_LIB_PATH}', no LD_LIBRARY_PATH):")
        for i, cfg in enumerate(configs, 1):
            print(f"  {i:2d}. {cfg.name:24s} -> {cfg.remote_cmd(args.port)}")
        print("[DRY-RUN] Checks: GET /v1/status (npu_ready, t1_slots, t2_slots, cache_hit, mtp_accept, kvswap_pages), /proc/meminfo, /proc/<pid>/status")
        return 0

    adb = find_adb()
    if args.inspect_only:
        inspect_run_script(adb, args.serial)
        return 0

    # Ensure ADB port forward is active.
    fwd = run_adb(adb, args.serial, ["forward", f"tcp:{args.port}", f"tcp:{args.port}"])
    if fwd.returncode != 0:
        print(f"ERROR: adb forward failed: {fwd.stderr.strip()}", file=sys.stderr)
        return 1

    run_sh = inspect_run_script(adb, args.serial)
    records: list[dict[str, Any]] = []
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] Running {cfg.name} ...")
        rec = run_single(adb, args.serial, args.port, cfg, args.max_tokens)
        records.append(rec)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_qwen4_sh": run_sh, "results": records}, indent=2), encoding="utf-8")
    print_summary(records)
    print(f"\nSaved raw results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
