#!/usr/bin/env python3
"""Fetch real ungated HF datasets and capture a 20K-token router_trace.bin on S25+.

Datasets (all ungated via Hugging Face Datasets Server API):
  - allenai/WildBench (v2, test): multi-turn real-world user queries (~40%)
  - bigcode/bigcodebench (default, v0.1.3): realistic Python engineering prompts (~25%)
  - HuggingFaceH4/mt_bench_prompts (default, train): 8-domain cold topic switches (~20%)
  - SWE-bench/SWE-bench_Verified (default, test): real GitHub repo issues (~15%)

Usage:
    python scripts/capture_gate3_trace.py --fetch-only
    python scripts/capture_gate3_trace.py --target-tokens 20000 --max-tokens-per-turn 256 --temp 0.7
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ADSP_LIB_PATH = "/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
REMOTE_BIN = "/data/local/tmp/qwen4_android"
REMOTE_MODEL_DIR = "/data/local/tmp/qwen4"
REMOTE_TRACE_PART = "/data/local/tmp/router_trace_part.bin"
REMOTE_LOG = "/data/local/tmp/hexa_trace.log"
REC_BYTES = 40 * 8  # 320 bytes/token

DEFAULT_CORPUS = Path("results/gate3_corpus.jsonl")
DEFAULT_TRACE = Path("results/router_trace.bin")
DEFAULT_MANIFEST = Path("results/gate3_trace_manifest.json")


def find_adb() -> str:
    for cand in ("adb", "adb.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return "adb"


def run_adb(adb: str, serial: str | None, args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    cmd = [adb] + (["-s", serial] if serial else []) + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def hf_fetch_rows(dataset: str, config: str, split: str, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < count:
        batch = min(50, count - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "qwen4-s25-gate3/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        chunk = [r["row"] for r in data.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
    return rows


def fetch_corpus(out_path: Path) -> list[dict[str, Any]]:
    print("Fetching 4 ungated Hugging Face datasets...")
    wb_rows = hf_fetch_rows("allenai/WildBench", "v2", "test", 45)
    bc_rows = hf_fetch_rows("bigcode/bigcodebench", "default", "v0.1.3", 30)
    mt_rows = hf_fetch_rows("HuggingFaceH4/mt_bench_prompts", "default", "train", 24)
    sw_rows = hf_fetch_rows("SWE-bench/SWE-bench_Verified", "default", "test", 20)

    wb_convs: list[dict[str, Any]] = []
    for r in wb_rows:
        turns = [
            t.get("content", "")[:2200].strip()
            for t in r.get("conversation_input", [])
            if t.get("role", "user") == "user" and t.get("content", "").strip()
        ][:2]
        if turns:
            wb_convs.append({
                "source": "wildbench",
                "domain": r.get("primary_tag", "chat"),
                "prompt_id": str(r.get("id", "")),
                "turns": turns,
            })

    bc_convs: list[dict[str, Any]] = []
    for r in bc_rows:
        p = (r.get("instruct_prompt") or r.get("complete_prompt") or "")[:2200].strip()
        if p:
            bc_convs.append({
                "source": "bigcodebench",
                "domain": "python_engineering",
                "prompt_id": str(r.get("task_id", "")),
                "turns": [p],
            })

    mt_convs: list[dict[str, Any]] = []
    for r in mt_rows:
        turns = [str(t)[:2200].strip() for t in r.get("prompt", []) if str(t).strip()][:2]
        if turns:
            mt_convs.append({
                "source": "mt_bench",
                "domain": str(r.get("category", "general")),
                "prompt_id": str(r.get("prompt_id", "")),
                "turns": turns,
            })

    sw_convs: list[dict[str, Any]] = []
    for r in sw_rows:
        repo = str(r.get("repo", ""))
        prob = str(r.get("problem_statement", ""))[:2200].strip()
        if prob:
            sw_convs.append({
                "source": "swebench",
                "domain": f"repo_debug:{repo}",
                "prompt_id": str(r.get("instance_id", "")),
                "turns": [
                    f"Repository: {repo}\n\nIssue:\n{prob}\n\n"
                    "Diagnose the root cause and outline a concrete code patch."
                ],
            })

    # Round-robin interleave to stress both multi-turn locality & cold domain switches
    interleaved: list[dict[str, Any]] = []
    buckets = [wb_convs, bc_convs, mt_convs, sw_convs]
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for item in interleaved:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(interleaved)} conversations -> {out_path} "
        f"(WildBench={len(wb_convs)}, BigCodeBench={len(bc_convs)}, "
        f"MT-Bench={len(mt_convs)}, SWE-bench={len(sw_convs)})"
    )
    return interleaved


def load_corpus(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return fetch_corpus(path)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def wait_for_server(port: int, timeout_s: float = 90.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            return http_get_json(f"http://127.0.0.1:{port}/v1/status", timeout=3.0)
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.0)
    raise RuntimeError(f"Server did not answer on :{port}: {last_err}")


def post_chat_sse(port: int, message: str, max_tokens: int, temp: float, reset: bool) -> dict[str, Any]:
    payload = json.dumps({
        "message": message,
        "max_tokens": max_tokens,
        "temp": temp,
        "reset": reset,
        "session_id": "",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    done: dict[str, Any] = {}
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                ev = json.loads(line[6:].strip())
                if isinstance(ev, dict) and ev.get("done"):
                    done = ev
            except json.JSONDecodeError:
                pass
    return done


def remote_trace_bytes(adb: str, serial: str | None) -> int:
    res = run_adb(adb, serial, ["shell", f"stat -c %s {REMOTE_TRACE_PART} 2>/dev/null || echo 0"])
    txt = res.stdout.strip().splitlines()
    return int(txt[-1]) if txt and txt[-1].isdigit() else 0


def start_trace_server(adb: str, serial: str | None, port: int) -> None:
    run_adb(adb, serial, ["forward", f"tcp:{port}", f"tcp:{port}"])
    run_adb(adb, serial, ["shell", f"killall qwen4_android 2>/dev/null || true; rm -f {REMOTE_TRACE_PART}; sleep 0.4"])
    cmd = (
        f"unset LD_LIBRARY_PATH; "
        f"setsid env ADSP_LIBRARY_PATH='{ADSP_LIB_PATH}' "
        f"{REMOTE_BIN} --dir {REMOTE_MODEL_DIR} --dense qwen4_dense_q4.bin "
        f"--npu --threads 8 --cache-mb 2048 --t2-mb 1600 --mtp 0 --spec-p 2 "
        f"--router-trace {REMOTE_TRACE_PART} --serve {port} "
        f"</dev/null >{REMOTE_LOG} 2>&1 &"
    )
    run_adb(adb, serial, ["shell", cmd])
    wait_for_server(port, timeout_s=90.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture 20K-token real router_trace.bin on Galaxy S25+.")
    ap.add_argument("--fetch-only", action="store_true", help="Only download HF datasets to corpus JSONL")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="Corpus JSONL path")
    ap.add_argument("--out-trace", default=str(DEFAULT_TRACE), help="Local router_trace.bin output path")
    ap.add_argument("--out-manifest", default=str(DEFAULT_MANIFEST), help="Trace manifest JSON path")
    ap.add_argument("--target-tokens", type=int, default=20000, help="Target decode tokens to record")
    ap.add_argument("--max-tokens-per-turn", type=int, default=256, help="Max generated tokens per turn")
    ap.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
    ap.add_argument("--port", type=int, default=8765, help="HEXA-SRV port")
    ap.add_argument("--serial", default=None, help="ADB serial")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    if args.fetch_only:
        fetch_corpus(corpus_path)
        return 0

    convs = load_corpus(corpus_path)
    adb = find_adb()
    out_trace = Path(args.out_trace)
    out_manifest = Path(args.out_manifest)
    out_trace.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Starting qwen4_android (--mtp 0 --router-trace {REMOTE_TRACE_PART}) on S25+...")
    start_trace_server(adb, args.serial, args.port)

    t_start = time.monotonic()
    segments: list[dict[str, Any]] = []
    prev_tok = 0
    last_pull_tok = 0
    cycle = 0

    try:
        while prev_tok < args.target_tokens:
            conv = convs[cycle % len(convs)]
            cycle += 1
            for ti, msg in enumerate(conv["turns"]):
                if prev_tok >= args.target_tokens:
                    break
                done = post_chat_sse(
                    args.port,
                    msg,
                    max_tokens=args.max_tokens_per_turn,
                    temp=args.temp,
                    reset=(ti == 0),
                )
                rbytes = remote_trace_bytes(adb, args.serial)
                cur_tok = rbytes // REC_BYTES
                if rbytes % REC_BYTES != 0:
                    print(f"WARN: remote trace byte count {rbytes} not divisible by {REC_BYTES}", flush=True)
                if cur_tok == 0 and cycle == 1 and ti == 0:
                    raise RuntimeError(f"Zero router trace bytes after turn 1 (done={done})")
                seg = {
                    "start_tok": prev_tok,
                    "end_tok": cur_tok,
                    "delta_tok": cur_tok - prev_tok,
                    "source": conv["source"],
                    "domain": conv["domain"],
                    "prompt_id": conv["prompt_id"],
                    "turn": ti,
                    "tok_s": float(done.get("tok_s", 0.0)),
                    "mem_avail_mb": int(done.get("mem_avail_mb", 0)),
                }
                segments.append(seg)
                prev_tok = cur_tok

                elapsed = max(1e-3, time.monotonic() - t_start)
                avg_tps = prev_tok / elapsed
                eta_m = ((args.target_tokens - prev_tok) / max(0.1, avg_tps)) / 60.0
                pct = 100.0 * prev_tok / args.target_tokens
                print(
                    f"[{prev_tok:5d}/{args.target_tokens} tok | {pct:5.1f}% | "
                    f"turn {seg['tok_s']:4.1f} tok/s (avg {avg_tps:4.1f}) | "
                    f"ETA {eta_m:4.1f}m | MemAvail {seg['mem_avail_mb']} MB | "
                    f"{conv['source']}:{conv['domain']}]",
                    flush=True,
                )

                # Periodic checkpoint pull for Wireless ADB resilience
                if prev_tok - last_pull_tok >= 2500:
                    run_adb(adb, args.serial, ["pull", REMOTE_TRACE_PART, str(out_trace)], timeout=120)
                    out_manifest.write_text(
                        json.dumps({"target_tokens": args.target_tokens, "logged_tokens": prev_tok, "segments": segments}, indent=2),
                        encoding="utf-8",
                    )
                    last_pull_tok = prev_tok

        # Final pull & verify
        run_adb(adb, args.serial, ["pull", REMOTE_TRACE_PART, str(out_trace)], timeout=120)
        final_bytes = out_trace.stat().st_size
        final_tok = final_bytes // REC_BYTES
        out_manifest.write_text(
            json.dumps({"target_tokens": args.target_tokens, "logged_tokens": final_tok, "bytes": final_bytes, "segments": segments}, indent=2),
            encoding="utf-8",
        )
        print(f"\n[DONE] Pulled {out_trace} ({final_bytes:,} bytes = {final_tok:,} tokens, rem={final_bytes % REC_BYTES})")
        return 0 if (final_bytes % REC_BYTES == 0 and final_tok >= args.target_tokens) else 1
    finally:
        run_adb(adb, args.serial, ["shell", f"killall qwen4_android 2>/dev/null || true; rm -f {REMOTE_TRACE_PART}"])


if __name__ == "__main__":
    raise SystemExit(main())
