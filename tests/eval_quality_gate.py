#!/usr/bin/env python3
"""Automated Quality Gate Evaluation Harness for HEXA-SRV (qwen4-s25-v79).

Covers all 5 Rev 5.0 release gates against http://127.0.0.1:8765:
  1. Existing Math 31-tok probe (180 / 2.5 = 72 km/h)
  2. 20 deterministic math/logic prompts
  3. 20 Python/C coding prompts (12 executable Python unit-test tasks + 8 C/path/id tasks)
  4. 10 strict JSON tool-call prompts via POST /v1/chat/completions
  5. 5-turn multi-turn chat/code session (>= 1000 output tokens, loop detector, lambda_len)

Usage:
    python tests/eval_quality_gate.py --out results/baseline_quality_gate.json
    python tests/eval_quality_gate.py --baseline results/baseline_quality_gate.json --out results/m1_quality_gate.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def post_chat_sse(
    base_url: str,
    message: str,
    max_tokens: int,
    reset: bool = True,
    temp: float = 0.0,
    think: bool = False,
    timeout: float = 240.0,
) -> dict[str, Any]:
    payload = json.dumps({
        "message": message,
        "max_tokens": max_tokens,
        "temp": temp,
        "reset": reset,
        "think": think,
        "session_id": "",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    wall_s = time.monotonic() - t0

    text_parts: list[str] = []
    think_parts: list[str] = []
    tc_parts: list[str] = []
    done_ev: dict[str, Any] = {}
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        data_s = line[6:].strip()
        if not data_s:
            continue
        try:
            ev = json.loads(data_s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("done") is True:
            done_ev = ev
        else:
            if "t" in ev and isinstance(ev["t"], str):
                text_parts.append(ev["t"])
            if "think" in ev and isinstance(ev["think"], str):
                think_parts.append(ev["think"])
            if "tc" in ev and isinstance(ev["tc"], str):
                tc_parts.append(ev["tc"])

    return {
        "text": "".join(text_parts),
        "think": "".join(think_parts),
        "tc": "".join(tc_parts),
        "tokens": int(done_ev.get("tokens", 0)),
        "tok_s": float(done_ev.get("tok_s", 0.0)),
        "pos": int(done_ev.get("pos", 0)),
        "mem_avail_mb": int(done_ev.get("mem_avail_mb", 0)),
        "wall_s": round(wall_s, 3),
    }


def post_oai_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 160,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    timeout: float = 240.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": enable_thinking,
    }
    if tools is not None:
        body["tools"] = tools
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    wall_s = time.monotonic() - t0
    data = json.loads(raw)
    data["_wall_s"] = round(wall_s, 3)
    return data


# ---------------------------------------------------------------------------
# Graders & Loop Detection
# ---------------------------------------------------------------------------

def extract_numbers(text: str) -> list[str]:
    cleaned = text.replace(",", "")
    return re.findall(r"-?\d+(?:\.\d+)?", cleaned)


def match_numeric_answer(text: str, expected: str) -> bool:
    """Match expected numeric answer (prefers final line/sentence, falls back to exact token boundary)."""
    cleaned = text.replace(",", "").strip()
    # Try exact match near the end or after '=' / 'answer'
    pat = r"(?<![\d.])" + re.escape(expected) + r"(?![\d.])"
    if re.search(pat, cleaned):
        return True
    try:
        ev = float(expected)
        nums = [float(x) for x in extract_numbers(cleaned)]
        if nums and abs(nums[-1] - ev) < 1e-6:
            return True
    except ValueError:
        pass
    return False


def match_token_answer(text: str, expected: str) -> bool:
    return bool(re.search(r"\b" + re.escape(expected) + r"\b", text, re.IGNORECASE))


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_python_test(code: str, test_snippet: str, timeout: float = 5.0) -> tuple[bool, str]:
    full = f"{code}\n\n{test_snippet}\nprint('PASS_OK')\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full)
            tpath = tf.name
        res = subprocess.run(
            [sys.executable, tpath],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        Path(tpath).unlink(missing_ok=True)
        if res.returncode == 0 and "PASS_OK" in res.stdout:
            return True, "ok"
        err = (res.stderr or res.stdout).strip().splitlines()
        return False, (err[-1][:160] if err else f"rc={res.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:160]


def detect_repetition_loop(text: str) -> dict[str, Any]:
    """Detect degenerate repetition loops using consecutive n-gram/substring checks."""
    words = text.lower().split()
    has_loop = False
    reasons: list[str] = []

    # 1. Any 12-word sequence appearing >= 4 times
    if len(words) >= 48:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 11):
            ng = tuple(words[i:i + 12])
            c = counts.get(ng, 0) + 1
            counts[ng] = c
            if c >= 4:
                has_loop = True
                reasons.append(f"12-gram_x{c}: {' '.join(ng[:6])}...")
                break

    # 2. Trigram repetition ratio > 0.35 (for outputs >= 80 words)
    trigram_rep_ratio = 0.0
    if len(words) >= 80:
        tgs = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        uniq = len(set(tgs))
        trigram_rep_ratio = 1.0 - (uniq / max(1, len(tgs)))
        if trigram_rep_ratio > 0.35:
            has_loop = True
            reasons.append(f"trigram_rep={trigram_rep_ratio:.3f}")

    # 3. 40-char exact substring repeated >= 4 times consecutively
    m_sub = re.search(r"(.{40,120}?)\1{3,}", text, re.DOTALL)
    if m_sub:
        has_loop = True
        reasons.append("char_repeat_x4")

    return {
        "has_loop": has_loop,
        "trigram_rep_ratio": round(trigram_rep_ratio, 4),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Benchmark Suites
# ---------------------------------------------------------------------------

MATH_PROBE_PROMPT = (
    "A train travels 120 km in 1.5 hours and then 60 km in 1 hour. "
    "What is its average speed in km/h? Show steps briefly."
)

MATH_LOGIC_SUITE: list[dict[str, Any]] = [
    {"id": "m01", "prompt": "Compute 37 * 24. Give only the final number.", "ans": "888", "kind": "num"},
    {"id": "m02", "prompt": "Compute 1024 / 16 + 19 * 3. Give only the final number.", "ans": "121", "kind": "num"},
    {"id": "m03", "prompt": "What is 15% of 460? Give only the final number.", "ans": "69", "kind": "num"},
    {"id": "m04", "prompt": "Solve for x: 5x - 17 = 68. Give only the value of x.", "ans": "17", "kind": "num"},
    {"id": "m05", "prompt": "What is the remainder when 1000 is divided by 13? Give only the integer.", "ans": "12", "kind": "num"},
    {"id": "m06", "prompt": "How many ways can you choose 3 items from 8 items (8 choose 3)? Give only the integer.", "ans": "56", "kind": "num"},
    {"id": "m07", "prompt": "A rectangle has perimeter 54 cm and length 16 cm. What is its area in cm^2? Give only the integer.", "ans": "176", "kind": "num"},
    {"id": "m08", "prompt": "Sum of the first 20 positive integers (1+2+...+20)? Give only the integer.", "ans": "210", "kind": "num"},
    {"id": "m09", "prompt": "If 4 workers build a wall in 15 days, how many days do 6 workers take at the same rate? Give only the number.", "ans": "10", "kind": "num"},
    {"id": "m10", "prompt": "Convert 3.5 hours to seconds. Give only the integer.", "ans": "12600", "kind": "num"},
    {"id": "m11", "prompt": "What is 2^11 - 2^8? Give only the integer.", "ans": "1792", "kind": "num"},
    {"id": "m12", "prompt": "In a sequence where a_1=3 and a_{n+1}=2*a_n+1, what is a_5? Give only the integer.", "ans": "63", "kind": "num"},
    {"id": "m13", "prompt": "A shirt costs $80 after a 20% discount. What was the original price in dollars? Give only the integer.", "ans": "100", "kind": "num"},
    {"id": "m14", "prompt": "What is the greatest common divisor (GCD) of 84 and 126? Give only the integer.", "ans": "42", "kind": "num"},
    {"id": "m15", "prompt": "What is the least common multiple (LCM) of 12 and 18? Give only the integer.", "ans": "36", "kind": "num"},
    {"id": "m16", "prompt": "A right triangle has legs of length 9 and 12. What is the hypotenuse? Give only the integer.", "ans": "15", "kind": "num"},
    {"id": "m17", "prompt": "What is (17 * 19) mod 10? Give only the single digit.", "ans": "3", "kind": "num"},
    {"id": "m18", "prompt": "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is the youngest? Give only the name.", "ans": "Carol", "kind": "tok"},
    {"id": "m19", "prompt": "How many bits are needed to address 65536 distinct bytes? Give only the integer.", "ans": "16", "kind": "num"},
    {"id": "m20", "prompt": "If a file is 14092865536 bytes, starts with a single 4096-byte file header, and each expert is 1376256 bytes, how many experts are there? Give only the integer.", "ans": "10240", "kind": "num"},
]

CODING_SUITE: list[dict[str, Any]] = [
    # 12 Executable Python unit-test tasks
    {
        "id": "c01", "lang": "py",
        "prompt": "Write only a Python function `binary_search(arr, target)` that returns the index of target in sorted list arr, or -1 if missing. No explanation.",
        "test": "assert binary_search([1,3,5,7,9], 7)==3\nassert binary_search([1,3,5,7,9], 2)==-1\nassert binary_search([], 1)==-1\nassert binary_search([5], 5)==0",
    },
    {
        "id": "c02", "lang": "py",
        "prompt": "Write only a Python function `is_palindrome(s)` that returns True if string s is a palindrome ignoring case and non-alphanumeric characters. No explanation.",
        "test": "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True",
    },
    {
        "id": "c03", "lang": "py",
        "prompt": "Write only a Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs and returns them sorted. No explanation.",
        "test": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]",
    },
    {
        "id": "c04", "lang": "py",
        "prompt": "Write only a Python function `fib(n)` returning the n-th Fibonacci number iteratively with fib(0)=0, fib(1)=1. No explanation.",
        "test": "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(20)==6765",
    },
    {
        "id": "c05", "lang": "py",
        "prompt": "Write only a Python function `rle_encode(s)` performing run-length encoding like 'aaabbc' -> 'a3b2c1', empty -> ''. No explanation.",
        "test": "assert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('')==''\nassert rle_encode('a')=='a1'",
    },
    {
        "id": "c06", "lang": "py",
        "prompt": "Write only a Python function `align_up(n, alignment)` that rounds non-negative integer n up to the next multiple of power-of-two alignment. No explanation.",
        "test": "assert align_up(0, 4096)==0\nassert align_up(1, 4096)==4096\nassert align_up(4096, 4096)==4096\nassert align_up(5000, 64)==5056",
    },
    {
        "id": "c07", "lang": "py",
        "prompt": "Write only a Python function `balanced_parens(s)` returning True if (), [], {} in s are properly balanced and nested. No explanation.",
        "test": "assert balanced_parens('({[]})') is True\nassert balanced_parens('([)]') is False\nassert balanced_parens('(((') is False\nassert balanced_parens('') is True",
    },
    {
        "id": "c08", "lang": "py",
        "prompt": "Write only a Python function `clamp(x, lo, hi)` that clamps numeric x to [lo, hi]. No explanation.",
        "test": "assert clamp(5, 0, 10)==5 and clamp(-3, 0, 10)==0 and clamp(15, 0, 10)==10",
    },
    {
        "id": "c09", "lang": "py",
        "prompt": "Write only a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists into a single list. No explanation.",
        "test": "assert flatten([1,[2,[3,4],5],[]])==[1,2,3,4,5]\nassert flatten([])==[]",
    },
    {
        "id": "c10", "lang": "py",
        "prompt": "Write only a Python function `unique_preserve_order(items)` returning deduplicated elements keeping first occurrence order. No explanation.",
        "test": "assert unique_preserve_order([3,1,2,1,3,4])==[3,1,2,4]\nassert unique_preserve_order([])==[]",
    },
    {
        "id": "c11", "lang": "py",
        "prompt": "Write only a Python function `gcd(a, b)` using Euclid's algorithm returning non-negative GCD. No explanation.",
        "test": "assert gcd(84, 126)==42 and gcd(0, 7)==7 and gcd(-12, 18)==6",
    },
    {
        "id": "c12", "lang": "py",
        "prompt": "Write only a Python function `chunk_list(lst, size)` splitting lst into consecutive sublists of length up to size. No explanation.",
        "test": "assert chunk_list([1,2,3,4,5], 2)==[[1,2],[3,4],[5]]\nassert chunk_list([], 3)==[]",
    },
    # 8 C / literal path / exact identifier tasks
    {
        "id": "c13", "lang": "c_lit",
        "prompt": "Write a C function `q4_align4096_bytes` that rounds a `size_t n` up to a multiple of 4096 using bitwise ops. Reply with code only.",
        "literals": ["q4_align4096_bytes", "size_t", "4096", "4095"],
    },
    {
        "id": "c14", "lang": "c_lit",
        "prompt": "Write a C macro `HEX_CLAMP_I8(x)` clamping an int to [-127, 127]. Reply with code only.",
        "literals": ["HEX_CLAMP_I8", "-127", "127"],
    },
    {
        "id": "c15", "lang": "c_lit",
        "prompt": "Write the exact shell command to run `/data/local/tmp/qwen4_android` with `unset LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'` and `--dir /data/local/tmp/qwen4`. Reply with the command only.",
        "literals": ["unset LD_LIBRARY_PATH", "ADSP_LIBRARY_PATH", "/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp", "/data/local/tmp/qwen4_android", "/data/local/tmp/qwen4"],
    },
    {
        "id": "c16", "lang": "c_lit",
        "prompt": "Write a C struct named `q4_slot_hdr_t` with fields `uint32_t magic;`, `uint32_t layer_id;`, and `uint64_t file_off;`. Reply with code only.",
        "literals": ["q4_slot_hdr_t", "uint32_t", "magic", "layer_id", "uint64_t", "file_off"],
    },
    {
        "id": "c17", "lang": "c_lit",
        "prompt": "Write a C function `open_config_v2` that calls `open(\"/data/local/tmp/qwen4/config_v2.json\", O_RDONLY)` and returns the fd. Reply with code only.",
        "literals": ["open_config_v2", "/data/local/tmp/qwen4/config_v2.json", "O_RDONLY"],
    },
    {
        "id": "c18", "lang": "c_lit",
        "prompt": "Write a C function `q4_popcount_u64(uint64_t x)` returning `__builtin_popcountll(x)`. Reply with code only.",
        "literals": ["q4_popcount_u64", "uint64_t", "__builtin_popcountll"],
    },
    {
        "id": "c19", "lang": "c_lit",
        "prompt": "Write an ADB command targeting serial `R5CY204B9GB` to pull `/data/local/tmp/results/router_trace_v2.bin` to `results/router_trace_v2.bin`. Command only.",
        "literals": ["adb", "-s R5CY204B9GB", "pull", "/data/local/tmp/results/router_trace_v2.bin", "results/router_trace_v2.bin"],
    },
    {
        "id": "c20", "lang": "c_lit",
        "prompt": "Write a C function `q4_is_aligned_64(const void *p)` checking if `((uintptr_t)p & 63u) == 0`. Reply with code only.",
        "literals": ["q4_is_aligned_64", "uintptr_t", "63", "void *"],
    },
]

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_device_file",
            "description": "Read a file from the Android device filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_bytes": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ufs_bench",
            "description": "Run UFS 4.0 random O_DIRECT benchmark on a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "threads": {"type": "integer"},
                    "direct": {"type": "boolean"},
                },
                "required": ["file", "threads"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_server_config",
            "description": "Update HEXA-SRV runtime config.",
            "parameters": {
                "type": "object",
                "properties": {
                    "t2_mb": {"type": "integer"},
                    "verify_m": {"type": "integer"},
                    "pin_perf_cores": {"type": "boolean"},
                },
                "required": ["t2_mb", "verify_m"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_thermal_zone",
            "description": "Read thermal zone temperature on device.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["zone"],
            },
        },
    },
]

TOOL_CALL_SUITE: list[dict[str, Any]] = [
    {
        "id": "t01",
        "user": "Read the file /data/local/tmp/qwen4/qwen4_tok.bin with max_bytes 4096.",
        "name": "read_device_file",
        "args": {"path": "/data/local/tmp/qwen4/qwen4_tok.bin", "max_bytes": 4096},
    },
    {
        "id": "t02",
        "user": "Run UFS bench on /data/local/tmp/qwen4/qwen4_experts_q3.bin with 4 threads and direct true.",
        "name": "run_ufs_bench",
        "args": {"file": "/data/local/tmp/qwen4/qwen4_experts_q3.bin", "threads": 4, "direct": True},
    },
    {
        "id": "t03",
        "user": "Set server config to t2_mb 2560, verify_m 5, pin_perf_cores true.",
        "name": "set_server_config",
        "args": {"t2_mb": 2560, "verify_m": 5, "pin_perf_cores": True},
    },
    {
        "id": "t04",
        "user": "Check thermal zone thermal_zone12 in unit C.",
        "name": "check_thermal_zone",
        "args": {"zone": "thermal_zone12", "unit": "C"},
    },
    {
        "id": "t05",
        "user": "Read /data/local/tmp/hexa_srv.log with max_bytes 2048.",
        "name": "read_device_file",
        "args": {"path": "/data/local/tmp/hexa_srv.log", "max_bytes": 2048},
    },
    {
        "id": "t06",
        "user": "Run UFS bench on /data/local/tmp/qwen4/qwen4_engram.bin with 2 threads and direct true.",
        "name": "run_ufs_bench",
        "args": {"file": "/data/local/tmp/qwen4/qwen4_engram.bin", "threads": 2, "direct": True},
    },
    {
        "id": "t07",
        "user": "Configure the server with t2_mb 2048, verify_m 3, and pin_perf_cores false.",
        "name": "set_server_config",
        "args": {"t2_mb": 2048, "verify_m": 3, "pin_perf_cores": False},
    },
    {
        "id": "t08",
        "user": "Read /data/local/tmp/backup_stock/libqwen4_skel.so with max_bytes 1024.",
        "name": "read_device_file",
        "args": {"path": "/data/local/tmp/backup_stock/libqwen4_skel.so", "max_bytes": 1024},
    },
    {
        "id": "t09",
        "user": "Check thermal zone cpu-0-0 in unit C.",
        "name": "check_thermal_zone",
        "args": {"zone": "cpu-0-0", "unit": "C"},
    },
    {
        "id": "t10",
        "user": "Run UFS bench on /data/local/tmp/qwen4/qwen4_dense_q4.bin with 3 threads and direct false.",
        "name": "run_ufs_bench",
        "args": {"file": "/data/local/tmp/qwen4/qwen4_dense_q4.bin", "threads": 3, "direct": False},
    },
]

MULTITURN_PROMPTS = [
    "Explain how a lock-free single-producer single-consumer (SPSC) ring buffer works in C, focusing on memory ordering.",
    "Now write a complete C11 implementation of that SPSC ring buffer storing uint32_t items with power-of-two capacity.",
    "Add a helper function to push a batch of up to N items atomically and explain any cache-line false-sharing risk.",
    "Show how to unit-test that ring buffer with two pthreads checking FIFO order and zero lost items.",
    "Summarize the three most important edge cases when deploying this ring buffer on an ARM64 <-> DSP shared memory link.",
]


def parse_tool_call_from_response(resp: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    choices = resp.get("choices") or []
    if not choices:
        return None, "no_choices"
    msg = choices[0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    if isinstance(tcs, list) and tcs:
        fn = (tcs[0].get("function") or {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            return {"name": name, "arguments": raw_args}, "tool_calls"
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                return {"name": name, "arguments": parsed}, "tool_calls"
            except json.JSONDecodeError as exc:
                return None, f"bad_args_json:{exc}"
    content = msg.get("content") or ""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                return obj, "content_xml_fallback"
        except json.JSONDecodeError as exc:
            return None, f"bad_xml_json:{exc}"
    return None, "missing_tool_call"


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated quality gate harness for HEXA-SRV.")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="HEXA-SRV base URL")
    ap.add_argument("--out", default="results/quality_gate.json", help="Output JSON path")
    ap.add_argument("--baseline", default=None, help="Optional baseline JSON for relative pass@1 and lambda_len")
    ap.add_argument("--skip-multiturn", action="store_true", help="Skip 5-turn loop/length check")
    ap.add_argument("--quick", action="store_true", help="Run small subset for smoke testing")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    results: dict[str, Any] = {"url": url, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    status0 = http_get_json(f"{url}/v1/status")
    print(f"[STATUS] pre: loaded={status0.get('loaded')} npu={status0.get('npu_ready')} df2={status0.get('dflash2_ready')} slots={status0.get('ram_slots')}", flush=True)

    # 1. Math 31-tok probe
    print("\n=== 1. Math 31-tok Probe ===", flush=True)
    r_probe = post_chat_sse(url, MATH_PROBE_PROMPT, max_tokens=160, reset=True, temp=0.0, think=False)
    probe_ok = match_numeric_answer(r_probe["text"], "72")
    print(f"  probe: {'PASS' if probe_ok else 'FAIL'} | tok={r_probe['tokens']} tok/s={r_probe['tok_s']:.2f} | ans={r_probe['text'][:100]!r}", flush=True)
    results["math_probe"] = {
        "pass": probe_ok,
        "tokens": r_probe["tokens"],
        "tok_s": r_probe["tok_s"],
        "text": r_probe["text"],
    }

    # 2. Math / Logic Suite (20)
    math_items = MATH_LOGIC_SUITE[:4] if args.quick else MATH_LOGIC_SUITE
    print(f"\n=== 2. Math/Logic Suite ({len(math_items)}) ===", flush=True)
    math_rows = []
    for item in math_items:
        r = post_chat_sse(url, item["prompt"], max_tokens=160, reset=True, temp=0.0, think=False)
        ok = match_numeric_answer(r["text"], item["ans"]) if item["kind"] == "num" else match_token_answer(r["text"], item["ans"])
        print(f"  {item['id']}: {'PASS' if ok else 'FAIL'} (exp={item['ans']}) tok/s={r['tok_s']:.2f} | {r['text'].strip()[:70]!r}", flush=True)
        math_rows.append({"id": item["id"], "expected": item["ans"], "pass": ok, "tokens": r["tokens"], "tok_s": r["tok_s"], "text": r["text"]})
    results["math_logic"] = math_rows

    # 3. Coding Suite (20)
    code_items = CODING_SUITE[:4] if args.quick else CODING_SUITE
    print(f"\n=== 3. Coding Suite ({len(code_items)}) ===", flush=True)
    code_rows = []
    literal_typos = 0
    for item in code_items:
        r = post_chat_sse(url, item["prompt"], max_tokens=192, reset=True, temp=0.0, think=False)
        if item["lang"] == "py":
            code = extract_python_code(r["text"])
            ok, detail = run_python_test(code, item["test"])
        else:
            missing = [lit for lit in item["literals"] if lit not in r["text"]]
            ok = len(missing) == 0
            detail = "ok" if ok else f"missing={missing}"
            literal_typos += len(missing)
        print(f"  {item['id']} ({item['lang']}): {'PASS' if ok else 'FAIL'} [{detail}] tok/s={r['tok_s']:.2f}", flush=True)
        code_rows.append({"id": item["id"], "lang": item["lang"], "pass": ok, "detail": detail, "tokens": r["tokens"], "tok_s": r["tok_s"], "text": r["text"]})
    results["coding"] = code_rows

    # 4. Strict JSON Tool-Call Suite (10)
    tool_items = TOOL_CALL_SUITE[:3] if args.quick else TOOL_CALL_SUITE
    print(f"\n=== 4. Tool-Call JSON Suite ({len(tool_items)}) ===", flush=True)
    tool_rows = []
    tool_typos = 0
    for item in tool_items:
        resp = post_oai_completion(
            url,
            messages=[{"role": "user", "content": item["user"]}],
            tools=TOOL_SCHEMAS,
            max_tokens=160,
            temperature=0.0,
            enable_thinking=False,
        )
        parsed, src = parse_tool_call_from_response(resp)
        ok = False
        detail = src
        if parsed is not None:
            mismatches = []
            if parsed.get("name") != item["name"]:
                mismatches.append(f"name:{parsed.get('name')}!={item['name']}")
            p_args = parsed.get("arguments") or {}
            for k, v in item["args"].items():
                if k not in p_args:
                    mismatches.append(f"missing:{k}")
                elif type(p_args[k]) is not type(v) or p_args[k] != v:
                    mismatches.append(f"{k}:{p_args[k]!r}!={v!r}")
            ok = len(mismatches) == 0
            detail = f"{src}:ok" if ok else f"{src}:{';'.join(mismatches)}"
            if not ok:
                tool_typos += len(mismatches)
        print(f"  {item['id']}: {'PASS' if ok else 'FAIL'} [{detail}] wall={resp.get('_wall_s')}s", flush=True)
        tool_rows.append({"id": item["id"], "pass": ok, "detail": detail, "parsed": parsed, "wall_s": resp.get("_wall_s")})
    results["tool_json"] = tool_rows

    # 5. 5-Turn Multi-Turn Session
    mt_rows = []
    mt_total_tokens = 0
    mt_loops = 0
    if not args.skip_multiturn and not args.quick:
        print("\n=== 5. Multi-Turn Stability & Loop Session (5 turns) ===", flush=True)
        for ti, prompt in enumerate(MULTITURN_PROMPTS):
            r = post_chat_sse(url, prompt, max_tokens=260, reset=(ti == 0), temp=0.0, think=False)
            ld = detect_repetition_loop(r["text"])
            mt_total_tokens += r["tokens"]
            if ld["has_loop"]:
                mt_loops += 1
            print(f"  turn {ti+1}: tok={r['tokens']:3d} tok/s={r['tok_s']:.2f} loop={ld['has_loop']} tri_rep={ld['trigram_rep_ratio']:.3f}", flush=True)
            mt_rows.append({"turn": ti + 1, "tokens": r["tokens"], "tok_s": r["tok_s"], "loop": ld, "text": r["text"]})
    results["multiturn"] = mt_rows

    status_end = http_get_json(f"{url}/v1/status")
    results["status"] = status_end

    math_pass = sum(1 for r in math_rows if r["pass"])
    code_pass = sum(1 for r in code_rows if r["pass"])
    tool_pass = sum(1 for r in tool_rows if r["pass"])
    summary: dict[str, Any] = {
        "math_probe_pass": probe_ok,
        "math_logic_pass": math_pass,
        "math_logic_total": len(math_rows),
        "math_logic_pct": round(100.0 * math_pass / max(1, len(math_rows)), 2),
        "coding_pass": code_pass,
        "coding_total": len(code_rows),
        "coding_pct": round(100.0 * code_pass / max(1, len(code_rows)), 2),
        "coding_literal_typos": literal_typos,
        "tool_json_pass": tool_pass,
        "tool_json_total": len(tool_rows),
        "tool_json_pct": round(100.0 * tool_pass / max(1, len(tool_rows)), 2),
        "tool_mismatches": tool_typos,
        "multiturn_tokens": mt_total_tokens,
        "multiturn_loops": mt_loops,
        "avg_tok_s_math": round(sum(r["tok_s"] for r in math_rows) / max(1, len(math_rows)), 2),
        "avg_tok_s_code": round(sum(r["tok_s"] for r in code_rows) / max(1, len(code_rows)), 2),
        "cache_hit": status_end.get("cache_hit", 0.0),
        "dflash2_accept_pct": status_end.get("dflash2_accept_pct", 0.0),
        "ram_slots": status_end.get("ram_slots", 0),
        "mem_avail_mb": status_end.get("mem_avail_mb", 0),
        "kvswap_pages": status_end.get("kvswap_pages", 0),
        "dense_ms": status_end.get("dense_ms", 0.0),
        "moe_iow_ms": status_end.get("moe_iow_ms", 0.0),
        "moe_npu_ms": status_end.get("moe_npu_ms", 0.0),
    }

    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        bs = base.get("summary", {})
        if bs.get("math_logic_pass", 0) > 0:
            summary["math_rel_pct"] = round(100.0 * math_pass / bs["math_logic_pass"], 2)
        if bs.get("coding_pass", 0) > 0:
            summary["coding_rel_pct"] = round(100.0 * code_pass / bs["coding_pass"], 2)
        if bs.get("multiturn_tokens", 0) > 0 and mt_total_tokens > 0:
            summary["lambda_len"] = round(mt_total_tokens / bs["multiturn_tokens"], 3)

    results["summary"] = summary
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== QUALITY GATE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved report -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
