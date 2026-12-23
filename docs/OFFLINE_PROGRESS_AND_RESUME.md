# Offline Progress & PowerShell Resume Runbook (`qwen4-s25-v79`, Rev 4.0)

This document summarizes everything built and host-verified offline while the Galaxy S25+ was disconnected and WSL2 was unavailable, every explicit `TODO(...)` filler marker awaiting hardware or Hugging Face shards, and exact **Windows PowerShell** commands to resume.

## 1. Non-Negotiable Constraints Preserved
- `src/qwen4_skel.c`: **UNTOUCHED** (`0` lines changed — per `AGENTS.md`, modify only after `test_v79_verify` passes on S25+).
- `src/qwen4_engine.c` + `src/qwen4_batch.h`: **Only 14 lines added**, strictly opt-in `--router-trace <path>` (default OFF, zero runtime overhead when `NULL`).
- `LD_LIBRARY_PATH=/vendor/lib64`: **Never set** in any script; all remote commands use `ADSP_LIBRARY_PATH="/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"`.
- Zero expert pruning (`256` experts, full `k=8`) and exact target distribution preserved in `DFlash2`, `CSV-Decode`, and `4-state rollback`.

## 2. File Inventory & Verification Status

| Stage | File | Purpose | Offline Verification |
| --- | --- | --- | --- |
| Batch 0.2 | `scripts/baseline_sweep.py` | Non-destructive ADB sweep (`--cache-mb 2048`, `--t2-mb 1400..1600`, `--threads 6`, `--npu-hc`, `--npu-gemm-out`), logs `/v1/status`, `/proc/meminfo`, `VmRSS/VmHWM` | `--dry-run` verified |
| Batch 0.3 | `src/ufs_bench.c` | Extended with `--file`, `--size-mb`, `--concurrent-dram-threads`, and `1728 / 1536 / 1152 / 4 KB` `O_DIRECT` random reads | Source ready (needs Android NDK compile) |
| Batch 0.3 | `src/dual_pu_ufs_skel.c` | Standalone Hexagon v79 HVX-128B DRAM BW probe skeleton (DCVS_v3 turbo, 6 HVX threads, `>= 64 MB` rpcmem stream) | Source ready (needs WSL2 `hexagonv79` clang + 0-spill check) |
| Batch 0.3 | `src/dual_pu_ufs_bench.c` | Combined Gate 1 & 2 host harness: CDSP caps + solo CPU/NPU/UFS + **concurrent Dual-PU DRAM + UFS `O_DIRECT`** | Source ready (needs Android NDK compile) |
| Batch 0.4 | `src/qwen4_engine.c`, `src/qwen4_batch.h` | 14-line opt-in `--router-trace <path>` binary logger (`[N_tok, 40, 8]` `uint8`) | `git diff` verified |
| Batch 0.4 | `scripts/sim_wtinylfu.py` | Exact round-level `W-TinyLFU` simulator (`65, 75, 87, 100, 121` R x `M=2,3,4,6`, global elastic or per-layer pool, Gate 3 verdict) | `--synthetic 2000` verified |
| Phase 1 | `scripts/pack_dflash2.py` | `RadixArk/Qwen4-35B-A3B-Dflash2` -> `Q4DFL201` packer (`W4_g64` attn/MLP, `Q8_g64` `fc`/codebooks, `BF16` norms/conv) | `--synthetic-test` roundtrip verified |
| Phase 1 | `src/qwen4_rollback4.h` | Complete 4-state atomic rollback (GDN A/B BF16 double-buffer + L2 replay, `conv1d` rings + PLE, QSA 4-tok tail, `DFlash2` KV ring) | `test_offline_suite.exe` PASS |
| Phase 1 | `src/qwen4_dflash2.h` | `DFlash2` runtime scaffold (layers `[19, 23, 27, 31, 35]`, 2048-tok sliding KV, adaptive `M`, bilinear `CandidateSelector`, lossless rejection sampler) | `test_offline_suite.exe` PASS |
| Phase 1 | `scripts/verify_parity.py` | Automated Phase 1 Exit Gate harness (`max_abs_err <= 2e-2`, `cosine >= 0.9999`) | `--self-test` verified |
| Phase 2 | `src/test_v79_verify_skel.c`, `src/test_v79_verify.c` | Standalone 1-layer Hexagon v79 `M=1..6` guardrail binary (`assert max_abs_err < 1e-3`) | `test_v79_verify_host.exe` PASS (`M=1,3,4,6`) |
| Phase 2 | `scripts/build_csv_centroids.py` | Offline K-means++ centroids/radii builder for `CSV-Decode` (`Q4CSVD01`) | `--synthetic-test` verified (`100%` exact top-20) |
| Phase 2 | `src/qwen4_csv_decode.h` | Certified exact `top_k=20` output layer using Cauchy-Schwarz cluster pruning | `test_offline_suite.exe` PASS (`10/10` exact, `85.6%` pruned) |
| Phase 3 | `scripts/pack_exl3_mcg3.py` | Streaming shard repacker for `0xSero/Qwen4-35B-A3B-EXL3-MCG3` (`Q4EXL301`, `4 KiB` `O_DIRECT` aligned, `mcg=0xCBAC1FED`) | `--synthetic-test` verified |
| Phase 3 | `src/qwen4_exl3_mcg3.h` | `MCG3` 3-bit trellis unpacker + FWHT-128 involution + HVX template + idle DCVS power helper | `test_offline_suite.exe` PASS (`FWHT err=2.38e-07`) |
| Phase 3 | `scripts/thermal_soak.py` | 10-min passive chat + code soak harness polling `/v1/status`, `/proc/meminfo`, thermal zones | `--dry-run` verified |
| Tests | `tests/test_offline_suite.c` | Host C unit test suite covering Phases 1, 2, and 3 headers | MinGW `gcc -O2 -Wall -Wextra` PASS |

## 3. Explicit `TODO(...)` Fillers Pending Hardware / Checkpoints
1. `TODO(dflash2-hf-names)` (`scripts/pack_dflash2.py`): Run `--inspect <hf_dir>` on downloaded `RadixArk/Qwen4-35B-A3B-Dflash2` safetensors to confirm exact tensor names/shapes.
2. `TODO(dflash2-conv-spec)` (`src/qwen4_dflash2.h`): Match exact `GroupedDynamicCausalConv` dynamic gating/group layout from HF `modeling_dflash2.py`.
3. `TODO(phase1-logit-endpoint)` (`scripts/verify_parity.py`): Expose `/v1/verify_logits` on `HEXA-SRV` when integrating `qwen4_dflash2.h` into `qwen4_serve.h`.
4. `TODO(v79-vtcm-dma)` (`src/test_v79_verify_skel.c`): Upgrade scalar-clean baseline to L2FETCH/VTCM 8 MiB ping-pong HVX micro-GEMM once baseline passes on S25+.
5. `TODO(csv-lm-head-load)` (`scripts/build_csv_centroids.py`): Plug in dequantized `Q4_0` `lm_head` reader from `qwen4_dense_q4.bin` on WSL2.
6. `TODO(exl3-hf-layout)` (`scripts/pack_exl3_mcg3.py`): Inspect real `0xSero/Qwen4-35B-A3B-EXL3-MCG3` shards via `--inspect <dir>`.
7. `TODO(exl3-ref-parity)` (`src/qwen4_exl3_mcg3.h`): Cross-check exact `mcg` trellis window extraction & bit masks against `turboderp-org/exllamav3` `reconstruct.cu` / PyTorch.
8. `TODO(exl3-hvx-kernel)` (`src/qwen4_exl3_mcg3.h`): Vectorize MCG decode + FWHT-128 using HVX-128B intrinsics with 0 spills.

## 4. PowerShell Resume Runbook (When You Return With Your S25+)

### A. Fix WSL2 Memory Limit & Verify Device Connection
```powershell
@"
[wsl2]
memory=4GB
swap=4GB
"@ | Set-Content -Path "$env:USERPROFILE\.wslconfig" -Encoding ASCII

wsl --shutdown
wsl -e bash -lc "echo WSL_OK; clang --version | head -n 1"
adb devices
```

### B. Install Android NDK r27d in WSL2 (No `sudo` Needed)
```powershell
wsl -e bash -lc 'curl -L -o /tmp/android-ndk-r27d-linux.zip https://dl.google.com/android/repository/android-ndk-r27d-linux.zip && mkdir -p ~/opt && unzip -q /tmp/android-ndk-r27d-linux.zip -d ~/opt && rm /tmp/android-ndk-r27d-linux.zip && echo '\''export PATH="$HOME/opt/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"'\'' >> ~/.bashrc'
```

### C. Compile Stock + Gate 1/2 Binaries & Verify 0 HVX Spills
```powershell
wsl -e bash -lc '
set -e
export PATH="$HOME/opt/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"
cd "/mnt/c/Users/Huang Yun Qi/Desktop/qwen4s25p/hexagon-qwen4-s25"
mkdir -p build

# Stock skeleton + 0-spill check
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra -c src/qwen4_skel.c -o build/qwen4_skel.o
ld.lld -shared -T src/hexagon_skel.lds -soname libqwen4_skel.so -o build/libqwen4_skel.so build/qwen4_skel.o
llvm-objdump -d build/qwen4_skel.o | grep -E "vmem\(r29" | wc -l

# Gate 1/2 probe skeleton + 0-spill check
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra -c src/dual_pu_ufs_skel.c -o build/dual_pu_ufs_skel.o
ld.lld -shared -T src/hexagon_skel.lds -soname libdual_pu_ufs_skel.so -o build/libdual_pu_ufs_skel.so build/dual_pu_ufs_skel.o
llvm-objdump -d build/dual_pu_ufs_skel.o | grep -E "vmem\(r29" | wc -l

# Android ARM64 binaries
aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -Wall -Wextra src/qwen4_engine.c -lm -ldl -o build/qwen4_android
aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -Wall -Wextra src/dual_pu_ufs_bench.c -lm -ldl -pthread -o build/dual_pu_ufs_bench
aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -Wall -Wextra src/ufs_bench.c -lm -pthread -o build/ufs_bench
'
```

### D. Push & Run Batch 0 (Steps 1–3)
```powershell
Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"
adb push build\libqwen4_skel.so build\qwen4_android build\libdual_pu_ufs_skel.so build\dual_pu_ufs_bench build\ufs_bench /data/local/tmp/
adb forward tcp:8765 tcp:8765

# Step 2: Baseline sweep
python scripts\baseline_sweep.py --inspect-only
python scripts\baseline_sweep.py --quick --out results\baseline_sweep.json

# Step 3: Gate 1 & 2 concurrent Dual-PU DRAM + UFS O_DIRECT probe
adb shell "chmod +x /data/local/tmp/dual_pu_ufs_bench /data/local/tmp/ufs_bench && ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' /data/local/tmp/dual_pu_ufs_bench --duration 5"
```

### E. Capture 20K-Token Trace & Run Gate 3 Simulator (Step 4)
Once you provide your real chat/code prompt corpus, launch `qwen4_android` with `--router-trace /data/local/tmp/router_trace.bin`, pull it back, and run:
```powershell
adb pull /data/local/tmp/router_trace.bin results\router_trace.bin
python scripts\sim_wtinylfu.py --trace results\router_trace.bin --dram-bw 46.0 --ufs-bw 3.0
```
