# Handoff Document — `hexagon-qwen4-s25` Checkpoint `v1.6`

**Date:** 2026-12-25  
**Repository:** `https://github.com/yuichi31/hexagon-qwen4-s25.git`  
**Active Branch:** `feat/stack3-planar-q2`  
**Checkpoint Tag:** `checkpoint-v1.6-usable-m4-hmx` (`836a3cd`)  
**Live Server State:** `STOPPED` cleanly (device `R5CY204B9GB` idle and cool)

---

## 1. Git Topology

| Ref | Commit | Status | Summary |
| :--- | :---: | :---: | :--- |
| `main` | `1343248` | origin | Base `v1.5-q3` (`Q3_g64`, 0-spill HVX `vrmpy`, DFlash2) |
| `feat/stack1-hw-ceiling` | `d2301e7` | pushed | Stack 1 (M1–M3): `Q4_OP_SET_POWER`, 6-core fused GDN conv1d, soak |
| `feat/stack2-cecar-ace-swift` | `4b512da` | pushed | Stack 2 (M4/M5): `CECAR`/`PSR` + `ACE` 80 KiB + Eq.4 + `MoE-Spec` + `EVICT` + Swift overlay + thinking budget |
| `feat/stack3-planar-q2` | `836a3cd` | pushed (HEAD) | Stack 3A `Q2_g32` stop-loss, HMX SDK `6.7.0.2` Probe B & Method 8 live verify, M5 Swift gate, Bug A fix (`B==2` NPU cap + HMX rail gating), base dense revert, `hexa-server.ps1` auto-forward & graceful stop |
| Tag `checkpoint-v1.6-usable-m4-hmx` | `836a3cd` | pushed | Annotated release checkpoint for the clean daily-driver build |

---

## 2. Hardware, Toolchain & On-Device Asset Inventory

### Target Device
- **Phone:** Unrooted Samsung Galaxy S25+ (`SM_S936B`, USB serial `R5CY204B9GB`)
- **SoC / Memory / Storage:** Snapdragon 8 Elite (`SM8750-AC`), Hexagon v79 CDSP, 12 GB LPDDR5X, UFS 4.0, One UI 8
- **Free `/data` space:** `~17 GB` free (`97%` used)

### Native Windows Build Toolchain (`scripts/build_all.ps1`)
- **MSYS2 Clang64:** `C:\msys64\clang64\bin` (compiles `src/qwen4_skel.c` → keeps **`HVX_VMEM_R29 = 90 <= 91`**)
- **Android NDK:** `27.3.13750724` (`aarch64-linux-android35`, `-march=armv8.4-a+fp16+i8mm+dotprod+bf16`)
- **Qualcomm Hexagon SDK:** `6.7.0.2` at `C:\Users\Huang Yun Qi\Desktop\Hexagon_SDK_WinNT_6.7.0.2\Hexagon_SDK\6.7.0.2` (`hexagon-clang.exe` `21.0.04`, zero installer needed; compiles `src/qwen4_hmx.c` + 4 `qhl_hmx` files separately and links them into `build/libqwen4_skel.so`)

### On-Device `/data/local/tmp/` Assets
- **`backup_stock/libqwen4_skel.so`** (`148,628 B`) — **Stock backup; NEVER overwrite**
- **`libqwen4_skel.so`** (`207,548 B`) — Active v79 skeleton (`HVX_VMEM_R29 = 90 <= 91`, HMX TU linked, HMX rail gated off when `g_hmx_gemm_enabled == 0`)
- **`qwen4_android`** (`644,944 B`) — Active ARM64 binary (`--usable`, `Q4_NPU_MOE_PAIRS=14` default, `B==2` cap `9`, `verify_m=3` honored, Stack 3A mixed-tier invariant)
- **`libtest_v79_verify_skel.so`** (`41,380 B`, `HVX_VMEM_R29 = 2`) & **`test_v79_verify`** (`15,872 B`) — Standalone guardrail harness including Method 7 (HMX Probe B) and Method 8 (live `32×64 × 64×64` FP16 HMX matmul)
- **`/data/local/tmp/qwen4/`**
  - **Active daily-driver:** `qwen4_experts_q3.bin` (`13G`, `Q4Q3G641`), `qwen4_dense_q4.bin` (`1.3G`, `Q4DENSE1`), `qwen4_ace.bin` (`80K`, `flags=0x1`), `qwen4_moecore_slots.bin` (`40K`), `qwen4_engram.bin` (`12G`), `qwen4_embed.bin` (`515M`), `qwen4_dflash2.bin` (`227M`), `qwen4_vision.bin` (`459M`), `qwen4_tok.bin` (`3.1M`)
  - **Unused / optional to delete (`~11 GB` recoverable):** `qwen4_experts_q2.bin` (`9.38 GiB`, `Q4Q2G321`, Stack 3A stop-loss), `qwen4_dense_swift_q4.bin` (`1.49 GB`, M5 Swift-Qwen4 overlay)

---

## 3. Milestone & Benchmark Summary

### Cross-Milestone Progression

| Milestone | Config | Math | Code | Real Typos | Tool JSON | Code tok/s | Cache Hit | `moe_iow` | Steady tok/s | Throttle Drop | Max Temp | Min RAM Avail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M3** (Stack 1 Exit) | `Q3_g64`, 6T / 3.3 GB | `20/20` | `20/20` | `0` | `8/10` | `7.99` | `81.8%` | `14.2–19.6 ms` | `4.65` | `26.0%` | — | `956 MB` |
| **M4** (Stack 2) | `Q3_g64`, `--usable` 4T / 2 GB + M4 | `19/20` | `20/20` | `0` | `8/10` | `8.27` | `91.2%` | `10.4–15.9 ms` | **`5.19`** | `23.04%` | `71.4°C` | `1,094 MB` |
| **Stack 3A** *(Stop-Loss)* | `Q3` T1 + `Q2` T2, `--usable` + M4 | `19/20` | `17/20` | `0` | `8/10` | `7.81` | `91.7%` | `3.38 ms` | *(skipped)* | — | — | `1,260 MB` |
| **M5 Swift** | `Q3_g64`, `--usable` + M4 + Swift | **`20/20`** | `19/20`* | `0` | `8/10` | **`8.41`** | **`92.6%`** | **`8.2–13.7 ms`** | `4.76` | **`15.13%`** | **`64.5°C`** | **`1,103 MB`** |
| **v1.6 Checkpoint** *(Current)* | `Q3_g64`, base dense, `--usable` + M4, Bug A fixed (`PAIRS=14/9`, HMX rail off) | *(base)* | *(base)* | `0` | **`10/10`** | **`8.70–9.53`** (`c01`) | **`91.8–93.7%`** | **`10.6–16.2 ms`** | *(burst-verified)* | — | — | **`1,209–1,238 MB`** |

*\*`c13` in M5 Swift emitted valid `(4096 - 1)` instead of literal `4095`.*

### Bug A Before/After 6-Number Breakdown (`c01` & Back-to-Back `turn 1`)

| Run | Mode | `tok/s` | `dense_ms` | `moe_npu_ms` | `moe_t2c_ms` | `moe_iow_ms` | `df2_accept` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c01` before** | CLI `M=3`, `PAIRS=24` | `10.77` | `18.5` | `10.5` | `14.6` | `29.7` | `84.3%` |
| **`c01` after** | CLI `M=3`, `PAIRS=14` | `9.53` | `24.4` | **`3.0`** | `21.9` | `28.2` | `79.5%` |
| **`turn 1` before** | CLI `M=2`, uncapped `54` | `6.36` | `40.2` | `32.4` | `26.0` | `15.4` | `64.1%` |
| **`turn 1 #3` after** | CLI `M=2`, `PAIRS=9` *(warm)* | **`7.71`** | `34.4` | **`8.8`** | `33.8` | `16.0` | `71.6%` |
| **`turn 1` before** | `HEXA-SRV` M5 `EVICT` | `4.41` | `59.4` | **`66.25`** | — | `10.8` | `34.3%` |
| **`c01` after** | `HEXA-SRV` base `EVICT` | **`8.70`** | `32.56` | **`2.04`** | — | `12.82` | `76.7%` |
| **`turn 1 #1` after** | `HEXA-SRV` base `EVICT` | **`6.29`** | `48.30` | **`4.01`** | — | `16.23` | `35.4%` |
| **`turn 1 #2` after** | `HEXA-SRV` base `EVICT` | **`6.52`** | `46.79` | **`6.93`** | — | `10.62` | `37.7%` |

---

## 4. Key Technical Findings & Decisions

1. **`src/qwen4_batch.h` Overlap Audit (Confirmed Asynchronous):**
   - `npu_run_moe_batch_submit_ex` (`src/qwen4_engine.c:2875`), `io_pool_start_raw` (`src/qwen4_batch.h:5590`), and `cpu_pool_run(f1a_cpu_moe_worker)` (`src/qwen4_batch.h:5705`) execute concurrently.
   - `moe_iow + moe_t2c == tw_dt + spec_wait_s` (mutually exclusive partition of CPU+IO wall time), and `moe_npu` (`p_moe_npu_s`, `src/qwen4_batch.h:5737–5740`) logs **only the exposed tail wait** in `npu_run_moe_batch_finish()` — i.e., `max(0, T_npu - (t2c + iow))`.
   - Sweep on `turn 1` (`M=3`): `PAIRS=24` (`moe_npu=16.2 ms`, sum `64.2 ms`), `PAIRS=18` (`9.5 ms`, sum `58.6 ms`), **`PAIRS=14` (`2.3 ms`, sum `56.3 ms` — optimal)**, `PAIRS=10` (`0.1 ms`, sum `62.9 ms`).
   - `B == 2` previously bypassed the pair cap and jumped to uncapped `54` whenever `EVICT` contracted `M = 3 → 2`. Fixed to `(s_npu_moe_pairs * 2 + 1) / 3 = 9` pairs (`src/qwen4_batch.h:5502–5509`).

2. **Hexagon v79 HMX Unlocked on Unrooted One UI 8:**
   - **Probe B (`--hmx-probe`):** `invoke_rc=0x0`, `vtcm_ok=1`, `hmx_pwr_rc=0x0`, `lock_api=1` (legacy `HAP_compute_res_hmx_lock`), `lock_rc=0x0`.
   - **Method 8 (`--hmx-matmul`, `32×64 × 64×64` FP16 via `qhl_hmx`):** `invoke_rc=0x0`, `lock_rc=0x0`, **`max_abs_err=0.00780`**, **`snr_db=73.17 dB`**, **`ticks=75`** (`3.9 µs` @ 19.2 MHz).
   - **Zero-spill integration:** `src/qwen4_hmx.c` is compiled separately with Qualcomm `hexagon-clang 21.0.04 -mv79 -mhmx` and linked with MSYS2's `build/qwen4_skel.o`, keeping `HVX_VMEM_R29 = 90 <= 91`.
   - **Currently gated off (`g_hmx_gemm_enabled = 0`) + rail powered down:** Single-threaded scalar Q4→FP16 dequant in `q4_hmx_q4_gemm_large` stalled `M=39` prefill to `31.99s` (vs `0.28s` HVX). `q4_hmx_is_enabled()` prevents powering on HMX or changing VTCM `single_page` settings while disabled.

3. **Stack 3A (`Q2_g32`) Stop-Loss:**
   - Fixed mixed-tier fd/format routing (`src/qwen4_batch.h`), honored `verify_m=3` (`src/qwen4_serve.h:649`), and fixed Q3 BF16 scale/bias dequant in `src/pack_q2_from_q4.c` (expert 0 verify `cos=0.94438`).
   - Cut `moe_iow` from `14.68 → 3.38 ms`, but hit the Rev 5.0 quality floor stop-loss: coding dropped `20/20 → 17/20` (`85%` < `95%`), math probe failed (`80 km/h` vs `72 km/h`), and code tok/s slowed (`7.81` vs `8.27`). Held on `Q3_g64`.

4. **M5 (`Swift-Qwen4-35B-A3B`) Trade-Off:**
   - Streamed 235 dense tensors via HTTP Range (`scripts/pack_swift_dense.py --hf-repo ukisai/Swift-Qwen4-35B-A3B --alpha 1.0`, `replaced=150`).
   - Hit `20/20` math (`105.26%` rel) and concise thinking (`311–505 chars`), but reverted to base `qwen4_dense_q4.bin` to restore **`10/10` Tool JSON (`0` mismatches)** vs `8/10`.

---

## 5. Working Copy-Paste Commands (PowerShell 5.1)

### Daily-Driver Server (Tested from Any Directory)
- **Start:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" -Action start -Serial R5CY204B9GB -Experts qwen4_experts_q3.bin -Usable -M4
  ```
- **Status:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" -Action status -Serial R5CY204B9GB
  ```
- **Stop cleanly (sends `POST /v1/stop` before `pkill`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" -Action stop -Serial R5CY204B9GB
  ```

### Build & Verify Commands
- **Full build (`libqwen4_skel.so` + `qwen4_android`, enforces `HVX_VMEM_R29 <= 91`):**
  ```powershell
  Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"; & .\scripts\build_all.ps1 -SkipLib
  ```
- **ARM64 only (fast `~12s`):**
  ```powershell
  Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"; & .\scripts\build_all.ps1 -SkipSkel -SkipLib
  ```
- **HMX Method 8 live test on S25+:**
  ```powershell
  adb -s R5CY204B9GB shell "unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'; timeout 20 /data/local/tmp/test_v79_verify --hmx-matmul"
  ```

---

## 6. Non-Negotiable Guardrails & Gotchas
- **NEVER** overwrite `/data/local/tmp/backup_stock/libqwen4_skel.so`.
- **NEVER** set `LD_LIBRARY_PATH=/vendor/lib64`; always run with `unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'`.
- **ALWAYS** verify `HVX_VMEM_R29 <= 91` on `build/qwen4_skel.o` after any DSP edit.
- **NEVER** uninstall/reinstall `org.hexagonqwen4.hexa` APK (preserves keystore & chats).
- **ALWAYS** send `POST /v1/stop` (or use `hexa-server.ps1 -Action stop`) before killing `qwen4_android` so `/dev/cdsprpc` does not hang; wrap standalone DSP probes in `timeout 20`.
- **PowerShell 5.1:** No `&&` or `||`; quote `"-march=..."`. After `adb push` of an executable, always `chmod +x` on device.

---

## 7. Recommended Next Steps
1. **Priority 1 — Biggest Speedup (`dense_ms = 32–48 ms/tok` is now #1 bottleneck):** HVX-vectorize (and multi-thread) Q4→FP16 dequantization in `src/qwen4_hmx.c`, flip `g_hmx_gemm_enabled = 1`, and extend HMX offload to batched dense `Q4_GEMM` decode projections. Only run a full 10-min thermal soak after real HMX dense compute is enabled.
2. **Priority 2 — Optional Phone Storage Cleanup (`~11 GB`):** Remove unused `/data/local/tmp/qwen4/qwen4_experts_q2.bin` (`9.38 GiB`) and `/data/local/tmp/qwen4/qwen4_dense_swift_q4.bin` (`1.49 GB`) if not needed.
3. **Priority 3 — Optional:** Test a Swift `--alpha 0.5` blend if you want shorter thinking chains while keeping `10/10` Tool JSON, and merge `feat/stack3-planar-q2` into `main` when satisfied.
