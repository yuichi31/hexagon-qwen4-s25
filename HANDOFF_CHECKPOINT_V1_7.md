# Handoff Document — `hexagon-qwen4-s25` Checkpoint `v1.7` (`feat/fast-wins-15tok`)

**Date:** 2026-12-25  
**Repository:** `https://github.com/yuichi31/hexagon-qwen4-s25.git`  
**Active Branch:** `feat/fast-wins-15tok` (base code commit `9692aed`, pushed to `origin`)  
**Safety Tags:** `flight-stable` (`28b4db2`, pushed), `checkpoint-v1.6-usable-m4-hmx` (`836a3cd`, pushed)  
**Model:** **Qwen4-35B-A3B-OBLITERATED** (`qwen4_dense_q4.bin` + `qwen4_experts_q3.bin` + `qwen4_dflash2.bin`, NO Q2, NO Swift overlay)  
**Live Device State (`R5CY204B9GB`):** CLI daemon `STOPPED`; updated `Hexa.apk` (`9692aed`) installed & live-verified; USB currently disconnected/idle.

---

## 1. Git Topology

| Ref | Commit | Status | Summary |
| :--- | :---: | :---: | :--- |
| `main` | `1343248` | origin | Base `v1.5-q3` (`Q3_g64`, 0-spill HVX `vrmpy`, DFlash2) |
| `feat/stack1-hw-ceiling` | `d2301e7` | pushed | Stack 1 (M1–M3): `Q4_OP_SET_POWER`, 6-core fused GDN conv1d, soak |
| `feat/stack2-cecar-ace-swift` | `4b512da` | pushed | Stack 2 (M4/M5): `CECAR`/`PSR` + `ACE` 80 KiB + Eq.4 + `MoE-Spec` + `EVICT` + Swift overlay |
| `feat/stack3-planar-q2` | `cbdcf6e` | pushed | Stack 3A `Q2_g32` stop-loss, HMX Probe B/Method 8, Bug A fix (`28b4db2`), `HANDOFF_CHECKPOINT_V1_6.md` |
| Tag `flight-stable` | `28b4db2` | pushed | Pre-sprint rollback anchor |
| `feat/fast-wins-15tok` (1/2) | `2b4ba4e` | pushed | DFlash2 `tap_mode`/`reset` sync, odd-`B` dense 1×-read, EVICT `< 0.65` gate, `ace_rel` pruner |
| **`feat/fast-wins-15tok` (code)** | **`9692aed`** | **pushed** | **NPU ratio `0.35`, adaptive `M=6`, async PLE `B<=6`, DFlash2 NEON/batch, `10/10` Tool JSON fixes, `/v1/status` breakdown, Hexa APK JNI fix** |

---

## 2. Current Device & Asset Inventory (`R5CY204B9GB`, Galaxy S25+ SM-S936B)

- **Storage Hygiene Completed:** Deleted unused `qwen4_experts_q2.bin` (`9.38 GiB`) and `qwen4_dense_swift_q4.bin` (`1.49 GB`). `/data` free space restored from **`17 GB` (`97%`) → `27 GB` (`95%`)**.
- **Active Binaries on Device:**
  - `/data/local/tmp/backup_stock/libqwen4_skel.so` (`148,628 B`) — **Stock backup; NEVER overwrite**
  - `/data/local/tmp/libqwen4_skel.so` (`207,548 B`) — Untouched v79 skeleton (`HVX_VMEM_R29 = 90 <= 91`, HMX TU linked, `g_hmx_gemm_enabled = 0`)
  - `/data/local/tmp/qwen4_android` (`650,096 B`) — Built from `9692aed` (`chmod +x`)
  - **Installed App:** `org.hexagonqwen4.hexa` (`android/build/Hexa.apk`, `897.2 KB`, embedding `libhexa_engine.so` `610,464 B` + `libqwen4_skel.so` `207,548 B`) — launches directly into all `v1.7` settings via `startServerNative` (`src/qwen4_serve.h:3179`).
- **Active Weights in `/data/local/tmp/qwen4/`:**
  - `qwen4_dense_q4.bin` (`1.3G`), `qwen4_experts_q3.bin` (`13G`, auto-selected by default), `qwen4_dflash2.bin` (`227M`), `qwen4_ace.bin` (`80K`), `qwen4_moecore_slots.bin` (`40K`), `qwen4_engram.bin` (`12G`), `qwen4_embed.bin` (`515M`), `qwen4_vision.bin` (`459M`), `qwen4_tok.bin` (`3.1M`), `qwen4_csv_centroids.bin` (`17M`, unused — `CSV-Decode` stays OFF).

---

## 3. What Was Fixed & Shipped (`v1.6 → v1.7`)

1. **HEXA-SRV DFlash2 Acceptance Cliff Fixed (`35.4–37.7% → 58.7–62.9%` on `turn 1`, `76.7% → 100.0%` on `c01`):**
   - Synced global `g_df2_tap_mode = 3` alongside `g_srv.df2.tap_mode = 3` in `src/qwen4_serve.h` (CLI A/B proved **+15.1 pp** from tapping `[20,24,28,32,36]` `attn_hc` instead of `[19,23,27,31,35]` `mlp_hc`).
   - Added missing `q4_dflash2_reset(&g_srv.df2)` across `if (reset)`, session switches, `max_seq` overflow, state loads, and delete/rewind paths.
   - Raised prefill tap cap `32 → 512`, captured taps in macro prefill (`src/qwen4_batch.h`), and inlined `q4_chat_effort()` into `ids[]` when `sys_prompt` is empty for exact RoPE alignment.
2. **Dense `M=2 → M=3` Odd-`B` Double-Read Bug Fixed (`-44%` `dense_ms` on `c01`):**
   - In `src/qwen4_batch.h`, padded `pack_xq_pairs_par` to `n_pairs = (B + 1) / 2` and added a single-pass 3-pair (`B=5,6`) `i8mm` loop with `Q4_I8MM_STORE_SAFE`, eliminating the second full weight-matrix read for odd `B=3,5`.
   - Verified server flags active: `--npu-hc` **ON**, `--npu-gemm-out` **ON**, `CSV-Decode` **OFF**.
3. **Ratio-Based `npu_pair_cap` (`s_npu_moe_ratio = 0.35f` locked):**
   - Replaced fixed `PAIRS=14` in `src/qwen4_batch.h` with `Q4_NPU_MOE_RATIO` (default `0.35f`, keeping `Q4_NPU_MOE_PAIRS` as explicit override), cutting exposed NPU tail wait on `turn 1` from `9–26 ms/tok` down to **`0.86–0.99 ms/tok`**.
4. **Adaptive `M = 6` + Async PLE Prefetch `B <= 6`:**
   - Updated `q4_evict_choose_m` in `src/qwen4_routing.h`: `ema_accept >= 0.90 -> 6`, `>= 0.85 -> 5`, `>= 0.68 -> 4`, else `3`; EVICT contraction strictly gated behind `ema_accept < 0.65`. (`M = 6` is the exact ABI/VTCM limit of `libqwen4_skel.so` — all 6 NPU decode ops clamp `B <= 6` and `q4_moe_batch_exp_t.w[6]` is 6 floats.)
   - Extended async Layer-1 Engram prefetch (`ple_e_buf[6]`, `row_ids[6]`) from `B <= 4` to `B <= 6` in `src/qwen4_engine.c` & `src/qwen4_batch.h` → `ple_ms = 0.00`.
5. **DFlash2 NEON & Batching + Full `/v1/status` Breakdown:**
   - Vectorized `df2_fc_gemm_slice` (NEON + 1× weight read for `B <= 8`) and batched `k_proj`/`v_proj` in `q4_dflash2_ingest_ctx` (`src/qwen4_dflash2.h`). Verified DFlash2 uses all 6 threads (`df2_threads: 6`).
   - Exposed `lm_head_ms`, `draft_ms`, `la_state_ms`, `hc_ms`, `la_proj_ms`, `fa_proj_ms`, `fa_attn_ms`, `router_ms`, `sh_exp_ms`, `ple_ms`, `other_ms`, `npu_hc`, `npu_gemm_out`, `csv_decode`, `df2_threads` in `GET /v1/status`.
6. **Tool JSON `10/10` Root-Cause Fixes (`ace_rel=0.55, ace_min_k=5, M=6`):**
   - Accepted `"function"` as fallback for `"name"` in `oai_parse_tool_call_json` (`src/qwen4_openai.h`).
   - Bounded `spec_tail_ram_only` to natural `top-32` (`raw_logits[i] >= z_top32`) with clean fallback (`src/qwen4_routing.h`, `tests/test_routing_m4.c`).
   - Scaled `max_ufs_miss` by `+2` when `B >= 5` (`src/qwen4_batch.h`).
7. **Hexa APK JNI Bug Fixed:**
   - `scripts/build_all.ps1:210` previously passed `-DHEXA_LIB` instead of `-DHEXA_JNI_LIB`, causing `UnsatisfiedLinkError` on `startServerNative`. Fixed to `-DHEXA_JNI_LIB` + `-llog`, wired `v1.7` defaults into `startServerNative` (`t2_mb=2048` with `950 MB` elastic floor, `verify_m=6`, `tap_mode=3`, `cecar+ace+ace_rel=0.55+spec_tail_ram_only+evict`), rebuilt & installed `Hexa.apk`.

---

## 4. Benchmark Summary (`v1.6` vs `v1.7`)

### Before / After Comparison (Base Q4 Dense + Q3 Experts)

| Mode / Run | Prompt | tok/s | `dense_ms` | `moe_npu` | `moe_t2c` | `moe_iow` | `lm_head` | `draft` | `la_state` | `df2_acc` | `k_eff` | `t01–t10` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1.6 Baseline** | `c01` | `8.70` | `32.56` | `2.04` | — | `12.82` | — | — | — | `76.7%` | — | `10/10` |
| **v1.6 Baseline** | `turn 1` | `6.29–6.52` | `46.79–48.30` | `4.01–6.93` | — | `10.62–16.23` | — | — | — | `35.4–37.7%` | — | `10/10` |
| **v1.7 CLI (cool sweep)** | `c01` | **`16.08`** | **`17.13`** | `2.13` | `18.99` | `12.51` | `3.66` | `5.46` | `2.25` | **`100.0%`** | `6.96` | — |
| **v1.7 CLI (cool sweep)** | `turn1_#1 / #2` | **`11.68 / 12.51`** | **`27.22 / 27.99`** | **`0.92 / 0.86`** | `28.77 / 26.19` | `8.00 / 4.09` | `5.53 / 5.61` | `9.63 / 9.89` | `4.90 / 5.10` | **`59.1 / 62.9%`** | `6.96–7.05` | — |
| **v1.7 CLI (locked gate)** | `math_probe` | `13.16` | `20.21` | `2.03` | `22.39` | `17.07` | `4.11` | `6.78` | `3.06` | `89.7%` | `7.35` | — |
| **v1.7 CLI (locked gate)** | `c01` | **`15.76`** | `19.26` | **`0.52`** | `21.21` | `8.85` | `3.90` | `6.52` | `3.55` | **`100.0%`** | `7.20` | **`10/10`** |
| **v1.7 CLI (locked gate)** | `turn1_#1 / #2` | **`10.93 / 10.95`** | `30.48 / 32.63` | **`0.99 / 0.92`** | `30.54 / 29.78` | `6.57 / 3.89` | `6.27 / 6.52` | `10.66 / 11.42` | `5.73 / 6.27` | `58.7 / 59.8%` | `7.02–7.14` | **`10/10`** |
| **v1.7 Hexa APK (warm)** | `c01` | **`12.23`** | `19.97` | **`0.71`** | `29.25` | `16.44` | `4.77` | `7.69` | `3.90` | **`100.0%`** | `7.10` | *(app)* |
| **v1.7 Hexa APK (warm)** | `turn1_#1 / #2` | `7.42 / 6.07` | `38.87 / 49.57` | **`0.06 / 0.07`** | `48.54 / 58.67` | `10.92 / 7.63` | `10.53 / 13.96` | `18.01 / 24.74` | `9.50 / 12.88` | `62.4 / 58.7%` | `6.91–7.07` | *(app)* |

### Rejected / Gated-Off Ablations (Do Not Re-Test Blindly)
- **`CSV-Decode`:** Confirmed **17× slower** on `lm_head_ms` (`3.66 → 66.37 ms/tok` on `c01`, `5.61 → 95.11 ms/tok` on `turn1_#2`; `12.51 → 4.44 tok/s`). Keep **OFF**.
- **HMX (`src/qwen4_hmx.c`):** Method 8 (`test_v79_verify --hmx-matmul`) passes live (`snr_db=73.17`, `ticks=65`), but `g_hmx_gemm_enabled` remains `0` because `q4_hmx_q4_gemm_large` gates out `B < 16` decode and uses scalar Q4→FP16 dequant.
- **`ace_rel = 0.75, ace_min_k = 4`:** Dropped `t01–t10` to `9/10` (`t05` miss) and slowed `turn 1` due to NPU imbalance; locked at **`ace_rel = 0.55, ace_min_k = 5`** (`10/10` Tool JSON).

---

## 5. Hexa Android App Architecture & Engine Contract

The UI is completely decoupled from the inference engine over **localhost HTTP/1.1 + SSE (`http://127.0.0.1:8765`)**:

- **Lifecycle (`EngineService.java` → `libhexa_engine.so`):** Foreground `dataSync` service extracts `assets/libqwen4_skel.so` to `filesDir`, resolves `modelDir` (`/data/local/tmp/qwen4` fallback), checks if `127.0.0.1:8765/health` is already alive (so CLI daemons take precedence), otherwise loads `libhexa_engine.so` and runs JNI `startServerNative(8765, modelDir, skelDir, stateDir)` on a background thread.
- **HTTP/SSE Endpoints (`src/qwen4_serve.h` ↔ `HexaClient.java`):**
  - `GET /v1/status` (and `/health`): readiness, `loaded/loading/busy`, `tok_s`, `pos/max_seq`, `mem_avail_mb`, `cache_hit`, `dflash2_ready/verify_m/accept_pct`, `cecar/ace/k_eff`, and full per-stage ms breakdown (`dense_ms`, `moe_npu_ms`, `moe_t2c_ms`, `moe_iow_ms`, `lm_head_ms`, `draft_ms`, `la_state_ms`, etc.).
  - `POST /v1/chat`: SSE stream of `status`, `think`, `t`, `tc`, `tc_end:true`, `done:true` (`tokens`, `tok_s`, `pos`, `mem_avail_mb`), `error`.
  - `POST /v1/chat/completions`: OpenAI-compatible endpoint.
  - `POST /v1/stop` (atomic abort), `/v1/reset`, `/v1/unload`, `/v1/title`.
  - `POST /v1/state/save`, `/v1/state/load`, `/v1/state/delete`, `/v1/state/rewind` (`.q4st` + `.kvlog` checkpoints in `files/states/`).
  - `POST /v1/mtp`, `/v1/mode`, `/v1/loop`, `/v1/model`.
- **Agent/Tool Loop (`MainActivity.java` + `AgentTools.java`):** Client composes tool schemas (`web`, `files`, `shell` via Shizuku) into turn-1 `system` prompt, buffers `tc` chunks until `tc_end:true`, executes tools locally (with approval dialog for writes/shell), and loops back with `role="tool"`, `reset=false` up to `MAX_TOOL_ROUNDS = 6`.
- **UI Build Notes:** Currently zero Gradle/AndroidX — built via `aapt2 + javac + d8 + zipalign + apksigner` (`android/build_apk.ps1`). Any UI rewrite must preserve package name `org.hexagonqwen4.hexa`, `android/debug.keystore`, `android:extractNativeLibs="true"`, `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, `libhexa_engine.so`, and `assets/libqwen4_skel.so`.

---

## 6. Working Commands (PowerShell 5.1)

- **Start CLI HEXA-SRV (locked `v1.7` defaults: 6T, `t2=2560`, `M=6`, `ratio=0.35`, `ace_rel=0.55`, `tap_mode=3`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" -Action start -Serial R5CY204B9GB -Experts qwen4_experts_q3.bin -M4
  ```
- **Stop CLI HEXA-SRV cleanly:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" -Action stop -Serial R5CY204B9GB
  ```
- **Build ARM64 CLI + `libhexa_engine.so` (fast, skips DSP skel):**
  ```powershell
  Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"; & .\scripts\build_all.ps1 -SkipSkel
  ```
- **Rebuild & install Hexa APK (preserves keystore & chats via `-r`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build_apk.ps1"
  adb -s R5CY204B9GB install -r "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build\Hexa.apk"
  ```
- **Host routing unit test:**
  ```powershell
  Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"; C:\msys64\clang64\bin\clang.exe -O2 -Wall -Wextra -Isrc tests/test_routing_m4.c -lm -o build/test_routing_m4.exe; if ($LASTEXITCODE -eq 0) { .\build\test_routing_m4.exe results/router_trace.bin }
  ```

---

## 7. Guardrails & Next Priorities

### Non-Negotiable Guardrails
- **NEVER** overwrite `/data/local/tmp/backup_stock/libqwen4_skel.so` or uninstall `org.hexagonqwen4.hexa` (always `adb install -r`).
- **ALWAYS** keep `HVX_VMEM_R29 <= 91` on `build/qwen4_skel.o` (`90` today) and follow v79 errata (`Q6_Wsf_vcvt_Vhf`/`Vhf`/`Vqf16` banned; normalize `v.sf = v.qf32` `NG-ISA-11`; non-zero 256 B HMX bias `0x00003C00` `NG-ISA-04`; 64 B `Q6_dccleaninva_A` + `syncht`; `K <= 1024`; self-yield `< 10s`).
- **ALWAYS** send `POST /v1/stop` (`hexa-server.ps1 -Action stop`) before killing `qwen4_android`.

### Next Bottlenecks & Recommended Work
Where every ms/tok currently goes on `turn1_#2` (`12.51 tok/s` = `79.9 ms/tok` total):
- **`dense_ms = 27.99 ms/tok` (35%)** — #1 bottleneck (`hc`, `la_proj`, `la_state=5.10`, `fa_proj`, `fa_attn`). Next win: tune `Q4_OUT_NPU_PCT` / `g_adapt_*` splits for 6T or HVX `vrmpy` dense offload for `B=2..6` (reserve HVX-vectorized HMX in `src/qwen4_hmx.c` for `M >= 16` prefill).
- **`moe_t2c_ms = 26.19 ms/tok` (33%)** — #2 bottleneck (CPU Q3 expert compute; NPU is nearly hidden at `0.86 ms/tok` and `iow = 4.09 ms/tok`).
- **`draft_ms = 9.89 ms/tok` (12%)** — #3 bottleneck (DFlash2 5-layer Q8 CPU draft + `lm_head` candidate top-16).
- **UI Polish:** Parse the new `dflash2_*` / `k_eff` / timing breakdown fields in `HexaClient.Status` for a live HUD/stats pill, and throttle streaming markdown re-renders so the UI thread stays off `cpu0..5`.
