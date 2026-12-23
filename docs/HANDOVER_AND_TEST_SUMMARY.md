# Handover & Test Summary — `qwen4-s25-v79` (Rev 4.0)

**Date:** 2026-12-24  
**Workspace:** `c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25`  
**Target Hardware:** Samsung Galaxy S25+ (`SM_S936B`, USB serial `R5CY204B9GB`, Snapdragon 8 Elite `SM8750-AC`, Hexagon v79, 12 GB LPDDR5X, UFS 4.0, One UI 8, unrooted)  
**Model:** Unpruned `Qwen/Qwen4-35B-A3B` (`256` experts/layer, `40` layers, `20B` Engram, `0%` expert pruning)  
**Upstream Base:** `yuichi31/hexagon-qwen4-s25` `origin/main` @ `d7fc419` (`v1.3`, 0 newer upstream commits)

---

## 1. Executive Summary & Current Deployed State

- **Active Default Format:** **Linear Planar `Q3_g64 MSE`** (`Q4Q3G641`, `1,376,256 B/expert`, **`14,092,865,536 B` / `13.13 GiB`** total, auto-resolved first by `q4_resolve_experts_file()`).
- **Speculative Decoding:** **`DFlash2`** (`qwen4_dflash2.bin`, `227.4 MiB` + `10.0 MiB` BF16 KV, `tap_mode=3`, NEON sliding KV, 4-state atomic rollback) with **adaptive `M = 3..5`** (`ema_accept >= 0.85 -> M=5`, `>= 0.78 -> M=4`, else `M=3`).
- **Hexagon v79 Dispatch:** `Q4_OP_MOE_Q3_BATCH = 17` with fused Q4 `shared_expert` (`Q4_MOE_EXP_IS_Q4`), `1x`-DDR-read batched `exec_moe_q3_down_q3_one` (row-outer loop), and **`HVX_VMEM_R29 = 88`** (`0` new spills vs stock `88`, limit `<= 91`).
- **Elastic Tier-2 RAM Pool:** Raised default ceiling to **`2560 MB` server / `2048 MB` APK** with automatic safety floor (`min_avail_mb = 750 MB` server / `950 MB` APK). Observed live peak: **`2,520 MB` Tier-2 (`1,920` slots) → `3,480` total RAM slots (`4.46 GiB` = `87.0` experts/layer)** with `kvswap_pages = 0`.
- **Signed Offline APK Ready:** [Hexa.apk](file:///c:/Users/Huang%20Yun%20Qi/Desktop/qwen4s25p/hexagon-qwen4-s25/android/build/Hexa.apk) (`v1.5-q3`, `versionCode=5`, **`881.2 KB`**, v3 signature verified; embeds `libhexa_engine.so` `599.3 KB` + `libqwen4_skel.so` `181.6 KB`). Not installed over the existing APK on-device to preserve saved in-app chats (different signing key).
- **Live Server:** `qwen4_android` running on `127.0.0.1:8765` (`npu_ready: true`, `dflash2_ready: true`, `dflash2_verify_m: 5`, `ram_slots: 2952`, `kvswap_pages: 0`).
- **Storage State:** `/data` has **`28G` free (`94%` used)** — `qwen4_experts.bin` (`Q4_g64`) is no longer present on device; `/data/local/tmp/backup_stock/libqwen4_skel.so` (`148,628 B`) is untouched.

---

## 2. Master Test Summary Across All Forks

### 2.1 End-to-End S25+ Inference Benchmarks

| Fork / Profile | Expert Size | RAM Slots (T1+T2) | Math 31-tok (`M=3`) | Prose (`M=3`) | Code | 1K Essay (`M=3`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stock Baseline** (`Q4_0`, MTP-2) | `16.88 GiB` | `1,347` (`33.7R`) | — | `6.16 tok/s` | `~6–7 tok/s` | — | `cache_hit: 59.2%`, `mtp_accept: 89.7%` |
| **Phase 1–2** (`Q4_g64` + `DFlash2` + `CSV` opt-in) | `16.88 GiB` | `2,096` (`52.4R`) | — | **`12.82 tok/s`** (`94.0%` hit) | `7.89 tok/s` (`M=4`) | `5.96 tok/s` (`84.7%` hit) | Baseline `HVX_VMEM_R29 = 88` |
| **Phase 3 `EXL3-MCG3`** (`Q4_EXL3_NPU=0`, CPU-routed) | `11.41 GiB` (`-32.4%`) | `3,080` (`77.0R`) | `7.71 tok/s` (`RC=0`) | `9.28 tok/s` (`93.8%` hit) | `6.84 tok/s` (`M=4`) | `4.53 tok/s` (`93.3%` hit) | `moe_t2c=51.1ms`, `moe_iow=20.6–21.7ms` |
| **Phase 3 `EXL3-MCG3`** (`Q4_EXL3_NPU=1`, Dual-Chip HVX) | `11.41 GiB` (`-32.4%`) | `3,080` (`77.0R`) | `2.10 tok/s` | `1.59 tok/s` | `2.11 tok/s` (`M=4`) | — | Trellis+FWHT compute-bound (`moe_npu=358–500ms/tok`) |
| **`Q3_g64 MSE` v1** (`T2=1500`, `k=8`) | **`13.13 GiB` (`-22.2%`)** | `2,664` (`66.6R`) | `9.28 tok/s` (`72 km/h`, `82.7%` hit, `moe_npu=6.5ms`) | `8.91 tok/s` (`94.0%` hit, `moe_npu=25.9ms`, `df2=43.1%`) | `8.32` (`M=3`) / `8.84` (`M=4`, **`+12%`**) / **`8.95`** (`M=5`, **`+13.4%`**) / `8.58` (`M=6`) | **`7.16 tok/s` (`+20.1%` vs Q4)** (`87.7%` hit, `moe_npu=13.8ms`) | `dflash2` `90–91%` accept on Code `M=4–5` |
| **`Q3_g64 MSE` v2** (A1+A2+A3, `T2=2560`, `k=8`) | **`13.13 GiB` (`-22.2%`)** | **`2,568–3,240`** | **`10.07 tok/s`** (`72 km/h`, **`+8.5%`** vs v1, `moe_npu=6.9ms`) | `7.27 tok/s`* (`94.7%` hit, `moe_npu=22.9ms`) | `7.41 tok/s`* (`M=5`, `84.1%` hit, `moe_iow=64.9ms`) | — | Default auto-detected `qwen4_experts_q3.bin` |
| **`Q3_g64 MSE` v2 + `--top-k 6`** (`T2=2560`) | **`13.13 GiB` (`-22.2%`)** | **`3,432–3,480`** (`87.0R`) | `8.15 tok/s`* (`90.7%` hit) | `7.67 tok/s`* (`95.3%` hit, `moe_iow=22.0ms`) | **`8.27 tok/s`** (`M=5`, **`+11.6%` vs k=8**, `moe_iow=43.5ms`, **`-33%` I/O**) | — | Relaxes `k=8 → k=6` |

*\*Back-to-back runs in one shell pass showed thermal throttling on later runs (`dense` rose from `19.5 ms` → `31–40 ms`, `lm_head` from `4.3 ms` → `6.5–7.7 ms`). Compare adjacent `Code M=5` (`k=8`: `7.41` vs `top-k 6`: `8.27`) for the true apples-to-apples delta.*

### 2.2 Live `HEXA-SRV` Verification (`127.0.0.1:8765`, `Q3_g64 MSE` v2 Default)

| Turn | Prompt | `tok_s` | `cache_hit` | `dflash2_accept_pct` | `ram_slots` | `mem_avail_mb` | `kvswap_pages` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1** (cold) | `binary_search(arr, target)` | `7.83 tok/s` | `72.5%` | `62.8%` | `2,952` (`1560+1392`) | `916` | `0` |
| **Turn 2** (warm) | Type hints + 3 unit tests | **`8.20 tok/s`** | **`76.7%`** | **`68.4%`** | `2,952` (`1560+1392`) | `1,073` | `0` |

### 2.3 Batch 0 — Gate 1–3 Hardware Reality Check (`results/gate3_sim_report.txt`)

Why the Rev 4.0 paper projections (`~18–24 tok/s` Phase 2, `~36–43 tok/s` Phase 3) didn't materialize on real hardware:

| Assumption | Rev 4.0 Paper Spec | Measured on S25+ | Impact |
| :--- | :---: | :---: | :--- |
| **Router locality (`87R`, `M=3`)** | `< 80 MB/round` misses | **`385.2 MB/round`** (`64.7%` unique hit, `6,074`-tok real trace) | **4.8× higher misses** — Gate 3 flagged `FALLBACK Profile A: flat route` |
| **Concurrent UFS 4.0 `O_DIRECT`** | `3.0 GB/s` | **`2.14 GB/s`** | **-29%** I/O bandwidth |
| **`EXL3-MCG3` HVX throughput** | Memory-bound (~`0.5 ms/exp`) | **Compute-bound (`8.0–9.0 ms/exp`)** | Replaced by `Q3_g64 MSE` (`55×` faster NPU: `6.5 ms/tok`) |
| **Real Gate-3 roofline (`65R`, `M=3`)** | `~27–36 tok/s` | **`8.9 tok/s`** | **Our live `Q3_g64` (`8.91–10.07 tok/s`) matches the physical roofline.** |

### 2.4 Unit, Guardrail & Quality Probes

| Test | Platform | Key Metrics | Verdict |
| :--- | :--- | :--- | :---: |
| **`scratch/q3_quality_probe.py`** | Host | `EXL3-MCG3`: `gate=0.98296`, `up=0.98308`, `down=0.98476`<br>**`Q3_g64 MSE`**: `gate=0.98656`, `up=0.98683`, `down=0.98730`, `out_y=0.96881`<br>`Q3_g32 MSE`: `gate=0.98814`, `up=0.98831`, `down=0.98855`, `out_y=0.97226` | `Q3_g64` beats `EXL3-MCG3` in cosine similarity |
| **`test_exl3_golden`** | ARM64 (S25+) | `B=1: 1.218 ms/exp`, `B=3: 0.870`, `B=6: 0.911`, `cos=0.99999976–78`, `max_abs_err=0.0006269` | PASS |
| **`test_v79_verify` method 4 (`EXL3`)** | Hexagon v79 (1T) | `M=1: 8.014 ms`, `M=3: 8.975 ms`, `max_abs_err=0.000000` | PASS (too slow for MoE) |
| **`test_q3_golden`** | Host scalar | `B=1,3,6`: `max_abs_err=0.000000`, `cos=1.00000000` | PASS |
| **`test_q3_golden`** | ARM64 `vusdotq_s32` | `B=1: 0.374 ms/exp` (`cos=0.999932`), `B=3: 0.524 ms/exp` (`cos=0.999926`), `B=6: 0.656 ms/exp` (`cos=0.999913`) | **PASS** (1.4–3.3× faster than EXL3) |
| **`test_v79_verify` method 5 (`Q3_g64`)** | Hexagon v79 `vrmpy` (1T) | `M=1: 1.784 ms`, `M=3: 2.675 ms`, `M=4: 3.012 ms`, `M=5: 3.440 ms`, `M=6: 4.189 ms` (`cos=0.99991–93`) | **PASS** (bit-exact to ARM64) |
| **Pack `qwen4_experts_q3.bin`** | S25+ (6T) | `10,240` experts → **`14,092,865,536 B`** in `65.7 s` (`155.9 exp/s`) | **PASS** (exact byte count) |
| **Math 31-tok quality gate** | S25+ `Q3_g64` | `120+60=180 km`, `1.5+1=2.5 h`, `180 ÷ 2.5 = 72 km/h` | **PASS** |
| **Spill check (`build_hex.sh`)** | Hexagon v79 clang | `build/libqwen4_skel.so` (`185,928 B`): **`HVX_VMEM_R29 = 88`** | **PASS** (`0` new spills vs stock `88`) |
| **APK sign & verify** | Windows JDK 25 / SDK 35 | `android/build/Hexa.apk` (`881.2 KB`, v3 scheme, 1 signer) | **PASS** |

---

## 3. Repository & On-Device Inventory

### Modified Files (`git status`)
- `src/q4_npu_cmd.h` — `Q4_OP_MOE_Q3_BATCH = 17`, `Q4_Q3_SLAB_BYTES`, `Q4_MOE_EXP_IS_Q4`
- `src/qwen4_skel.c` — `JOB_MOE_Q3_GU = 39`, `JOB_MOE_Q3_DOWN = 40`, zero-spill `q3_down_tile4` / `exec_moe_q3_down_q3_one` (row-outer 1x-DDR-read) / `exec_moe_q3_down_q4_one`, plus `EXL3` HVX fallback
- `src/qwen4_engine.c` — `Q4Q3G641` auto-detect, `q4_resolve_experts_file()` prefers `qwen4_experts_q3.bin`, `exp_fmt` routing
- `src/qwen4_batch.h` — `Q3` CPU routing (`vusdotq_s32`), fused Q4 `sh_exp` + Tier-1 `Q3` batch, macro guard
- `src/qwen4_serve.h` & `src/qwen4_openai.h` — adaptive `DFlash2` `M=3..5`, Tier-2 defaults (`2560 MB` server / `2048 MB` APK)
- `scripts/hexa-server.sh` — updated `--t2-mb 2560 --verify-m 5`
- `android/AndroidManifest.xml` — bumped to `versionCode="5"`, `versionName="1.5-q3"`
- `src/ufs_bench.c`, `.gitignore`

### Key New Files
- `src/qwen4_q3_g64.h`, `src/pack_q3_from_q4.c`, `tests/test_q3_golden.c`
- `src/test_v79_verify.c`, `src/test_v79_verify_skel.c` (methods 3/4/5)
- `src/qwen4_exl3_mcg3.h`, `src/qwen4_dflash2.h`, `src/qwen4_rollback4.h`, `src/qwen4_csv_decode.h`
- `scripts/hexa-server.ps1`, `android/build_apk.ps1`, `scripts/build_hex.sh`
- `results/gate3_sim_report.txt`, `results/router_trace.bin`, `results/baseline_sweep*.json`

### On-Device Inventory (`/data/local/tmp`, `28G` free on `/data`)
- `/data/local/tmp/backup_stock/libqwen4_skel.so` — `145K` (`148,628 B`, **NEVER overwrite**)
- `/data/local/tmp/libqwen4_skel.so` — `182K` (`185,928 B`, `HVX_VMEM_R29 = 88`)
- `/data/local/tmp/qwen4_android` — `600K` (`614,176 B`, running on `:8765`)
- `/data/local/tmp/qwen4/qwen4_experts_q3.bin` — `13G` (`14,092,865,536 B`, active default)
- `/data/local/tmp/qwen4/qwen4_engram.bin` — `12G`
- `/data/local/tmp/qwen4/qwen4_dense_q4.bin` — `1.3G`
- `/data/local/tmp/qwen4/qwen4_embed.bin` — `515M`
- `/data/local/tmp/qwen4/qwen4_vision.bin` — `459M`
- `/data/local/tmp/qwen4/qwen4_dflash2.bin` — `227M`
- `/data/local/tmp/qwen4/qwen4_csv_centroids.bin` — `17M`
- `/data/local/tmp/qwen4/qwen4_mtp_*.bin` — `589M` total (kept as fallback when `--no-dflash2`)
- `/data/local/tmp/qwen4/qwen4_tok.bin` — `3.1M`

---

## 4. Hard Constraints & Known Gotchas

- **Hexagon v79 `-mhvx-ieee-fp` bug:** `Q6_Wsf_vcvt_Vhf` returns `0.0` on live S25+. Always use `Q6_Vqf32` or pure-integer bit ops; avoid `Vhf`/`Vqf16`.
- **HVX spill guardrail:** Run `scripts/build_hex.sh` after every `qwen4_skel.c` edit and keep `HVX_VMEM_R29 <= 91` (`88` current). Avoid keeping `HVX_Vector` values live across `noinline` calls (use pure-scalar helpers like `exec_moe_q3_down_q3_one`).
- **Environment on device:** Never set `LD_LIBRARY_PATH=/vendor/lib64`; always run `unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'`.
- **WSL2 RAM limit:** `.wslconfig` is set to `memory=1GB, swap=0` (backup at `C:\Users\Huang Yun Qi\.wslconfig.bak`) to avoid `HCS/ERROR_NO_SYSTEM_RESOURCES`.
- **APK signing key:** `android/build/Hexa.apk` uses a different local keystore than the originally installed `v1.2`. Installing requires uninstalling `org.hexagonqwen4.hexa` first (which clears saved in-app chats).

---

## 5. Windows PowerShell Operations Runbook

### Rebuild Everything
```powershell
# Hexagon v79 skeleton + ARM64 binary + JNI shared lib (WSL2)
wsl bash -c "set -e; cd '/mnt/c/Users/Huang Yun Qi/Desktop/qwen4s25p/hexagon-qwen4-s25'; bash scripts/build_hex.sh src/qwen4_skel.c build/qwen4_skel.o build/libqwen4_skel.so libqwen4_skel.so; /home/huang_yun_qi/opt/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -DQ4_HAS_HEXAGON_NPU -pthread src/qwen4_engine.c -lm -ldl -o build/qwen4_android; /home/huang_yun_qi/opt/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -DQ4_HAS_HEXAGON_NPU -DHEXA_LIB -fPIC -shared -pthread src/qwen4_engine.c -lm -ldl -o build/libhexa_engine.so"

# Standalone signed APK (v1.5-q3)
powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build_apk.ps1"
```

### Manage Live Server (`127.0.0.1:8765`)
```powershell
powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" start -Serial R5CY204B9GB
powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" status -Serial R5CY204B9GB
powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\scripts\hexa-server.ps1" stop -Serial R5CY204B9GB
```

### Optional Replace Installed APK (`v1.5-q3`)
```powershell
adb -s R5CY204B9GB uninstall org.hexagonqwen4.hexa
adb -s R5CY204B9GB install "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build\Hexa.apk"
```

### Optional Future Work
1. **Default `--top-k 6` option** if you prefer `+11.6%` speed / `-33%` UFS I/O on code over strict `k=8`.
2. **Planar `Q2_g32`** (`~2.5 bpw`, native `vrmpy` + `vusdot`, no trellis) to push RAM residency to `~110R` if chasing maximum `k=8` tok/s at lower math/code accuracy.
3. **10-minute thermal soak** via `scripts/thermal_soak.py` to quantify steady-state sustained clocks on One UI 8.
4. **Optional cleanup:** `qwen4_mtp_*.bin` (`589M`) can be removed if you never intend to run `--no-dflash2`.
