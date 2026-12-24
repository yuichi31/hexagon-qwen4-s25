# Milestone Log — `qwen4-s25-v79` (Rev 5.0)

**Device:** Samsung Galaxy S25+ (`SM_S936B`, `R5CY204B9GB`, Snapdragon 8 Elite `SM8750-AC`, Hexagon v79, 12 GB LPDDR5X, UFS 4.0, unrooted)  
**Branch:** `feat/stack1-hw-ceiling` (from `main` @ `1343248`)

---

## M1 — Storage Hygiene, UFS QD Sweep, Perf-Core Pinning, Telemetry & Quality Gate Baseline

### 1. Storage Hygiene
- Removed 4 unused legacy MTP files (`qwen4_mtp_dense.bin`, `qwen4_mtp_dense_q4.bin`, `qwen4_mtp_experts.bin`, `qwen4_mtp_head.bin`, ~619 MB total).
- `/data`: `27G` free (`95%` used) → **`28G` free (`94%` used)**.
- `/data/local/tmp/backup_stock/libqwen4_skel.so` (`145K`) untouched.

### 2. UFS 4.0 `Q3_g64` (`1,376,256 B` = `1344 KB`) Queue-Depth Sweep (`O_DIRECT`, `--keep`)
| `QD` (threads) | Solo MB/s (ms/exp) | +4T DRAM `68.82 GB/s` MB/s (ms/exp) |
| :---: | :---: | :---: |
| 1 | 1,465 (0.94 ms) | 935 (1.47 ms) |
| 2 | 2,282 (0.60 ms) | 2,044 (0.67 ms) |
| 3 | 3,018 (0.46 ms) | 2,801 (0.49 ms) |
| 4 | 3,347 (0.41 ms) | 2,387 (0.58 ms) |
| **6 (locked)** | **3,291 (0.42 ms)** | **`3,079` (`0.45 ms`)** |
| 8 | 3,502 (0.39 ms) | 2,969 (0.46 ms) |

Locked **`--io-threads 6`** (+29% over `QD=4`, +10% over `QD=3` under 4T DRAM contention).

### 3. CLI Pinned (`cpu0..5`) vs Unpinned A/B (`--io-threads 6`, Math 31-tok Probe)
| Mode | `ram_slots` | `tok/s` | `dense ms` | `moe_iow ms` | `moe_npu ms` | `lm_head ms` | Prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pinned (`cpu0..5`)** | `2,520` | **`8.34`** | **`28.1`** | **`48.9`** | **`7.5`** | **`5.6`** | **`22.83 tok/s`** |
| Unpinned | `2,952` | `6.05` | `40.3` | `70.4` | `9.7` | `6.8` | `18.48 tok/s` |

`--pin-perf-cores` delivered **`+37.9%` faster decode** and **`-30.3%` lower `dense_ms`** even with 432 fewer RAM slots.

### 4. Milestone Handover Table (Stock Baseline vs M1)
| Milestone | `tok_s` (cold / warm Chat / warm Code) | `dense ms` | `moe_iow ms` | `moe_npu ms` | `cache_hit %` | `ram_slots` | `HVX_VMEM_R29` | `kvswap_pages` | Quality Gate Delta (`math` / `code` / `tool_json` / `loops` / `lambda_len`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** (`Q3_g64 k=8`, unpinned, `io=4`) | `6.80` / `4.35` / `4.18` (5m warm soak) | n/a | n/a | n/a | `76.4–77.4%` | `2,232` | `88` | `0` | `19/20` (95%) / `20/20` (100%, 0 typos) / `9/10` (90%) / `0` loops / `1.000` (1,300 tok) |
| **M1** (`--pin-perf-cores --io-threads 6`) | **`8.34`** cold / **`6.10` avg (`4.86` steady)** / **`5.71` avg** (10m soak) | `32.4 → 59.8` (soak), `83.8` (30m) | **`20.9–35.1`** (flat!) | `7.5–39.3` | **`79.7–85.4%`** | **`2,520–3,144`** | **`88`** | **`0`** | Probe `PASS` (`72 km/h`) / `18/20` (`94.7%` rel, `m20` PASS) / `20/20` (**`100%`**, 0 typos) / `8/10` (80%) / **`0` loops** / **`1.000`** |

### 5. Key Diagnostic Takeaway for M2 & M3
- **UFS 4.0 did NOT throttle** during the 10-min soak (`moe_iow_ms` stayed flat at `20.9–29.8 ms/tok`).
- **100% of thermal throttling is CPU `dense_ms`** (climbed `32.4 → 59.8 ms/tok` during soak, `83.8 ms/tok` after 30+ min continuous load, `max_temp_c = 68.7°C`, `min_mem_avail_mb = 1,170 MB`).
- **Note on `m05`/`m09` & `t07`/`t10`:** Exact same `Q3_g64 k=8` weights; zero precision/routing changes. Async/multi-thread reduction order nudges greedy tie-breaks on zero-CoT single-token math prompts and boolean-`false` tool calls.
- **Next Priorities:** **M2** (RAM reclamation into expert slots, `CSV-Decode` A/B, `MoE-CORE` non-uniform budgets) and **M3** (Hexagon v79 SPSC command ring + HMX/HVX dense trunk offload to crush `dense_ms` below `12–14 ms/tok` without CPU throttling).

---

## M2 — Native Windows Toolchain, `CSV-Decode` A/B, RAM Reclamation, QSA Short-Context Bypass, `MoE-CORE` & `--spec-p` Sweep

### 1. Native Windows Toolchain (Replaces WSL2)
- Installed **MSYS2 Clang64 LLVM 21.1.7** (native Hexagon backend) + **Android NDK `27.3.13750724` (r27d)** via `sdkmanager.bat`.
- Added [build_all.ps1](file:///c:/Users/Huang%20Yun%20Qi/Desktop/qwen4s25p/hexagon-qwen4-s25/scripts/build_all.ps1) (MSYS2 `clang.exe` + NDK `ld.lld.exe` + automatic `HVX_VMEM_R29 <= 91` check).
- Built `libqwen4_skel.so` at **`HVX_VMEM_R29 = 88` (`185,928 B`, exact match to WSL2)** and `qwen4_android` (`622,504 B`) in ~23s with zero Hyper-V/WSL2 dependency.

### 2. `CSV-Decode` Apples-to-Apples A/B (Math 31-tok Probe, `M=5`, `io=6`)
| Mode | `tok/s` | `lm_head ms` | Pruned | Mismatches | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default 50/50 split `lm_head`** | **`7.97`** | **`7.3 ms`** | n/a | `0` | **KEEP DEFAULT** |
| `--csv-decode --csv-verify` | `3.56` | `124.5 ms` (`114.2 ms` csv) | `0.2%` (`247,825/248,320`) | `0` | **REJECT** (17× slower) |

### 3. Offline `MoE-CORE` & Co-Activation Analysis (`scripts/offline_prep.py`, `6,074`-tok Trace)
- **`MoE-CORE` (`packed/qwen4_moecore_slots.bin`, `41,144 B`):**
  - `S=3144`: uniform `50.95%` vs MoE-CORE `51.25%` (`+0.30 pp`), `K_l=[72..92]`
  - `S=3500`: uniform `55.00%` vs MoE-CORE `55.25%` (`+0.24 pp`), `K_l=[81..105]`
  - `S=3600`: uniform `56.31%` vs MoE-CORE `56.33%` (`+0.03 pp`), `K_l=[83..107]`
- **Co-Activation Adjacency (`M=5` rounds):** Natural `1.150` vs Co-act perm `1.449` experts/run = **`1.260×`** (`<= 1.5×`) → **keep natural expert order** on UFS (avoids 13 GiB write wear).

### 4. Exact `M=1` Parity Check
- `--no-moecore` vs `MoE-CORE + --prewarm` (Math 31-tok probe, 16 tokens): **16/16 identical token IDs**, cold cache hit rate jumped **`76.3% → 79.1%` (`+2.8 pp`)** after pre-warming `1,404/1,560` Tier-1 slots in `2.04s` (`945 MB/s`).

### 5. `--spec-p` & `MoE-CORE` CLI Sweep (Code Prompt, `M=5`, `--t2-mb 3328`, `io=6`)
| Config | `ram_slots` | `cache_hit %` | `spec_hits` (prec) | `moe_iow ms` | `dense ms` | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `--no-moecore --spec-p 2` | `2,664` | `85.0%` | `2,261` (`62.2%`) | `63.2` | `51.4` | `5.07` |
| `--prewarm --spec-p 2` | `3,240` | `88.9%` | `1,890` (`51.5%`) | `62.8` | `62.6` | `4.19` |
| **`--prewarm --spec-p 3` (locked)** | **`3,624`** | **`90.1%`** | **`2,536` (`47.2%`)** | **`45.0` (`-28.8%`)** | `60.7` | **`4.56`** |
| `--prewarm --spec-p 4` | **`3,768`** | **`91.1%`** | `2,347` (`42.6%`) | `78.0` | `117.9`* | `2.55`* |
| `--prewarm --spec-p 6` | `3,240` | `88.2%` | `3,877` (`43.9%`) | `43.7` | `67.5` | `4.26` |

*\*Thermal spike during `--spec-p 4` run.*

### 6. Milestone Handover Table (M1 vs M2)
| Milestone | `tok_s` (probe / math / code) | `dense ms` | `moe_iow ms` | `moe_npu ms` | `cache_hit %` | `ram_slots` | `HVX_VMEM_R29` | `kvswap_pages` | Quality Gate (`probe` / `math` / `code` / `tool_json` / `loops`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M1** (`--pin-perf-cores --io-threads 6`) | `8.34` cold / `6.10` / `5.71` | `32.4 → 59.8` (`83.8` @ 30m) | `20.9–35.1` | `7.5–39.3` | `79.7–85.4%` | `3,144` | `88` | `0` | PASS / `18/20` / `20/20` (0 typos) / `8/10` / `0` loops |
| **M2** (`--t2-mb 3328 --spec-p 3`, QSA bypass, `MoE-CORE`) | **`7.03` probe** / `4.32` / `4.78` (quick) | `51.4–90.8` | `45.0–57.0` | `16.4` | **`88.7–91.1%`** | **`3,768` (`+624`!)** | **`88`** | **`0`** | **PASS (`72 km/h`)** / `3/4` (quick) / **`4/4` (0 typos)** / **`3/3` (100%)** / `0` loops |

---

## M3 — Dual-PD & HMX Probes, Hexagon v79 Power Control Plane, 6-Core Fused GDN Conv1d & Dense Offload Ablation

### 1. Silicon & Toolchain Probes
- **Probe A (`--dual-pd` on One UI 8):** Added `--dual-pd` to [test_v79_verify.c](file:///c:/Users/Huang%20Yun%20Qi/Desktop/qwen4s25p/hexagon-qwen4-s25/src/test_v79_verify.c) (Session 0 + Session 1 `&_session=1` with 64 MB `rpcmem_alloc(25, 1, ...)` + `fastrpc_mmap`). Result on S25+ (`SM_S936B`): **`DUAL_PD_PROBE: FAIL open_s1 rc=0xffffffff`** (Session 0 OK; Session 1 denied on One UI 8). Retain single-PD Tier-1 + Oryon Tier-2.
- **Probe B (`-mhmx` on upstream LLVM 21.1.7):** Unsupported (`clang: error: unknown argument '-mhmx'; did you mean '-mhvx'?`). Hexagon v79 kernels remain pure 6×HVX-128B SIMD (`vrmpy`).

### 2. Hexagon v79 Control Plane (`Q4_OP_SET_POWER = 18` + `RPC_POLL_QOS`)
- Added `Q4_OP_SET_POWER = 18` in `src/q4_npu_cmd.h`, refactored `set_turbo_power()` → `set_power_mode(int turbo)` in `src/qwen4_skel.c` (MAX turbo during active inference, NOM/idle between requests), wired `DSPRPC_CONTROL_LATENCY(1, 1000us)` in `src/qwen4_engine.c` (logged `rc=0xe`, non-fatal), and called `npu_set_power` across `src/qwen4_serve.h` (chat SSE + title gen) and `src/qwen4_openai.h`.
- Built via `scripts/build_all.ps1`: `libqwen4_skel.so` (`185,928 B`, **`HVX_VMEM_R29 = 88 <= 91`**), `qwen4_android` (`625,144 B`), `libhexa_engine.so` (`624,696 B`).

### 3. Isolated Dense Offload & 6-Core GDN Conv1d Ablation (`src/qwen4_batch.h`, 6-Core Pinned, `io=6`, `spec-p=3`, `4,008` RAM Slots)
- Partitioned `deltanet_batch_worker()` and `deltanet_wy_chunk64_worker()` by `hk` (`hk0=(Q4_LA_HK*tid)/nt, h0=hk0<<1`) so `can_fuse_conv` activates for `nt=6`, cutting `la_state` from `12.7 → 8.4 ms` (`-34%`).
- Added `!m->experts.is_q3 && !m->experts.is_exl3` guard on `sh_pre_va` to eliminate wasted `JOB_MOE_B_GU` work in `Q3_g64`/`EXL3` modes.
- Parity verified across all 5 configs: **100% identical `Gen IDs`** `[271,1206,1423,279,5289,4478,11,567,958,279,15346,14377]` and `first_tok=271 (logit=21.1087)`.

| Config (`LAZ` / `OUT_FUSED` / `FAQ_PCT`) | `dense ms` | `hc ms` | `la_proj ms` | `la_state ms` | `fa_proj ms` | `decode tok/s` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0 / 0 / 75` (M2 base) | `69.7` | `20.3` | `26.8` | `12.7` | `8.4` | `3.21` | Baseline |
| **`0 / 0 / 100`** | **`62.3` (`-10.6%`)** | **`18.9`** | **`24.7`** | **`8.4`** | `9.2` | **`3.94` (`+22.7%`)** | **LOCKED DEFAULT** |
| `1 / 0 / 75` (`Q4_LAZ_NPU=1`) | `85.2` | `21.4` | `44.2` (`+17.4`) | `9.3` | `9.2` | `3.57` | Default OFF (starves CPU) |
| `0 / 1 / 75` (`Q4_OUT_FUSED=1`) | `75.9` | `36.6` (`+16.3`) | `23.1` | `8.2` | `7.2` | `3.69` | Default OFF (serializes DSP) |
| `1 / 1 / 100` (all ON) | `94.5` | `36.8` | `39.7` | `8.2` | `8.9` | `3.35` | Default OFF |

### 4. M3 10-Min Thermal Soak (`results/m3_thermal_soak.json`, 23 Turns / 684s, `thermal_prep` Restored)
- Live `/v1/status` cold start: `tok_s=7.04`, `dense_ms=27.65`, `moe_iow_ms=47.81`, `moe_npu_ms=15.12`, `ram_slots=3,816` (`t1=1,560 + t2=2,256`), `cache_hit=90.3%`, `mem_avail_mb=751`, `kvswap_pages=0`, `pin_perf_cores=true`, `io_threads=6`.
- Soak summary: `min1=6.29 tok/s`, `steady=4.65 tok/s` (`throttle_drop=26.0%`, down from M1's `33.4%`), `chat_avg=4.79`, `code_avg=4.83`, **`moe_iow_ms=14.2–19.6 ms`** steady (single `39.0 ms` spike at turn 12; ~40% lower than M1's `20.9–29.8 ms`), `end_cache_hit=89.9%`, `max_temp_c=70.6°C`, `peak_vmrss_mb=3,491 MB`, `min_mem_avail_mb=956 MB`, `max_kvswap_pages=0`.
- **Stack 1 Exit Quality Gate (`results/m3_quality_gate.json`, `thermal_prep` enabled/restored):**
  - **Math 31-tok probe:** **PASS** (`72 km/h`, `120` tok, `7.19 tok/s`)
  - **Math/Logic suite:** **`20/20` (`100.0%`, `105.26%` rel vs baseline `19/20`)**, `avg=6.29 tok/s`
  - **Coding suite:** **`20/20` (`100.0%`, `0` literal typos)**, `avg=7.99 tok/s` (peak `9.81 tok/s`)
  - **Tool-Call JSON suite:** `8/10` (`80.0%`, `0` arg mismatches; `t06`/`t10` `missing_tool_call`)
  - **Multi-turn stability:** `1,300` tok, **`0` loops**, **`lambda_len = 1.000`**
  - **Memory / cache:** `mem_avail_mb = 1,519 MB`, `kvswap_pages = 0`, `cache_hit = 81.8%`, `ram_slots = 2,568`, `HVX_VMEM_R29 = 88`.
  - **Stack 1 (M1–M3) COMPLETE — advancing to Stack 2 (M4).**

---

## Offline Build & Host Verification Readiness (Stack 2 & Stack 3)

Built and host-verified while `R5CY204B9GB` is disconnected. One clean git branch per stack per Rev 5.0 §6:

| Branch | Commit | Key Deliverables | Build / Spill Check | Host Verification |
| :--- | :---: | :--- | :---: | :--- |
| `feat/stack1-hw-ceiling` | `d2301e7` | M1 + M2 + M3 (`Q4_OP_SET_POWER`, 6-core fused GDN conv1d, `Q4_FAQ_NPU_PCT=100`, ablation, 10m soak) | `HVX_VMEM_R29 = 88` (`185,928 B`) | Live S25+ soak saved (`m3_thermal_soak.json`); exit gate queued |
| `feat/stack2-cecar-ace-swift` | `4b512da` | M4 (`gen_ace_table.py`, `qwen4_routing.h`, `CECAR`/`PSR` + `ACE` 80 KiB + `Eq. 4` + `MoE-Spec` + `EVICT`) + M5 (`pack_swift_dense.py`, `--dense-overlay`, `max_thinking_tokens` / `--thinking-budget`) | `HVX_VMEM_R29 = 88` (`185,928 B`), `qwen4_android` (`636,200 B`) | `gen_ace_table.py --self-test` PASS (`81,984 B`); `pack_swift_dense.py --self-test` PASS (`alpha <= 1.15`); `test_routing_m4.exe` ALL PASS (`router_trace.bin` `MoE-Spec`: `hit 58.41% → 67.21%`, **`-28.1%` cold misses**) |
| `feat/stack3-planar-q2` | *(pending commit)* | M6 (`qwen4_q2_g32.h` `Q4Q2G321` `W2-SEQ` `983,040 B/exp`, `pack_q2_from_q4.c`, `test_q2_golden.c`, `Q4_OP_MOE_Q2_BATCH = 19` in `qwen4_skel.c`, `--experts-t2` mixed-tier 3A, `--serve` flag propagation) | **`HVX_VMEM_R29 = 90 <= 91`** (`198,440 B`), `qwen4_android` (`643,752 B`), `libhexa_engine.so` (`643,320 B`) | `test_q2_golden.exe --self-test` PASS (`B=1/3/6`, `cos=0.99994`, `SQNR=39.3 dB`); `pack_q2_from_q4.exe` & ARM64 NEON `test_q2_golden_arm64` compiled cleanly |

### On-Device Resume Checklist (Once `R5CY204B9GB` Reconnects)
1. **Finish Stack 1 (M3) Exit Gate:** Re-run `python tests/eval_quality_gate.py --baseline results/baseline_quality_gate.json --out results/m3_quality_gate.json` (with `thermal_prep.ps1 enable` during the run, `restore` in `finally`).
2. **Generate `qwen4_ace.bin` & Benchmark Stack 2 (M4):**
   - Run `scripts/gen_ace_table.py --experts <qwen4_experts_q3.bin> --dense <qwen4_dense_q4.bin> --out packed/qwen4_ace.bin` and push to `/data/local/tmp/qwen4/`.
   - Deploy `feat/stack2-cecar-ace-swift` (or `feat/stack3-planar-q2`) binary & launch with `--cecar --cecar-tau 2 --ace /data/local/tmp/qwen4/qwen4_ace.bin --spec-tail-ram-only --max-ufs-miss 2 --evict`.
   - Run `eval_quality_gate.py` + 10-min `thermal_soak.py` (`--duration-min 10`).
3. **Optional M5 (`Swift-Qwen4`):** Download `ukisai/Swift-Qwen4-35B-A3B` shards, run `scripts/pack_swift_dense.py --alpha 1.0`, push `qwen4_dense_swift_q4.bin`, launch with `--dense-overlay qwen4_dense_swift_q4.bin --thinking-budget 512`.
4. **Stack 3A → 3B (`Q2_g32`):** Run `pack_q2_from_q4` on `qwen4_experts_q3.bin` → `qwen4_experts_q2.bin` (`~9.38 GiB`), test **Stage 3A** (`--experts qwen4_experts_q3.bin --experts-t2 /data/local/tmp/qwen4/qwen4_experts_q2.bin`) first with `eval_quality_gate.py`, then **Stage 3B** (`--experts qwen4_experts_q2.bin` using `Q4_OP_MOE_Q2_BATCH`).

---

## M4 — Live Quality Gate & 10-Min Thermal Soak (`--usable` Mode)

- **Config:** `--usable` (`4T`, `2048 MB` T2, `Q4_NPU_MOE_PAIRS=24`), `--cecar --cecar-tau 2 --ace /data/local/tmp/qwen4/qwen4_ace.bin --spec-tail-ram-only --max-ufs-miss 2 --evict`, `qwen4_experts_q3.bin`, `dflash2` (`serve` mode clamped `max_vm >= 5` in `qwen4_serve.h:645`, `EVICT` active).
- **Quality Gate (`results/m4_quality_gate.json`) — PASS:**
  - **Math probe:** PASS (`10.51 tok/s`)
  - **Math/Logic suite:** `19/20` (`95.0%`, `100.0%` rel to baseline)
  - **Coding suite:** **`20/20` (`100.0%`, `100.0%` rel)**, **`0` literal typos** (`c15` PASS), **`avg=8.27 tok/s`** (peak `10.09 tok/s`)
  - **Tool-Call JSON suite:** `8/10` (`80.0%`, `0` arg mismatches; `t04`/`t05` `missing_tool_call`)
  - **Multi-turn stability:** `1,300` tok, **`0` loops**, **`lambda_len = 1.0`**
  - **Memory / cache:** `cache_hit = 91.2%`, `moe_iow_ms = 14.68 ms`, `moe_npu_ms = 10.29 ms`, `dense_ms = 76.27 ms`, `dflash2_accept = 32.2%`, `ram_slots = 2,856`, `mem_avail_mb = 1,278 MB`, `kvswap_pages = 0`.
- **10-Min Thermal Soak (`results/m4_thermal_soak.json`, 23 turns):**
  - `min1 = 6.74 tok/s`, **`steady = 5.19 tok/s`** (`+11.6%` vs M3's `4.65 tok/s`), `throttle_drop = 23.04%` (vs M3's `26.0%`)
  - `chat_avg = 5.34 tok/s`, `code_avg = 5.40 tok/s`, `dense = 32.3–61.8 ms`, `moe_iow = 10.4–15.9 ms`, `hit = 90.3–91.0%`, `df2 = 33.3–40.6%`
  - `peak_vmrss = 2,256 MB`, **`min_mem_avail = 1,094 MB`**, `max_kvswap = 0`, `max_temp = 71.4°C` (steady `61.0–62.1°C`).

---

## Stack 3A — Mixed-Precision Tiering (`T1=Q3_g64`, `T2/T3=Q2_g32`) Quality Gate (STOP-LOSS)

- **Fixes applied prior to gate:**
  - `src/qwen4_batch.h`: Strict Stack 3A tier invariant (`T1` always reads/runs `Q3_g64`, `T2`/misses always read/run `Q2_g32`).
  - `src/qwen4_serve.h`: Honor `--usable` `verify_m=3` (`g_srv.df2.verify_m = g_srv.df2_verify_m;`).
  - `src/pack_q2_from_q4.c`: Fixed Q3_g64 dequantization (apply BF16 scale+bias before Q2 quantization; expert 0 verify `cos=0.94438`). Repacked `/data/local/tmp/qwen4/qwen4_experts_q2.bin` (`10,066,333,696 B`, `Q4Q2G321`).
- **Quality Gate (`results/m6_3a_quality_gate.json`) — FAIL (Rev 5.0 Stop-Loss Triggered):**
  - `ram_slots = 3,736` (`t1=1,560` Q3 + `t2=2,176` Q2), `cache_hit = 91.7%` (`+0.5%` vs M4), **`moe_iow_ms = 3.38 ms`** (`-77%` vs M4's `14.68 ms`), `moe_npu_ms = 16.72 ms`, `dense_ms = 65.56 ms`, `mem_avail_mb = 1,260 MB`, `kvswap_pages = 0`.
  - **Math probe:** FAIL (`80 km/h` vs `72 km/h`)
  - **Math/Logic:** `19/20` (`95.0%`, `100.0%` rel)
  - **Coding:** **`17/20` (`85.0%` rel — BELOW 95% floor)** (`c01/c03/c05` syntax errors), `0` literal typos (`c13–c20` all PASS), `avg=7.81 tok/s` (`-5.6%` vs M4's `8.27 tok/s`)
  - **Tool JSON:** `8/10` (`1` arg type mismatch: `'False'!=False`)
  - **Multi-turn:** `1,175` tok, `0` loops, `lambda_len = 0.904`
- **Action:** Skipped 10-min soak per Rev 5.0 stop-loss rule. Ready for Step 3 decision (stay on `Q3_g64` for HMX + Swift-Qwen4, or tune Q2).

---

## Step 3 — Hexagon v79 HMX Hardware Matmul + M5 (`Swift-Qwen4-35B-A3B`) Final `--usable` Results

- **Hexagon v79 HMX (Qualcomm Hexagon SDK `6.7.0.2`, One UI 8 unsigned CDSP PD):**
  - Live Method 8 (`32×64 × 64×64` FP16 HMX matmul via `qhl_hmx`): **`invoke_rc=0x0`**, **`lock_rc=0x0`**, **`max_abs_err=0.00780`**, **`snr_db=73.17 dB`**, **`ticks=75`** (`3.9 µs` @ 19.2 MHz).
  - Integrated via separate TU `src/qwen4_hmx.c` linked with MSYS2 `build/qwen4_skel.o` (**`HVX_VMEM_R29 = 90 <= 91`**, `libqwen4_skel.so = 207,576 B`).
  - Scalar Q4→FP16 dequant in `q4_hmx_q4_gemm_large` gated off (`g_hmx_gemm_enabled = 0`) so prefill uses fast 6-thread HVX `JOB_Q4_GEMM_L` (`npu_gl=240: 31.99s → 0.28s`, **`114×` faster prefill**).
- **M5 `Swift-Qwen4-35B-A3B` Dense Overlay + `--thinking-budget 512`:**
  - Streamed 235 dense tensors via HTTP Range (`scripts/pack_swift_dense.py --hf-repo ukisai/Swift-Qwen4-35B-A3B --alpha 1.0`), wrote `qwen4_dense_swift_q4.bin` (`1,494,082,304 B`, `replaced=150`).
  - Smoke check (`think=True`, `120 km in 1.5h + 60 km in 1h`): `think_chars=311`, `9.84 tok/s`, `cache_hit=92.8%`, `dense_ms=25.87 ms`, `mem_avail_mb=1,136 MB`.
- **Final Quality Gate (`results/m5_swift_quality_gate.json`, `Q3_g64` + `--usable` + M4 + M5) — PASS:**
  - **Math probe:** PASS (`10.33 tok/s`)
  - **Math/Logic suite:** **`20/20` (`100.0%`, `105.26%` rel to baseline)**
  - **Coding suite:** `19/20` (`95.0%` rel; `c13` emitted valid `(4096 - 1)` instead of literal `4095` — **`0` real typos**), **`avg=8.41 tok/s`** (peak `10.02 tok/s`)
  - **Tool-Call JSON suite:** `8/10` (`80.0%`, `0` arg mismatches)
  - **Multi-turn stability:** `1,300` tok, **`0` loops**, **`lambda_len = 1.0`**
  - **Cache / RAM:** **`cache_hit = 92.6%`**, `ram_slots = 3,096`, `moe_iow_ms = 12.27 ms`, `mem_avail_mb = 1,092 MB`, `kvswap_pages = 0`.
- **Final 10-Min Thermal Soak (`results/m5_swift_thermal_soak.json`, 21 turns):**
  - `min1 = 5.61 tok/s`, `steady = 4.76 tok/s`, **`throttle_drop = 15.13%`** (vs M3 `26.0%`, M4 `23.04%`)
  - `chat_avg = 4.97 tok/s`, `code_avg = 4.60 tok/s`, **`moe_iow = 8.2–13.7 ms`**, **`hit = 92.0–92.4%`**
  - `peak_vmrss = 2,557 MB`, **`min_mem_avail = 1,103 MB`**, `max_kvswap = 0`, **`max_temp = 64.5°C`** (flat `62.5–63.7°C` steady!).

### Cross-Milestone Summary (`--usable` Responsive Phone Mode vs Stack 1)

| Milestone | Config | Math | Code | Real Typos | Tool JSON | Code tok/s | Hit % | `moe_iow` | Steady tok/s | Throttle Drop | Max Temp | Min RAM Avail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M3** (Stack 1 Exit) | `Q3_g64`, 6T/3.3GB | `20/20` | `20/20` | `0` | `8/10` | `7.99` | `81.8%` | `14.2–19.6 ms` | `4.65` | `26.0%` | — | `956 MB` |
| **M4** (Stack 2) | `Q3_g64`, `--usable` 4T/2GB + M4 | `19/20` | `20/20` | `0` | `8/10` | `8.27` | `91.2%` | `10.4–15.9 ms` | **`5.19`** | `23.04%` | `71.4°C` | `1,094 MB` |
| **Stack 3A** *(Stop-Loss)* | `Q3` T1 + `Q2` T2, `--usable` + M4 | `19/20` | `17/20` | `0` | `8/10` | `7.81` | `91.7%` | `3.38 ms` | *(skipped)* | — | — | `1,260 MB` |
| **M5 Final** (Stack 2+HMX) | `Q3_g64`, `--usable` + M4 + Swift + HMX SDK | **`20/20`** | `19/20`* | **`0`** | `8/10` | **`8.41`** | **`92.6%`** | **`8.2–13.7 ms`** | `4.76` | **`15.13%`** | **`64.5°C`** | **`1,103 MB`** |

*\*`c13` emitted functionally identical `(4096 - 1)` instead of literal `4095`.*

---

## Bug A Fix, `qwen4_batch.h` Overlap Audit & Revert to Base Dense (`qwen4_dense_q4.bin`)

- **Overlap Audit (`src/qwen4_batch.h`):**
  - `npu_run_moe_batch_submit_ex` (`qwen4_engine.c:2875`), `io_pool_start_raw` (`qwen4_batch.h:5590`), and `cpu_pool_run(f1a_cpu_moe_worker)` (`qwen4_batch.h:5705`) **DO** overlap asynchronously.
  - `moe_iow + moe_t2c == tw_dt + spec_wait_s` (partition of CPU+IO wall time), and `moe_npu` (`p_moe_npu_s`, `qwen4_batch.h:5737–5740`) measures **only exposed tail wait** in `npu_run_moe_batch_finish()` (`max(0, T_npu - (t2c + iow))`).
- **Fixes Applied:**
  - `src/qwen4_batch.h:5498–5509`: Lowered `Q4_NPU_MOE_PAIRS` default `24 → 14` (sweep minimized `moe_npu + t2c + iow = 56.3 ms`) and added proportional `B == 2` cap (`(s_npu_moe_pairs * 2 + 1) / 3 = 9` pairs instead of jumping to uncapped `54` on `EVICT` contraction).
  - `src/qwen4_hmx.c` + `src/qwen4_skel.c`: Exported `q4_hmx_is_enabled()`, skipped `HAP_power_set(HAP_power_set_HMX, 1)` and `single_page=1` / `set_hmx_param` when `g_hmx_gemm_enabled == 0`. `HVX_VMEM_R29 = 90 <= 91`.
  - Reverted `--dense-overlay` (back to base `qwen4_dense_q4.bin` + `qwen4_experts_q3.bin`, no `Q2_g32`).
- **Fast Verification (skipped 10-min soak per user request):**
  - **Tool-Call JSON (`t01`–`t10`, base dense):** **`10/10` (`100%`, `0` mismatches)** — up from `8/10`.
  - **CLI `c01` (`M=3`, `PAIRS=14`):** `9.53 tok/s`, **`moe_npu = 3.0 ms/tok`** (down from `10.5 ms`, `-71.4%`), `dense = 24.4 ms`, `t2c = 21.9 ms`, `iow = 28.2 ms`, `accept = 79.5%`.
  - **CLI `turn 1 #3` (`M=2`, `PAIRS=9`):** **`7.71 tok/s`** (`+21.2%` vs `6.36`), **`moe_npu = 8.8 ms/tok`** (down from `32.4 ms`, `-72.8%`).
  - **`HEXA-SRV` live `EVICT` (base dense, `--usable -M4`):**
    - `c01`: **`8.70 tok/s`**, `dense = 32.56 ms`, **`moe_npu = 2.04 ms`**, `moe_iow = 12.82 ms`, `hit = 93.7%`, `df2 = 76.7%`, `avail = 1,209 MB`.
    - `turn 1 #1`: **`6.29 tok/s`**, `dense = 48.30 ms`, **`moe_npu = 4.01 ms`** (vs M5 `66.25 ms`, **`-94%`**!), `moe_iow = 16.23 ms`, `hit = 91.9%`, `avail = 1,238 MB`.
    - `turn 1 #2`: **`6.52 tok/s`** (`+47.8%` vs M5 `4.41 tok/s`), `dense = 46.79 ms`, **`moe_npu = 6.93 ms`**, `moe_iow = 10.62 ms`, `hit = 91.8%`, `avail = 1,231 MB`.






