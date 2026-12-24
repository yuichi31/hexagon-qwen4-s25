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
