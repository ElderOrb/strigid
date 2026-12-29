# 2026-12-28 Strigid `v0.7.1` — 3-Stage Column-Scaled `ScreenHead`, 15-Token Context Copies, 16-WGP `side_` Masking & Demotion-Safe Prompt Cache (`gfx1151`, Counterbalanced A/B/B/A Validated)

This document records the engineering scope, CPU/GPU bit-exactness verification, and **counterbalanced A/B/B/A hardware validation benchmarks** of **Strigid `v0.7.1`** (`483626b1`, `localhost/strigid:v0.7.1` `4706c242b8c0`) against **Strigid `v0.7.0`** (`48beb75b`, `localhost/strigid:v0.7.0` `730cc2207a2a`) on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) host running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** with the identical **`Aggressive IQ4_NL` mixed-dense** checkpoint (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.20 GiB`, untouched since `2026-12-23` `v0.5.0`) + native 30-layer `BF16` ViT (`3.14 GiB`) + `128 MiB` `.sngram` table.

---

## 1. Engineering Scope (`v0.7.0 → v0.7.1`)

Two post-`v0.45.0` [`gufo-org/gufo`](https://github.com/gufo-org/gufo) commits from December 28, 2026 — **`#2652` (`07845ea9b0`)** and **`#2649` (`79e01bbc4e`)** — were ported onto Strigid's pinned ROCm 10.1 (`gfx1151`) stack and extended across Strigid's `Aggressive IQ4_NL` + `FP8` DSA + `O(1)` `262k` `StrigidSessionLookup` pipeline:

1. **3-Stage Column- & Mean-Scaled `ScreenHead` (`#2652` — [`nemochonk_head_screen.hpp`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp), [`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Pre-scales each of the `3,072` output-head columns at load time using an analytical `output_norm_` gain and column-RMS fit (`kGain = 2.36`, `kColumn = 0.676`, plus 8 massive-activation outlier ratios led by dim `2953` at `31.1×`), scales the head's mean-row direction by `kMeanScale = 0.3` (applying exact inverse transforms to every head input), and splits the rotated RaBitQ sketch into **3 progressive pruning stages**:
     1. **Stage 1 (`ScreenKernel`):** 1-bit bound over the first `2,048` (`2/3`) rotated dimensions (`prefix`), cutting initial head-sketch memory reads by `33%`.
     2. **Stage 2 (`ScreenRestKernel`):** Evaluates the remaining `1,024` 1-bit sign dimensions (`rest[0..31]`) only on rows surviving Stage 1.
     3. **Stage 3 (`ScreenExactKernel`):** Evaluates the 2nd bit (`rest[32..127]`) on Stage 2 survivors before computing exact `GemvQ8`-arithmetic logits on the final candidates.
   - Shrinks exact `Q8_0` LM-head evaluations per verified row **`4.0×` vs `v0.7.0`** (`130.2 → 32.9` candidates/row; **`16.3×` vs `v0.6.0`'s `537.2`**) and `min_p` margin survivors **`3.5×`** (`854.5 → 242.8` finite rows/step), lifting pure-AR decode (`MTP off`) from `73.1` to **`74.0 tok/s`**, cutting 3-row screened verification latency from `18.96 ms` to **`18.74 ms`**, and lifting 8-session `VerifyBatch` by **`+4.1%`** (`194.4 → 202.4 tok/s`) while adding only `+17.0 MiB` (`+1 MiB` `prefix_scales` + `+16 MiB` Stage-1 survivor list).
2. **Interleaved `SignRow(slot, n)` MTP Shortlist (`#2652` — [`nemochonk_draft_head.hpp`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp), [`nemochonk_draft_head.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip), [`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip)):**
   - Interleaves vocabulary rows across the `128` `2,048`-row sign-head chunks (`slot % 2048 * chunks + slot / 2048`) so adjacent BPE token IDs (which cluster by script, whitespace, and punctuation) no longer crowd out top-`16` chunk slots (`0.3%` shortlist argmax miss rate vs `2.1%` on contiguous chunks).
   - Cuts MTP draft latency (`1.81 → 1.79 ms`/step) and lifts overall MTP draft acceptance across **`~109,000` counterbalanced A/B/B/A benchmark tokens** (`A1+A2` vs `B1+B2`, identical workload mix) from `73.52%` (`57,107 / 77,678`) to **`75.07%` (`57,426 / 76,499`, `+1.55 pp`)**, lifting single-stream `think-sampled` by **`+3.8%`** (`81.45 → 84.52 tok/s`) and `n=1` sampled sweep by **`+3.2%`** (`96.68 → 99.79 tok/s`).
3. **15-Token (`16`-Row) Zero-MTP Context Copies + MTP-Confirmed 7-Token Copies + `O(1)` `262k` `FindLongRangeCopy` (`#2652` + Strigid extension — [`nemochonk_coupled.cpp`](../engine/src/models/nemochonk_nano/nemochonk_coupled.cpp), [`nemochonk_speculative.cpp`](../engine/src/models/nemochonk_nano/nemochonk_speculative.cpp), [`strigid_speculative_lookup.cpp`](../engine/src/models/nemochonk_nano/strigid_speculative_lookup.cpp), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Widens single-session `Engine::Verify` to `kMaxCopyRows = 16` (`kCopyDepth = 15`), widens `GdpReplay::path` from `uint32_t` to `uint64_t` (`kChainPath = 0xFEDCBA9876543210u`), and splits `IndexerTopKDecodeFiltered` into `8`-row parts for `rows = 9..16`.
   - Inside `RunNemoChonkTreeStep`, matches of `>= 16` tokens (`kCopySure`) propose **15 copied tokens in one trunk pass with zero MTP draft launches**, while shorter matches of `4..15` tokens (`>= 8` when grammar-guided) run **one** MTP draft step and take **7 copied tokens** (`kLookupDepth`) whenever `d.best == copy.tokens.front()` (avoiding wasted 8-row verifications when an edit diverges).
   - Extended beyond upstream `FindCopy`'s `16,384`-token window via `StrigidSessionLookup::FindLongRangeCopy`, which queries Strigid's `O(1)` 3-gram ring hash table across the full `262k` session history whenever `pos0 > 16,384`.
   - Under 4-trial counterbalanced A/B/B/A reruns with byte-identical outputs, lifts full-file **`edit-greedy` by `+6.2%` (`157.06 → 166.75 tok/s` median, `170.38` max)**, `874`-token **`hard_mod_math` reasoning by `+7.4%` (`119.64 → 128.54 tok/s`)**, and `16k`-context ordinary C++ analysis (**`longctx16k-ordinary-greedy`**, no verbatim code blocks) by **`+4.5%` (`91.83 → 95.97 tok/s`)**.
4. **16-of-20 WGP Decode `side_` Masking & 20-WGP `idx_side_` Prefill Preservation (`#2652` — [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Restricts decode's routed-expert `side_` stream on `gfx1151` (`20` WGPs = `40` CUs) to `16` WGPs via `hipExtStreamCreateWithCUMask` (`kMask = 0xFFFFU`) so short main-stream launches always find `4` free WGPs without queue-slot stalls — verified `event=side_stream concurrent=true at_init=true after_load=true` with `0` transitions across all 4 clean boots and post-idle sleeps under `GPU_MAX_HW_QUEUES=2`.
   - Because `v0.7.0`'s `side_` stream was unmasked (`20` WGPs), masking `side_` to `16` WGPs would otherwise throttle prompt prefill; moving prefill's `beside` shared-expert and `latent_down` overlap onto the unmasked 20-WGP `idx_side_` stream (idle during prefill) **preserves full 20-WGP cold prefill** (`2,852.2 / 2,842.3 / 2,655.6 tok/s` at `8k / 32k / 100k`, within `-0.6%` to `-0.9%` of `v0.7.0`'s `2,868.3 / 2,866.8 / 2,677.4 tok/s`).
5. **Demotion-Safe Queued Prompt Checkpoints (`#2649` — [`streaming.hpp`](../engine/src/runtime/cache/streaming.hpp), [`streaming.cpp`](../engine/src/runtime/cache/streaming.cpp), [`component_text_cache.cpp`](../engine/src/serving/text/component_text_cache.cpp)):**
   - Marks RAM-eviction persistence jobs (`demoted = true`) as unspaced in `PersistenceQueue::TrySubmit` so RAM pressure demoting a deeper checkpoint never coalesces away or displaces an already-queued spaced prompt checkpoint (`UnspacedJobKeepsQueuedPrompts`).

---

## 2. Bit-Exactness & GPU Parity Verification (`gfx1151`)

All 7 build-time CPU test binaries and all 10 `gfx1151` GPU micro-kernel and 95B full-model bit-exactness oracles passed with **`0` differences** (archived in [`assets/generated/oracle_parity_v071.txt`](assets/generated/oracle_parity_v071.txt) and re-confirmed in [`assets/generated/v071_validation/v071_parity_reconfirm.txt`](assets/generated/v071_validation/v071_parity_reconfirm.txt)):

| Verification Suite | Scope on `gfx1151` (`Aggressive IQ4_NL` + `__embedded__` MTP) | Result |
|---|---|---|
| Build-time CPU gates (`7` suites) | `strigid_core_tests` (`9/9` + 70k-ctx `FindLongRangeCopy`), `cache_retention_test`, `cache_streaming_test` (`UnspacedJobKeepsQueuedPrompts`), `json_schema_test`, `probe_test`, `text_test` (`122/122`), `coupled_test` (`Copies()` + `400k/400k` `CollectNear`) | **`ALL PASS` (`0` failed)** |
| `strigid-stream-kernels-test` | `MoeUp`/`MoeDown` (`rows=1..16`), `MoeGemm` (`rows=1..2048`), `StreamsConcurrent` under `GPU_MAX_HW_QUEUES=1` (`0/5`) vs `GPU_MAX_HW_QUEUES=2` (`5/5` init & `5/5` after 25-stream churn + idle), plus live 16-WGP CU-mask `side_stream` probe (`0` transitions) | **`0` diffs · `5/5` 2-queue persistent (`PASS`)** |
| `strigid-activations-test`, `recurrence-test`, `indexer-test`, `vision-kernels-test` | `Relu2x8` & `Silu8` (`0 / 2^32` differ); `GdpRecur` (`1..333` rows); `131k`-bitmap `FP8` `TopK` (`40/40` tie/tree cases); WMMA ViT vs `FP64` (`max relative L2 = 3.01e-4`, within `5e-4` linear / `1e-3` attention test limits) | **`ALL PASS` (`0` failures)** |
| `strigid-gemv-bench` & `prefill-bench --check-only` | `kPaired` `IQ4_NL` + `Q8_0` `GemvQ8`, `[k/64][n][2]` chunk scales, `SwapHalves` `GemmQ8`, `MoeRegW`, `AttentionPrefill` (`1..4096`) | **`ALL CHECKS PASS` (`0` failures)** |
| `strigid-rollback-check` (**`1..16` copy rows**) | Zero-copy `GdpReplayRows` (`64`-bit `path`) across prompts `32`, `240`, `2030`, `2100` (`48,153`-tok corpus), **`verify 1..16 keep 1..16`** (including `9`, `12`, `16`-row copy widths), `tree 1/2`, `VerifyBatch` vs 1-token AR | **`yes` (`0` differences)** |
| `strigid-spec-check` | `AR (logits 230bdd72384863a9) == 3-Stage Screened (74.0 tok/s, 32.9 cand/row) == MTP2 == Chunk 77 == Tree4 == Planned Tree + Copy (119.3 tok/s, 2.91 tok/step) == CoupledSampling == Guided Grammar (112.4 tok/s)` | **Every check `yes` (`0` diffs)** |
| `strigid-batch-check` (**`8` & `16` sessions**) | **`8` sessions** (**`215.8 tok/s`** `DecodeBatch`, **`202.4 tok/s`** `VerifyBatch` `+4.1%`, `163.2` Coupled) & **`16` sessions** (`9 > 2,048` tok: **`270.9 tok/s`** `DecodeBatch`, **`266.6`** Coupled == serial) | **All `8/8` & `16/16` `identical` (`0` diffs)** |

---

## 3. Counterbalanced A/B/B/A Hardware Validation (`v0.7.0` vs `v0.7.1`, `gfx1151`)

![Strigid v0.7.0 → v0.7.1 Counterbalanced A/B/B/A Validated Gains](assets/images/strigid-v071-gains.png)

### 3.1 Experimental Protocol (`A1 → B1 → B2 → A2`)

To eliminate thermal drift, OS page-cache warmup order, random-UUID prompt-length variation, and single-seed sampling noise, `v0.7.0` (`48beb75b`, `730cc2207a2a`) and `v0.7.1` (`483626b1`, `4706c242b8c0`) were executed back-to-back in **four symmetric clean-boot phases** on isolated loopback (`127.0.0.1:18735`):
- **Order:** `Phase A1 (v0.7.0, Round 1) → Phase B1 (v0.7.1, Round 1) → Phase B2 (v0.7.1, Round 2) → Phase A2 (v0.7.0, Round 2)`, with a silicon cool-down gate (`edge <= 35°C`, settled `+4 s` post-`PagePool::Warm(8 GiB)`) before every boot (`22–30°C` start, `67–68°C` end across all 4 phases).
- **Identical flags & prompts:** Same GGUF weights, `--sessions 8 --context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp`, and deterministic per-(workload, trial, stream) nonces so no two requests within a boot share a prompt prefix while corresponding `v0.7.0` and `v0.7.1` trials receive **byte-for-byte identical prompts, seeds, and token budgets**.
- **Raw committed artifacts:** [`strigid-v071-summary.json`](assets/generated/strigid-v071-summary.json), [`strigid-v071-conc-sweep.json`](assets/generated/strigid-v071-conc-sweep.json), [`strigid-v071-det.json`](assets/generated/strigid-v071-det.json), [`strigid-v071-vit-bench.json`](assets/generated/strigid-v071-vit-bench.json), [`gemv_bench_v071.txt`](assets/generated/gemv_bench_v071.txt), [`oracle_parity_v071.txt`](assets/generated/oracle_parity_v071.txt), and all per-request `.jsonl`, Prometheus `/metrics`, boot logs, and harness scripts under [`assets/generated/v071_validation/`](assets/generated/v071_validation/).

### 3.2 Single-Stream Decode (4 Paired A/B/B/A Trials per Workload)

Every greedy (`T=0`) workload produced **100% identical per-trial completion token counts** (and byte-identical text SHA-256s) between `v0.7.0` and `v0.7.1`:

| Workload (`4` Paired Trials) | `v0.7.0` Median (`[Min..Max]`, Spread) | `v0.7.1` Median (`[Min..Max]`, Spread) | Per-Trial Tokens (`v0.7.0 == v0.7.1`) | `v0.7.0 → v0.7.1` Delta & Verdict |
|---|---:|---:|---:|---|
| **`edit-greedy`** (full-file rewrite) | `157.06` (`[151.08..159.90]`, `8.82`) | **`166.75 tok/s`** (`[156.43..170.38]`, `13.95`) | `[742, 742, 753, 753]` (`byte_eq`) | **`+6.2%`** (`4/4` paired wins: `+3.5%..+6.8%`; 15-tok copy) |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `134.54` (`[130.32..140.55]`, `10.23`) | **`134.64 tok/s`** (`[132.37..140.06]`, `7.69`) | `[746,746,747,746]` vs `[746,746,766,746]` | **`+0.1%`** (flat) |
| **`toolcall-greedy`** (matched lengths) | `129.78` (`[126.61..132.15]`, `5.54`) | **`130.28 tok/s`** (`[128.25..132.98]`, `4.73`) | `[593, 479, 404, 485]` (exact match) | **`+0.4%`** (`4/4` wins `+0.3%..+1.3%`; within trial spread) |
| **`toolcall-fixed400-greedy`** (`max=400`) | `107.80` (`[105.45..125.77]`, `20.32`) | **`109.78 tok/s`** (`[106.01..127.92]`, `21.91`) | `[109, 116, 116, 400]` (exact match) | **`+1.8%`** (`+1.7%` on `400/400`-tok trial `3`) |
| **`code-greedy`** (`700/700` full budget) | `121.55` (`[119.68..124.20]`, `4.52`) | **`122.84 tok/s`** (`[120.68..124.65]`, `3.97`) | `[700, 700, 700, 700]` (`byte_eq`) | **`+1.1%`** (`4/4` paired wins `+0.4%..+1.1%`; `ScreenHead`) |
| **`patch-edit-greedy`** (unified diff + prose) | `114.64` (`[109.40..117.03]`, `7.63`) | **`116.50 tok/s`** (`[111.65..117.32]`, `5.67`) | `[500, 520, 492, 511]` (`byte_eq`) | **`+1.6%`** (ordinary diff edit without full-file copy) |
| **`think-greedy`** (reasoning + answer) | `103.16` (`[99.86..104.44]`, `4.58`) | **`105.72 tok/s`** (`[102.77..107.10]`, `4.33`) | `[741, 731, 708, 700]` (`byte_eq`) | **`+2.5%`** (`4/4` paired wins `+2.3%..+2.9%`) |
| **`code-sampled`** (`700/700` full budget) | `101.73` (`[101.29..101.87]`, `0.58`) | **`102.39 tok/s`** (`[97.11..104.59]`, `7.48`) | `[700, 700, 700, 700]` | **`+0.6%`** (flat / within noise) |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `98.91` (`[76.93..101.36]`, `24.43`) | **`99.60 tok/s`** (`[96.28..101.48]`, `5.20`) | `[481,477,504,75]` vs `[478,442,547,495]` | **`+0.7%`** (flat) |
| **`longctx16k-ordinary-greedy`** (`~14.5k` ctx) | `91.83` (`[90.79..93.61]`, `2.82`) | **`95.97 tok/s`** (`[95.36..98.06]`, `2.70`) | `[500, 500, 500, 500]` (`byte_eq`) | **`+4.5%`** (non-overlapping ranges; zero code blocks) |
| **`prose-greedy`** (`700/700` full budget) | `93.87` (`[92.99..95.47]`, `2.48`) | **`95.46 tok/s`** (`[94.67..96.98]`, `2.31`) | `[700, 700, 700, 700]` (`byte_eq`) | **`+1.7%`** (`4/4` paired wins `+1.5%..+1.9%`) |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `81.45` (`[80.29..82.40]`, `2.11`) | **`84.52 tok/s`** (`[82.43..87.16]`, `4.73`) | `[748,735,769,733]` vs `[732,731,718,724]` | **`+3.8%`** (non-overlapping ranges; `SignRow` shortlist) |
| **`prose-sampled`** (`700/700` full budget) | `80.25` (`[76.93..81.02]`, `4.09`) | **`77.13 tok/s`** (`[75.54..78.09]`, `2.55`) | `[700, 700, 700, 700]` | **`-3.9%`** (slightly slower on this 4-seed prose set) |

### 3.3 Deterministic 6-Prompt Reasoning & Coding Probes (`3` Counterbalanced A/B/B/A Trials, `temperature = 0`)

| Task (`Verification Criterion`) | `v0.7.0` Median (`[Min..Max]`) | `v0.7.1` Median (`[Min..Max]`) | Per-Trial Tokens (`byte_eq`) | `v0.7.0 → v0.7.1` | Verification |
|---|---:|---:|---:|---:|---|
| **`code`** (`C++20 binary search`) | `140.37` (`[139.08..140.44]`) | **`144.04 tok/s`** (`[141.97..145.20]`) | `[250, 254, 254]` | **`+2.6%`** | Complete C++20 + 3 `assert`s |
| **`math`** (`47 * 70 + 15 = 3305`) | `140.96` (`[138.81..155.33]`) | **`143.06 tok/s`** (`[141.57..155.99]`) | `[95, 95, 95]` | **`+1.5%`** | Exact `3305` |
| **`json`** (`primes < 15, count: 6, sum: 41`) | `133.44` (`[128.75..134.09]`) | **`133.97 tok/s`** (`[130.49..139.96]`) | `[66, 66, 66]` | **`+0.4%`** | Exact `{"primes":[2,3,5,7,11,13],"count":6,"sum":41}` |
| **`hard_dag_json`** (`shortest path 0..4`) | `126.21` (`[122.54..126.61]`) | **`129.87 tok/s`** (`[126.75..130.99]`) | `[170, 170, 170]` | **`+2.9%`** | Exact `{"dist":[0,3,2,8,10],"path_to_4":[0,2,1,3,4]}` |
| **`logic`** (`bat & ball = 5 cents`) | `126.18` (`[122.29..126.58]`) | **`129.02 tok/s`** (`[128.67..132.06]`) | `[222, 237, 196]` | **`+2.3%`** | Exact `5 cents` + algebraic proof |
| **`hard_mod_math`** (`7^2026 + 13^2026 mod 100`) | `119.64` (`[118.17..119.72]`) | **`128.54 tok/s`** (`[127.53..130.43]`) | `[874, 879, 865]` | **`+7.4%`** | Non-overlapping `3/3` wins; exact `ANSWER: 58` |

### 3.4 Multi-Trial & Multi-Seed Concurrency (`1..8` HTTP Streams & `8` / `16`-Session GPU Batch), Cold Prefill (`8k..100k`), `38k` Agent & Quality Gates

Every sweep row below includes **only runs where 100% of streams completed their full `400`-token budget (`400 / 800 / 1,600 / 3,200` tokens)** on both `v0.7.0` and `v0.7.1`, with explicit `seed_base` and `stream_seeds` recorded in [`strigid-v071-conc-sweep.json`](assets/generated/strigid-v071-conc-sweep.json) (and added to [`strigid-v070-conc-sweep.json`](assets/generated/strigid-v070-conc-sweep.json)):

| Metric (Counterbalanced A/B/B/A Harness) | Trials / Seeds (Full Budget) | `v0.7.0` Median (`[Min..Max]`) | `v0.7.1` Median (`[Min..Max]`) | `v0.7.0 → v0.7.1` Delta & Notes |
|---|---:|---:|---:|---|
| **Sweep `n=1` Greedy** (`400/400` tok) | `4/4` (`t=0..3`, `seed=0`) | `110.00` (`[103.51..113.53]`, `115.7` dec) | **`112.00 tok/s`** (`[107.20..113.50]`, `118.0` dec) | **`+1.8%` wall (`+2.0%` dec)**; paired range `-0.03%..+3.56%` |
| **Sweep `n=2` Greedy** (`800/800` tok) | `4/4` (`t=0..3`, `seed=0`) | `147.18` (`[143.18..152.74]`, `156.4` dec) | **`147.65 tok/s`** (`[145.74..153.03]`, `157.2` dec) | **`+0.3%` wall** (flat / bandwidth-bound) |
| **Sweep `n=4` Greedy** (`1,600/1,600` tok) | `4/4` (`t=0..3`, `seed=0`) | `186.68` (`[181.54..188.12]`, `203.4` dec) | **`186.90 tok/s`** (`[183.74..188.10]`, `203.2` dec) | **`+0.1%` wall** (flat) |
| **Sweep `n=8` Greedy** (`3,200/3,200` tok) | `4/4` (`t=0..3`, `seed=0`) | `220.94` (`[220.50..224.38]`, `246.9` dec) | **`221.06 tok/s`** (`[220.50..226.18]`, `246.1` dec) | **`+0.1%` wall** (flat; `246.1 tok/s` sustained decode) |
| **Sweep `n=1` Sampled (`T=1`)** (`400/400`) | `4/4` (`500..1100`) | `96.68` (`[89.26..100.30]`, `101.0` dec) | **`99.79 tok/s`** (`[94.28..101.64]`, `104.5` dec) | **`+3.2%` wall (`+3.5%` dec)**; paired median `+2.1%` |
| **Sweep `n=2` Sampled (`T=1`)** (`800/800`) | `4/4` (`500..1100`) | `130.00` (`[125.54..134.28]`, `137.7` dec) | **`131.63 tok/s`** (`[129.59..132.93]`, `139.4` dec) | **`+1.3%` wall**; paired median `+1.0%` (`-2.8%..+5.7%`) |
| **Sweep `n=4` Sampled (`T=1`)** (`1,600/1,600`) | `4/4` (`500..1100`) | `168.84` (`[163.07..171.42]`, `182.0` dec) | **`170.34 tok/s`** (`[160.85..171.93]`, `183.4` dec) | **`+0.9%` wall**; paired median `+1.6%` (`-6.1%..+4.0%`) |
| **Sweep `n=8` Sampled (`T=1`)** (`3,200/3,200`) | **`7/8` (`500..1700`)** | `200.57` (`[196.09..202.72]`, `221.2` dec) | **`202.15 tok/s`** (`[198.34..204.74]`, `222.9` dec) | **`+0.8%` wall** (paired median **`+0.81%`**, range **`-1.65%..+2.09%`**)\* |
| **`llm-ab-bench` Short `conc=2 / 4`** (`T=0`) | `4` trials each | `160.11` / `203.46 tok/s` | **`162.53` / `203.91 tok/s`** | **`+1.5%` / `+0.2%`** |
| **8-Session GPU Batch (`strigid-batch-check`)** | `8` sessions (`0` diffs) | `212.5` AR · `194.4` Verify | **`215.8 tok/s` AR · `202.4` Verify** | **`+1.6%` AR · `+4.1%` `VerifyBatch`** |
| **16-Session GPU Batch (`strigid-batch-check`)** | `16` sessions (`0` diffs) | `270.3` AR · `263.6` Coupled | **`270.9 tok/s` AR · `266.6` Coupled** | **`+0.2%` AR · `+1.1%` Coupled** (`9 > 2,048` tok) |
| **Cold Prefill `8k`** (`pt=[7160,6949,6539,6966]`) | `4` matched trials | `2,868.3` (`[2,847.4..2,890.1]`) | **`2,852.2 tok/s`** (`[2,849.0..2,876.1]`) | **`-0.6%`** (flat; preserves 20-WGP prefill via `idx_side_`) |
| **Cold Prefill `32k`** (`pt=[29691..30102]`) | `4` matched trials | `2,866.8` (`[2,835.0..2,900.0]`) | **`2,842.3 tok/s`** (`[2,824.3..2,867.4]`) | **`-0.9%`** (flat; overlapping ranges) |
| **Cold Prefill `100k`** (`pt=[101661,98003,101330]`) | `3` matched trials | `2,677.4` (`[2,670.8..2,710.9]`) | **`2,655.6 tok/s`** (`[2,653.8..2,681.1]`) | **`-0.8%`** (flat; overlapping ranges) |
| **Coding-Agent `38k` Warm Turn** (`ct_med=95.0`) | **`32/32` token-matched** | `1.592 s` wall (`0.657 s` TTFT) | **`1.549 s` wall (`0.665 s` TTFT)** | **`-2.7%` wall** (`-3.8%` on `4` fixed-64 turns: `1.329 → 1.278 s`) |
| **MTP Draft Acceptance (`~109k` matched tok)** | `108,930` vs `109,036` tok | `73.52%` (`57,107 / 77,678`) | **`75.07%` (`57,426 / 76,499`)** | **`+1.55 pp`** (`slots 4..7`: `81.83% → 81.95%`) |
| **Uncached ViT Vision TTFT (`224² / 1024² / 1540²`)** | `3` trials / res | `0.158 / 1.155 / 2.857 s` | **`0.157 / 1.159 / 2.864 s`** | Unchanged (ViT kernels unchanged in `v0.7.1`) |
| **Structured JSON & Multi-Turn Tool Calls** | `30` JSON · `80` Tools | `30/30` · `80/80` (`0.51 s`) | **`30/30` JSON · `80/80` Tools (`0.46 s`)** | `100%` accuracy + `ALL STRIGID VERIFICATION CHECKS PASSED` |

*\*Early-EOS disclosure on `n=8` sampled (`seed_base=1900`):* Across the 8 tested seed bases (`500, 700, 900, 1100, 1300, 1500, 1700, 1900`), 7 completed all `3,200/3,200` tokens on both versions; on `seed_base=1900`, 1 of 8 `v0.7.1` streams hit natural `stop` at `142` tokens (`2,942/3,200` tokens = `193.04 tok/s` wall / `214.1 tok/s` decode vs `v0.7.0`'s `3,200/3,200` = `199.77 tok/s` wall / `220.8` decode). Per full-budget rules, `seed_base=1900` is archived in [`strigid-v071-conc-sweep.json`](assets/generated/strigid-v071-conc-sweep.json) and excluded from the 7-seed full-budget headline median.

### 3.5 Clean-Boot Memory, Thermal Balance & Audit Notes on Single-Pass vs A/B/B/A Reruns

- **Clean-boot memory & 16-WGP `side_` longevity across all 4 boots (`--sessions 8`, `262,144` ctx):**
  - `v0.7.0` settled `+4 s` post-`PagePool::Warm(8 GiB)`: `A1 = 51,621 MiB` (`50.41 GiB`, `GTT = 70,933 MiB`, `edge = 22°C → 67°C`), `A2 = 51,506 MiB` (`50.30 GiB`, `GTT = 70,895 MiB`, `edge = 28°C → 67°C`), mean **`50.36 GiB`**.
  - `v0.7.1` settled `+4 s` post-`PagePool::Warm(8 GiB)`: `B1 = 51,559 MiB` (`50.35 GiB`, `GTT = 70,956 MiB`, `edge = 30°C → 68°C`), `B2 = 51,650 MiB` (`50.44 GiB`, `GTT = 70,914 MiB`, `edge = 24°C → 67°C`), mean **`50.40 GiB`** (`+17 MiB` internal `ScreenHead` tables within normal OS page-cache noise; `event=side_stream concurrent=true at_init=true after_load=true`, `0` transitions across all boots and `11 s` post-idle sleeps).
- **Why counterbalanced A/B/B/A corrected four initial single-pass deltas:**
  1. **Random-UUID prompt-length drift (`toolcall-greedy` `+6.1% → +0.4%`, `38k` agent warm turn `-18.6% → -2.7%`):** Stock `llm-ab-bench` prepends a random `uuid4` to each request, which caused `v0.7.0` and `v0.7.1` to generate different greedy reply lengths (`461` vs `577` tokens on `toolcall-greedy`, and `96.5` vs `80.0` tokens/turn on `agent`). Feeding identical deterministic per-trial nonces produced **100% matched greedy reply lengths** across all 4 `toolcall-greedy` trials and all 32 `agent` warm turns, isolating the true deltas (`+0.4%` and `-2.7%`).
  2. **Thermal clock state & 20-WGP prefill preservation (`8k` prefill `+4.8% → -0.6%`):** `v0.7.0`'s `side_` stream was already unmasked (`20` WGPs); `v0.7.1` masks `side_` to `16` WGPs for decode and moves prefill overlap onto `idx_side_` (`20` WGPs) to *preserve* 20-WGP prefill. In the earlier non-interleaved runs, `v0.7.0`'s `prefill` ran at the end of a 40-minute thermally soaked session (`2,707.9 tok/s`) whereas `v0.7.1`'s ran right after a cool boot (`2,838.6 tok/s`); under counterbalanced A/B/B/A both engines achieve `~2,852–2,868 tok/s` at `8k` (`< 0.6%` apart).
  3. **Multi-seed sampling variance (`n=8` sampled `+14.2% → +0.8%`):** Comparing a single cold-sweep `v0.7.0` seed (`181.36`) against a single `v0.7.1` seed (`700`, `207.18`) overstated multi-stream sampled gain; across 7 matched full-budget seeds (`500..1700`), both versions sustain `~201–202 tok/s` wall (`~221–223 tok/s` decode, `+0.81%` median paired gain), while overall MTP acceptance genuinely rises **`+1.55 pp` (`73.52% → 75.07%`)** and `think-sampled` rises **`+3.8%`**.
