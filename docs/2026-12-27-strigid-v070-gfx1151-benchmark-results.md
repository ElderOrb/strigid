# 2026-12-27 Strigid `v0.7.0` — `GPU_MAX_HW_QUEUES=2` Dual-Stream Fix, 16-Row 4-Bit RaBitQ Screen, Chunk-Ordered `IQ4_NL` WMMA Prefill & WMMA ViT Vision (`gfx1151`)

This document records the engineering scope, CPU/GPU bit-exactness verification, and controlled hardware benchmarks of **Strigid `v0.7.0`** on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) host running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** with the identical **`Aggressive IQ4_NL` mixed-dense** checkpoint (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.20 GiB`) + native 30-layer `BF16` ViT (`3.14 GiB`) + `128 MiB` `.sngram` table used in `v0.6.0` and `v0.5.0`.

---

## 1. Engineering Scope (`v0.6.0 → v0.7.0`)

Following an upstream dependency audit of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`v0.45.0..main`, Dec 25–26, 2026), ten high-value `nemochonk_nano`, `runtime/cache`, `runtime/constraint`, and `serving/text` improvements were surgically ported onto Strigid's stable C++ serving stack (intentionally skipping upstream's mid-flight C++ → Rust `serving/` scheduler migration) and extended across Strigid's mixed `IQ4_NL + Q8_0 + MXFP4 + FP8-DSA` kernel layout:

1. **`GPU_MAX_HW_QUEUES=2` True Dual-Stream Concurrency (`#2512`, `#2537` — [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp), [`nemochonk_stream_kernels_test.cpp`](../engine/src/models/nemochonk_nano/tests/nemochonk_stream_kernels_test.cpp)):**
   - Under `GPU_MAX_HW_QUEUES=2` (standard for LLM workloads on Strix Halo ROCm 10.1), `v0.6.0`'s synchronous default-stream `hipMemcpy` during MTP sign-head initialization implicitly allocated hardware queue 1 before `side_` was created, causing ROCm's round-robin queue allocator to wrap `side_` back onto hardware queue 0 alongside `stream_`.
   - `Engine::Impl` now creates `stream_` and `side_` back-to-back before any default-stream transfer, converts `MtpPrepare` uploads to `hipMemcpyAsync(..., stream_)`, and runs a clock64 overlap probe (`StreamsConcurrent`) at startup and after `VisionEncoder::Upload` (`event=side_stream concurrent=true at_init=true after_load=true`) plus a zero-allocation double-checked re-probe after `>= 10 s` of engine inactivity (`MaybeReprobeSideStream`, confirming any `true → false` drop twice so background `ComponentCacheResources` snapshot DMAs sharing one of the 2 hardware queues cannot cause a transient `4.4 ms` false negative). Both a 25-stream async upload/cache-transfer churn test (`strigid-stream-kernels-test --queues 2`: `5/5` before and `5/5` after churn & idle) and live serving logs confirm that Linux ROCm 10.1 binds each `hipStream_t` permanently to its hardware queue at creation time and never reassigns an idle `side_` back onto `stream_`'s queue.
2. **16-Row 4-Bit RaBitQ `ScreenHead`, Dual-Issue `kPaired` `IQ4_NL`/`Q8_0` `GemvQ8Rows` & Single-Launch Batched MTP (`#2579`, `#2580` — [`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip), [`nemochonk_kernels.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hip), [`nemochonk_mega_spec.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_spec.hip), [`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip)):**
   - **16-row 4-bit RaBitQ `ScreenFourBitsKernel`:** Upgrades the 2nd-round RaBitQ head screen from 2-bit to packed 4-bit across up to 16 rows simultaneously, shrinking exact `Q8_0` LM-head candidates per verified row **`4.1×`** (from `537.2` in `v0.6.0` down to **`130.2` candidates/row** in `strigid-spec-check`, cutting 3-row screened verification latency from `19.30 ms` to **`18.96 ms`** and lifting pure-AR decode to **`73.1 tok/s`**).
   - **Dual-issue `kPaired` `GemvQ8Rows` (`IQ4_NL` & `Q8_0`):** Pairs adjacent `v_dot4_i32_iu8` row accumulators (`rows >= 2`) for both `Q8_0` and `UnpackIq4Nl16` `IQ4_NL` tiles so RDNA 3.5 Wave32 SIMDs dual-issue dot instructions while sharing unpacked weight registers across paired rows.
   - **Single-launch `AcceptBatch`, `LanesFollow` & `MtpEmbedNormBatch` + `#2579` 16-lane fix:** Replaces per-lane host loops during multi-user speculative verification with single-launch batched kernels (`GdpReplayRowsBatch`, `ScatterRows`, `MqaStoreKv` + Strigid's split `Q8_0` `b.mqa_idx_k`, and `GdpBatchMega`), lifting like-for-like 8-session `strigid-batch-check` screened `DecodeBatch` from `200.6` to **`212.5 tok/s` (`+5.9%`)** and widening `IdxScoreLanes` (`8 → 16` lanes) so 16 concurrent long-context (`> 2,048`-token) sessions verify without bounds errors (**`270.3 tok/s`** 16-session screened `DecodeBatch`, **`263.6 tok/s`** coupled `VerifyBatch`).
3. **Single-Arena Chunk-Ordered `[k/64][n][2]` `IQ4_NL`/`Q8_0` Prefill Scales, 2-Chunk `SwapHalves` WMMA Loads, `131k`-Bitmap `FP8` DSA Top-K & Reordered Batched GDP Waves (`#2583` — [`nemochonk_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefill.hip), [`nemochonk_mega_misc.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_misc.hip), [`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip)):**
   - Packs all `321` `[k/64][n][2]` `half2` chunk-ordered scale tables (`w.d_by_chunk`, `339 MiB`, preserving non-null `w.d` across all `IQ4_NL` and `Q8_0` matrices) into a single 256-byte-aligned contiguous device arena and adds 2-chunk (`64`-element) `SwapHalves` WMMA cache-line loads for both `IQ4_NL` (`UnpackIq4Nl16U` on `b0.x`/`b0.y` and `b1.x`/`b1.y`) and `Q8_0`.
   - Replaces two-pass DSA `TopK` scanning with a register + `131,072`-key (`4,096 × uint32`) LDS-bitmap `FP8 E4M3FN` top-`2,048` selector (with out-of-LDS fallback verified past `140,001` keys) and reorders `GdpBatchMega` wave scheduling (`blockIdx.x = head, blockIdx.y = lane`) for better L2 locality across concurrent sessions.
4. **WMMA 30-Layer ViT Vision Encoder & Multi-User Yield Hooks (`#2598` — [`nemochonk_vision_kernels.hip`](../engine/src/models/nemochonk_nano/vision/nemochonk_vision_kernels.hip), [`nemochonk_vision_wmma.hpp`](../engine/src/models/nemochonk_nano/vision/nemochonk_vision_wmma.hpp), [`nemochonk_vision_encoder.hip`](../engine/src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hip)):**
   - Replaces scalar/dot ViT projections and attention with RDNA 3.5 `v_wmma_f32_16x16x16_f16` matrix tiles (`LinearTile`, `AttentionScoresKernel`, `AttentionValuesKernel`, `GeluSiluMul`, `PatchEmbedKernel`, `MergingLayerNorm`) plus `WeightUpload` staging and between-layer `YieldFn` hooks so concurrent text decodes are not stalled by large image encodes — cutting cold uncached HTTP ViT TTFT by **`14.9%–24.1%` (`1.18×–1.32×` faster)** across `224×224` through `1540×1540`.
5. **Prompt-Cache `ReclaimState` Segfault Fix, Streaming Checksum Hardening, Bounded JSON-Schema Compilation & Aligned Replay Budget (`#2541`, `#2542`, `#2522`, `#2523`):**
   - Fixes a `ReclaimState` dangling/null state-eviction crash under RAM pressure (`#2541` — directly exercising Strigid's `RelieveHostPressure` path before `MiniMax-H3-Image` diffusion jobs) and hardens streaming checkpoint checksums (`#2542`).
   - Enforces bounded work/NFA/DFA budgets on pathological JSON-schema tool grammars (`#2522`) and aligns replay shared-state accounting (`#2523`).

---

## 2. Bit-Exactness & GPU Parity Verification (`gfx1151`)

All 7 build-time CPU test binaries and all 10 `gfx1151` GPU micro-kernel and 95B full-model bit-exactness oracles passed with **`0` differences** (archived in [`assets/generated/oracle_parity_v070.txt`](assets/generated/oracle_parity_v070.txt)):

| Verification Suite | Scope on `gfx1151` (`Aggressive IQ4_NL` + `__embedded__` MTP) | Result |
|---|---|---|
| Build-time CPU gates (`7` suites) | `strigid_core_tests` (`9/9`), `cache_retention_test` (`#2541`), `cache_streaming_test` (`#2542`), `json_schema_test` (`#2522`), `probe_test`, `text_test` (`122/122`), `coupled_test` (`400k/400k` `CollectNear`) | **`ALL PASS` (`0` failed)** |
| `strigid-stream-kernels-test` | `MoeUp`/`MoeDown` (`rows=1..16`), `MoeGemm` (`rows=1..2048`), plus `StreamsConcurrent` under `GPU_MAX_HW_QUEUES=1` (`0/5`) vs `GPU_MAX_HW_QUEUES=2` (`5/5` init & `5/5` after 25-stream async churn + idle) | **`0` diffs · `5/5` 2-queue persistent (`PASS`)** |
| `strigid-vision-kernels-test` | All `#2598` WMMA ViT kernels (`patches`, `norm`, `merging norm`, `projection`, `linear`, `GELU`, `gated FFN`, `merger`, `Q/K/V`, `attention 4..1100`) vs `FP64` reference | **`ALL PASS` (`max relative L2 = 3.01e-4`, within `5e-4` / `1e-3` limits)** |
| `strigid-activations-test` & `recurrence-test` | `Relu2x8` & `Silu8` over **all $2^{32}$ IEEE-754 `FP32` inputs**; `GdpRecurPrefill` vs `GdpRecur` across `1..333` rows | **`0 / 2^32` differ · Bit-identical (`PASS`)** |
| `strigid-indexer-test` | Register + `131,072`-key LDS-bitmap `FP8 E4M3FN` `TopK` vs host sort (up to `140,001` keys > bitmap) + `40/40` tie/run/tree stress cases | **`0` failures · `40/40` exact (`PASS`)** |
| `strigid-gemv-bench` & `prefill-bench --check-only` | Dual-issue `kPaired` `IQ4_NL` + `Q8_0` `GemvQ8`, `[k/64][n][2]` `scales by chunk: whole PASS`, 2-chunk `SwapHalves` `GemmQ8` (`F16 inputs: PASS`), `MoeRegW`, `AttentionPrefill` (`1..4096`) | **`ALL CHECKS PASS` (`0` failures)** |
| `strigid-rollback-check` | Zero-copy `GdpReplayRows` & `GdpReplayRowsBatch` across prompts `32`, `240`, `2030`, `2100` (`46,256`-tok corpus), `verify 1..8 keep 1..8`, `tree 1/2`, `VerifyBatch` vs 1-token AR | **`yes` (`0` differences)** |
| `strigid-spec-check` | `AR == 4-bit RaBitQ Screened (73.1 tok/s, 130.2 cand/row) == MTP2 == Chunk 77 == Tree4 == Planned Tree (118.5 tok/s) == CoupledSampling == Guided Grammar (110.8 tok/s)` | **Every check `yes` (`0` diffs)** |
| `strigid-batch-check` (**`8` & `16` sessions**) | **`8` sessions** (`212.5 tok/s` vs `v0.6.0`'s `200.6`, **`+5.9%`**) & **`16` sessions** (`9 > 2,048` tok: **`270.3 tok/s`** `DecodeBatch`, `204.9` `VerifyBatch`, `263.6` `Coupled VerifyBatch` == serial) | **All `8/8` & `16/16` `identical` (`0` diffs)** |

---

## 3. End-to-End Strix Halo (`gfx1151`) Benchmark Results (`v0.7.0` vs `v0.6.0` vs `v0.5.0` vs `v0.4.0`)

![Strigid v0.6.0 → v0.7.0 Dual-Stream HW Queues, 4-Bit RaBitQ Screen, Chunk-Scale WMMA & WMMA ViT Gains](assets/images/strigid-v070-gains.png)

All HTTP benchmarks were measured on client wall-clock over streaming `/v1/chat/completions` on isolated loopback (`127.0.0.1:18735`) with identical model weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf` + `mmproj-BF16.gguf` + `nemochonk.sngram`), `--context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp`, and `--sessions 8`.

Raw outputs: [`strigid-v070-summary.json`](assets/generated/strigid-v070-summary.json), [`strigid-v070-det.json`](assets/generated/strigid-v070-det.json), [`strigid-v070-conc-sweep.json`](assets/generated/strigid-v070-conc-sweep.json), [`strigid-v070-vit-bench.json`](assets/generated/strigid-v070-vit-bench.json), [`gemv_bench_v070.txt`](assets/generated/gemv_bench_v070.txt), and [`oracle_parity_v070.txt`](assets/generated/oracle_parity_v070.txt).

### 3.1 `llm-ab-bench` Single-Stream Decode (3-Trial Medians, Random UUID Nonce per Trial)

Fixing `GPU_MAX_HW_QUEUES=2` stream creation order (`event=side_stream concurrent=true`) alongside 4-bit RaBitQ `ScreenHead` (`130.2` candidates/row) and dual-issue `kPaired` `IQ4_NL`/`Q8_0` `GemvQ8Rows` boosted single-stream decode across every greedy and tool-calling workload, pushing sustained `think-greedy` past `101 tok/s`, `code-greedy` to `119.4 tok/s`, and `edit-greedy` to `158.5 tok/s` (`163.0 tok/s` peak):

| Workload | `v0.4.0` (`Q8_0`) | `v0.5.0` (`IQ4_NL`) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` Median (`tok/s`) | `v0.7.0` Peak Trial | `v0.6.0 → v0.7.0` | `v0.5.0 → v0.7.0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`edit-greedy`** | `73.38` | `83.32` | `155.41` | **`158.48`** (`148.36` wall) | **`162.98`** | **`+2.0%`** (`+4.4%` pk) | **`+90.2%` (`2.16×` v0.4)** |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `85.48` | `100.11` | `134.53` | **`136.65`** (`129.18` wall) | **`138.62`** | **`+1.6%`** | **`+36.5%`** |
| **`toolcall-greedy`** | `66.32` | `77.56` | `119.50` | **`124.76`** (`119.27` wall) | **`132.35`** | **`+4.4%`** (`+10.5%` pk) | **`+60.9%`** |
| **`code-greedy`** | `60.09` | `71.09` | `107.87` | **`119.36`** (`116.73` wall) | **`119.82`** | **`+10.7%`** | **`+67.9%` (`1.99×` v0.4)** |
| **`think-greedy`** | `62.41` | `74.50` | `91.78` | **`101.75`** (`99.60` wall) | **`103.99`** | **`+10.9%`** | **`+36.6%`** |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `64.13` | `75.73` | `93.97` | **`98.93`** (`96.38` wall) | **`100.39`** | **`+5.3%`** | **`+30.6%`** |
| **`code-sampled`** (`T=1, p=0.95, k=20`) | `58.00` | `69.49` | `98.40` | **`98.43`** (`96.67` wall) | **`105.48`** | **`+0.0%`** (`+7.0%` pk) | **`+41.6%`** |
| **`prose-greedy`** | `55.22` | `64.24` | `84.11` | **`94.35`** (`92.86` wall) | **`96.37`** | **`+12.2%`** | **`+46.9%`** |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `59.16` | `71.66` | `80.49` | **`80.49`** (`79.25` wall) | **`81.61`** | **`0.0%`** | **`+12.3%`** |
| **`prose-sampled`** (`T=1, p=0.95, k=20`) | `52.28` | `62.66` | `74.96` | **`76.83`** (`75.87` wall) | **`77.89`** | **`+2.5%`** | **`+22.6%`** |

*(Note on flat / within-noise single-stream workloads: `code-sampled` 3-trial median is flat at `98.40 → 98.43 tok/s` with peak trial rising to `105.48 tok/s`; `think-sampled` is flat at `80.49 → 80.49 tok/s` (`81.61` pk); and the 1-trial short deterministic probes in §3.2 sit within `~0.3%–3.6%` run-to-run variance at `117.2–151.0 tok/s` vs `118.2–152.8 tok/s` in `v0.6.0`.)*

### 3.2 Deterministic 6-Prompt Reasoning & Coding Probes (`temperature = 0`)

| Task (`Verification Criterion`) | `v0.5.0` (`IQ4_NL`) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` (`IQ4_NL`) | `v0.5.0 → v0.7.0` | Verification |
|---|---:|---:|---:|---:|---|
| **`math`** (`47 * 70 + 15 = 3305`) | `103.56` | `152.81` | **`151.00 tok/s`** (`133.29` wall) | **`+45.8%`** | Exact `3305` |
| **`code`** (`C++20 binary search`) | `89.75` | `138.17` | **`136.87 tok/s`** (`129.16` wall) | **`+52.5%`** | Complete C++20 + 3 `assert`s |
| **`json`** (`primes < 15, count: 6, sum: 41`) | `95.14` | `127.94` | **`128.37 tok/s`** (`107.97` wall) | **`+34.9%`** | Exact `{"primes":[2,3,5,7,11,13],"count":6,"sum":41}` |
| **`logic`** (`bat & ball = 5 cents`) | `90.14` | `125.62` | **`125.04 tok/s`** (`117.97` wall) | **`+38.7%`** | Exact `5 cents` + algebraic proof |
| **`hard_dag_json`** (`shortest path 0..4`) | `99.51` | `124.83` | **`120.28 tok/s`** (`108.84` wall) | **`+20.9%`** | Exact `{"dist":[0,3,2,8,10],"path_to_4":[0,2,1,3,4]}` |
| **`hard_mod_math`** (`7^2026 + 13^2026 mod 100`) | `90.50` | `118.18` | **`117.18 tok/s`** (`115.61` wall) | **`+29.5%`** | Exact `ANSWER: 58` |

### 3.3 Like-for-Like Multi-User Concurrency (`1..8` HTTP Streams & `8` / `16`-Session GPU Batch), Cold Prefill (`8k..100k`) & Quality Gates

Every concurrency comparison below is strictly like-for-like — comparing **`llm-ab-bench` directly to `llm-ab-bench`**, **matched back-to-back full-budget (`400 / 800 / 1600 / 3200`-token, 100% stream completion) `conc_sweep` directly to `conc_sweep`** ([`strigid-v070-conc-sweep.json`](assets/generated/strigid-v070-conc-sweep.json)), and **8-session `strigid-batch-check` directly to 8-session `strigid-batch-check`** (reporting 16-session `strigid-batch-check` separately as a new long-context capability enabled by `#2579` + `#2580`):

| Metric (Strictly Matched Benchmark Harness) | `v0.5.0` (`IQ4_NL`) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` (`IQ4_NL`, `--sessions 8`) | Like-for-Like `v0.6.0 → v0.7.0` Delta & Notes |
|---|---:|---:|---:|---|
| **Matched Sweep `n=1` Greedy** (`400/400` tok) | — | `90.51` (`94.4` dec) | **`108.17 tok/s` (`113.6` dec)** | **`+19.5%` wall (`+20.3%` decode)**; `113.36`/stream (`63.2%` MTP acc) |
| **Matched Sweep `n=2` Greedy** (`800/800` tok) | — | `135.81` (`144.5` dec) | **`145.19 tok/s` (`154.4` dec)** | **`+6.9%` wall (`+6.9%` decode)**; `77.30`/stream (`0.329 s` max TTFT) |
| **Matched Sweep `n=4` Greedy** (`1,600/1,600` tok) | — | `172.87` (`187.6` dec) | **`178.80 tok/s` (`194.1` dec)** | **`+3.4%` wall (`+3.5%` decode)**; `48.58`/stream (`75.8%` MTP acc) |
| **Matched Sweep `n=8` Greedy** (`3,200/3,200` tok) | *(4-slot cap)* | `195.00` (`215.4` dec) | **`214.42 tok/s` (`238.4` dec)** | **`+10.0%` wall (`+10.7%` decode)**; `28.89`/stream (`78.5%` MTP acc) |
| **Matched Sweep `n=1 / 2 / 4 / 8` Sampled (`T=1`)** | — | `91.6 / 116.9 / 143.6 / 165.6` | **`86.3 / 122.5 / 158.0 / 181.4`** | **`-5.9%` @ `1` · `+4.8%` @ `2` · `+10.0%` @ `4` · `+9.5%` @ `8` (`198.7` dec)** |
| **`llm-ab-bench` `conc=2`** (variable short prompts) | `106.61 tok/s` | `156.56 tok/s` | **`153.27 tok/s`** (`153.22` rerun) | **`-2.1%` wall** (`+2.5%` per-stream gen: `86.04 → 88.22 tok/s`) |
| **`llm-ab-bench` `conc=4`** (variable short prompts) | `122.68 tok/s` | `180.49 tok/s` | **`198.56 tok/s`** (`187.19` rerun) | **`+10.0%` (`+3.7%` rerun) vs `180.49`** (`51.80 → 55.39`/stream; `+61.9%` vs `v0.5.0`) |
| **8-Session GPU Batch (`strigid-batch-check --batch 8`)** | *(8-lane cap)* | `200.6 tok/s` | **`212.5 tok/s` AR · `194.4` Verify** | **`+5.9%` like-for-like** (`8/8` sessions identical, `0` diffs) |
| **16-Session GPU Batch (`strigid-batch-check --batch 16`)** | *(unsupported)* | *(8-lane cap)* | **`270.3 tok/s` AR · `263.6` Coupled** | New **16-session** mode (`9 > 2,048` tok, `4.87×` serial, `0` diffs; `#2579`) |
| **Cold Prefill `8k` (`6,957` tok)** | `2,290.3 tok/s` | `2,723.4 tok/s` | **`2,707.9 tok/s` (`2,722.4` pk, `2.56 s`)** | **`-0.6%`** (flat / within noise; `+18.2%` vs `v0.5.0`, `+13.8%` vs `Q8_0`) |
| **Cold Prefill `32k` (`27,822` tok)** | `2,193.6 tok/s` | `2,668.8 tok/s` | **`2,726.0 tok/s` (`2,743.2` pk, `10.14 s`)** | **`+2.1%` median / `+2.8%` peak** (`+24.3%` vs `v0.5.0`, **`+17.1%` vs `Q8_0`**) |
| **Cold Prefill `100k` (`99,832` tok)** | `2,166.0 tok/s` | `2,570.1 tok/s` | **`2,644.5 tok/s` (`2,647.8` pk, `37.75 s`)** | **`+2.9%` (`-1.10 s` TTFT)** (`+22.1%` vs `v0.5.0`, LDS-bitmap `FP8` DSA + chunk scales) |
| **Coding-Agent `38k` Warm TTFT (`16` turns)** | `0.79 s` | `0.68 s` | **`0.67 s` median (`0.57 s` min, `0.83 s` max)** | `16 / 16` tool-call turns up to `38,042` tok |
| **MTP Draft Acceptance Rate (`44,973` gen tok)** | `54.22%` | `74.29%` | **`74.46%` (`25,375 / 34,078`)** | **`83.33%`** (`1,400 / 1,680`) across 8-stream batched slots `4..7` |
| **Structured JSON & Multi-Turn Tool Calls** | `30/30` · `80/80` (`0.63 s`) | `30/30` · `80/80` (`0.52 s`) | **`30/30` JSON · `80/80` Tools (`0.50–0.51 s`)** | `100%` accuracy + `#2522` bounded grammar compilation |

### 3.4 Controlled 4-Resolution WMMA ViT Vision TTFT (`#2598`) & Co-Resident `MiniMax-H3-Image` (`#2541`)

Measured end-to-end over HTTP `/v1/chat/completions` (`max_tokens=1`, unique deterministic noise PNGs per trial so neither the image cache nor the prompt cache could short-circuit the 30-layer `BF16` ViT encoder, 3 trials per resolution after 1 warmup on identical hardware; raw data in [`strigid-v070-vit-bench.json`](assets/generated/strigid-v070-vit-bench.json)):

| Image Resolution | Total Prompt Tokens (Image + Prompt) | `v0.6.0` Median HTTP TTFT | `v0.7.0` Median HTTP TTFT (WMMA ViT) | End-to-End HTTP TTFT Reduction & Speedup |
|---|---:|---:|---:|---|
| **`224 × 224` (`strigid-verify-suite.py` pure red)** | `~90` tok | `0.14 s` | **`0.14 s`** (`0.19 s` turn-2) | Sub-150 ms small-icon / UI-crop floor preserved |
| **`224 × 224` (uncached noise PNG, 3-trial median)** | `90` tok | `0.1852 s` | **`0.1576 s`** (`[0.1572, 0.1576, 0.1577]`) | **`-14.9%` (`1.18×` faster)** |
| **`640 × 480` (uncached noise PNG, 3-trial median)** | `450` tok | `0.5105 s` | **`0.4059 s`** (`[0.4059, 0.4076, 0.4046]`) | **`-20.5%` (`1.26×` faster)** |
| **`1024 × 1024` (uncached noise PNG, 3-trial median)** | `1,424` tok | `1.5213 s` | **`1.1546 s`** (`[1.1604, 1.1546, 1.1532]`) | **`-24.1%` (`1.32×` faster, `-0.37 s`)** |
| **`1540 × 1540` (max ViT grid, 3-trial median)** | `3,098` tok | `3.7575 s` | **`2.8574 s`** (`[2.8459, 2.8580, 2.8574]`) | **`-24.0%` (`1.32×` faster, `-0.90 s`/image)** |

*(Note: because end-to-end HTTP TTFT includes base64 PNG decode, 95B LLM trunk prefill of `90..3,098` visual tokens, and SSE first-token serialization, the `-24.1%` / `-0.90 s` wall-clock reduction reflects the isolated `1.5×–2.5×` WMMA ViT encoder speedup directly over the OpenAI HTTP boundary.)*

**Post-100k Co-Resident `MiniMax-H3-Image` Hand-Off & `#2541` `ReclaimState` Verification:**
- Immediately after the full `100k` prefill + 16-turn `38k` agent + 30-run decode + concurrency + 110-request quality suite (`11.82 GiB` live prompt-cache ledger, `42,285 MiB` = `41.29 GiB` host `MemAvailable`), `strigid-verify-suite.py --check-vision --check-image-gen` triggered `StrigidMemoryArbiter` cache reclamation (`ReclaimState`, `#2541`) and ran a cold `1024×1024` `MiniMax-H3-Image` diffusion job (`67.46 s`), followed by an immediate **`0.30 s` chat turn** (`2.6×` faster than `v0.6.0`'s `0.79 s` post-image resume) with **`22,261 MiB` (`21.74 GiB`) `MemAvailable` free**.

### 3.5 Clean-Boot Unified-Memory Audit (`55.2 GiB` vs `50.2 GiB` Free RAM Explained)

An apparent `~5 GiB` drop between `v0.6.0`'s originally reported `55.2 GiB` clean-boot `MemAvailable` and `v0.7.0`'s `49.95 GiB` was traced by running back-to-back clean boots of `localhost/strigid:v0.6.0` and `localhost/strigid:v0.7.0` (`--sessions 8`, `--context 262144`, `--cache-ram-bytes 17179869184`) while sampling `/proc/meminfo` (`MemAvailable`) and `/sys/class/drm/card*/device/mem_info_gtt_used` (`GTT_used`) at identical milestones (archived in `clean_boot_memory_mib` inside [`strigid-v070-summary.json`](assets/generated/strigid-v070-summary.json)):

| Boot Milestone (`--sessions 8`, `262,144` ctx) | `v0.6.0` `MemAvailable` | `v0.6.0` `GTT_used` (`state_pooled`) | `v0.7.0` `MemAvailable` | `v0.7.0` `GTT_used` (`state_pooled`) | True Like-for-Like Delta |
|---|---:|---:|---:|---:|---|
| **Pre-boot host baseline** | `123,021 MiB` (`120.14 GiB`) | `17 MiB` | `123,064 MiB` (`120.18 GiB`) | `17 MiB` | `+43 MiB` host baseline |
| **At `event=load_completed` (`t ≈ 24–28 s`)** | `56,211 MiB` (`54.89 GiB`) | `66,304 MiB` (`5,120 MiB` pooled) | `55,796 MiB` (`54.49 GiB`) | `66,513 MiB` (`5,182 MiB` pooled) | **`+209 MiB` GTT · `-65 MiB` RSS** |
| **Settled `+3 s` post-`PagePool::Warm(8 GiB)`** | **`51,755 MiB` (`50.54 GiB`)** | **`70,754 MiB`** (`8,192 MiB` pooled) | **`51,399 MiB` (`50.19 GiB`)** | **`70,915 MiB`** (`8,192 MiB` pooled) | **`+161 MiB` GTT / `+399 MiB` RAM** |
| **After 1st warmup turn (`Session 0` mapped)** | `~51,454 MiB` (`50.25 GiB`) | `~71,050 MiB` | `51,146 MiB` (`49.95 GiB`) | `~71,170 MiB` | **`~+0.30 GiB` net (`339 MiB` scales)** |

**Why the two earlier doc numbers differed by `~5 GiB` despite `+0.16–0.39 GiB` true delta:**
1. **`PagePool::Warm` asynchronous `8 GiB` state-page pre-allocation (`state_page_pool.hpp:279`, `kWarmCapBytes = 8 GiB`):** When `--sessions 8` reserves `20.25 GiB` (`state_reserved_mib=20736`) of demand-mapped session state, a background thread (`PagePool::Run()`) asynchronously pre-creates `4,096 × 2 MiB = 8.0 GiB` of physical `hipMemCreate` GTT pages so later prefill/decode passes map `2 MiB` pages in `~8 µs` rather than `50–80 µs`. At `event=load_completed` (where `v0.6.0`'s `55.2 GiB` doc figure was sampled on Dec 25), only `~5.0 GiB` of the `8.0 GiB` pool had been created; over the next `~1.5 s`, the remaining `~3.0 GiB` of warm state pages + `2.0 GiB` `CommittedBackingPool` finish settling on **both** `v0.6.0` (`50.54 GiB` free) and `v0.7.0` (`50.19 GiB` free).
2. **Exact `v0.6.0 → v0.7.0` internal memory accounting:** `+339 MiB` single-arena `[k/64][n][2]` chunk-ordered prefill scales (`#2583`), `-88 MiB` 4-bit RaBitQ `ScreenHead` table shrinkage (`#2580`), and `-65 MiB` host RSS / zero `hipBLAS` workspace from standalone WMMA ViT kernels (`#2598`, using `Staging::kSmall` `48 MiB` upload staging) — yielding **`+161 MiB` net GTT (`+0.39 GiB` host RAM)** at settled idle.

### 3.6 `strigid-gemv-bench --compare 1 3` Microbenchmark (`gfx1151`, [`gemv_bench_v070.txt`](assets/generated/gemv_bench_v070.txt))

| Projection | Shape (`N × K`) | `v0.7.0 Q8_0` (`rows=1 / 3`) | `v0.7.0 IQ4_NL` (`rows=1 / 3`) | Peak Bandwidth (`%` of `256 GB/s`) | Notes |
|---|---|---:|---:|---:|---|
| **`head`** (`Q8_0` LM head) | `262,144 × 3,072` | `3,498.8 / 3,524.9 µs` | `1,898.7 / 1,937.6 µs` | **`244.6 GB/s` (`95.5%`)** | Screened via 16-row 4-bit RaBitQ `ScreenHead` (`~130` exact rows/row) |
| **`gdp_qkvg`** (32× GDP `q|k|v|gate`) | `18,432 × 3,072` | `257.5 / 257.4 µs` (`233.8 GB/s`) | **`142.5 / 145.6 µs`** | **`223.6 GB/s` (`87.3%`)** | **`1.81×` faster** than `Q8_0`; fused in `GdpMegaKernel` + `kPaired` `GemvQ8Rows` |
| **`dense_up`** (4× dense FFN) | `12,288 × 3,072` | `175.7 / 174.2 µs` (`230.2 GB/s`) | **`98.6 / 100.5 µs`** | **`215.4 GB/s` (`84.1%`)** | **`1.78×` faster** than `Q8_0` |
| **`mqa_out`** (8× global MQA out) | `3,072 × 4,096` | `60.4 / 68.7 µs` (`221.4 GB/s`) | **`34.2 / 38.1 µs`** | **`207.2 GB/s` (`80.9%`)** | **`1.77× / 1.80×` faster** |
| **`up_shexp`** (28× shared expert) | `4,096 × 3,072` | `61.8 / 60.5 µs` (`221.0 GB/s`) | **`35.7 / 37.9 µs`** | **`198.0 GB/s` (`77.3%`)** | Truly concurrent on `side_` under `GPU_MAX_HW_QUEUES=2` (`#2512`) |
| **`gdp_out`** (32× short-`K` GDP out) | `3,072 × 1,536` | `23.8 / 24.5 µs` (`211.1 GB/s`) | **`14.4 / 15.7 µs`** | **`184.5 GB/s` (`72.1%`)** | Fused striped tail inside `GdpMegaKernel` |
