# 2026-12-28 Strigid `v0.7.1` — 3-Stage Column-Scaled `ScreenHead`, 15-Token Context Copies, 16-WGP `side_` Masking & Demotion-Safe Prompt Cache (`gfx1151`)

This document records the engineering scope, CPU/GPU bit-exactness verification, and controlled hardware benchmarks of **Strigid `v0.7.1`** on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) host running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** with the identical **`Aggressive IQ4_NL` mixed-dense** checkpoint (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.20 GiB`) + native 30-layer `BF16` ViT (`3.14 GiB`) + `128 MiB` `.sngram` table used in `v0.7.0`, `v0.6.0`, and `v0.5.0`.

---

## 1. Engineering Scope (`v0.7.0 → v0.7.1`)

Two post-`v0.45.0` [`gufo-org/gufo`](https://github.com/gufo-org/gufo) commits from December 28, 2026 — **`#2652` (`07845ea9b0`)** and **`#2649` (`79e01bbc4e`)** — were ported onto Strigid's pinned ROCm 10.1 (`gfx1151`) stack and extended across Strigid's `Aggressive IQ4_NL` + `FP8` DSA + `O(1)` `262k` `StrigidSessionLookup` pipeline:

1. **3-Stage Column- & Mean-Scaled `ScreenHead` (`#2652` — [`nemochonk_head_screen.hpp`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp), [`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Pre-scales each of the `3,072` output-head columns at load time using an analytical `output_norm_` gain and column-RMS fit (`kGain = 2.36`, `kColumn = 0.676`, plus 8 massive-activation outlier ratios led by dim `2953` at `31.1×`), scales the head's mean-row direction by `kMeanScale = 0.3` (applying exact inverse transforms to every head input), and splits the rotated RaBitQ sketch into **3 progressive pruning stages**:
     1. **Stage 1 (`ScreenKernel`):** 1-bit bound over the first `2,048` (`2/3`) rotated dimensions (`prefix`), cutting initial head-sketch memory reads by `33%`.
     2. **Stage 2 (`ScreenRestKernel`):** Evaluates the remaining `1,024` 1-bit sign dimensions (`rest[0..31]`) only on rows surviving Stage 1.
     3. **Stage 3 (`ScreenExactKernel`):** Evaluates the 2nd bit (`rest[32..127]`) on Stage 2 survivors before computing exact `GemvQ8`-arithmetic logits on the final candidates.
   - Shrinks exact `Q8_0` LM-head evaluations per verified row **`4.0×` vs `v0.7.0`** (`130.2 → 32.9` candidates/row; **`16.3×` vs `v0.6.0`'s `537.2`**) and `min_p` margin survivors **`3.5×`** (`854.5 → 242.8` finite rows/step), lifting pure-AR decode (`MTP off`) from `73.1` to **`74.0 tok/s`** and cutting 3-row screened verification latency from `18.96 ms` to **`18.74 ms`** while adding only `+17.0 MiB` (`+1 MiB` `prefix_scales` + `+16 MiB` Stage-1 survivor list).
2. **Interleaved `SignRow(slot, n)` MTP Shortlist (`#2652` — [`nemochonk_draft_head.hpp`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp), [`nemochonk_draft_head.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip), [`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip)):**
   - Interleaves vocabulary rows across the `128` `2,048`-row sign-head chunks (`slot % 2048 * chunks + slot / 2048`) so adjacent BPE token IDs (which cluster by script, whitespace, and punctuation) no longer crowd out top-`16` chunk slots (`0.3%` shortlist argmax miss rate vs `2.1%` on contiguous chunks).
   - Cuts MTP draft latency (`1.81 → 1.79 ms`/step) and lifts overall MTP draft acceptance across the full 5-suite benchmark (`34,278` generated tokens) from `74.46%` to **`75.51%` (`+1.05 pp`; `86.16%` across 8-stream batched slots `4..7`)**, boosting matched full-budget sampled (`T=1.0`) concurrency throughput by **`+8.8%` to `+14.2%`** across `1..8` streams.
3. **15-Token (`16`-Row) Zero-MTP Context Copies + MTP-Confirmed 7-Token Copies + `O(1)` `262k` `FindLongRangeCopy` (`#2652` + Strigid extension — [`nemochonk_coupled.cpp`](../engine/src/models/nemochonk_nano/nemochonk_coupled.cpp), [`nemochonk_speculative.cpp`](../engine/src/models/nemochonk_nano/nemochonk_speculative.cpp), [`strigid_speculative_lookup.cpp`](../engine/src/models/nemochonk_nano/strigid_speculative_lookup.cpp), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Widens single-session `Engine::Verify` to `kMaxCopyRows = 16` (`kCopyDepth = 15`), widens `GdpReplay::path` from `uint32_t` to `uint64_t` (`kChainPath = 0xFEDCBA9876543210u`), and splits `IndexerTopKDecodeFiltered` into `8`-row parts for `rows = 9..16`.
   - Inside `RunNemoChonkTreeStep`, matches of `>= 16` tokens (`kCopySure`) propose **15 copied tokens in one trunk pass with zero MTP draft launches**, while shorter matches of `4..15` tokens (`>= 8` when grammar-guided) run **one** MTP draft step and take **7 copied tokens** (`kLookupDepth`) whenever `d.best == copy.tokens.front()` (avoiding wasted 8-row verifications when an edit diverges).
   - Extended beyond upstream `FindCopy`'s `16,384`-token window via `StrigidSessionLookup::FindLongRangeCopy`, which queries Strigid's `O(1)` 3-gram ring hash table across the full `262k` session history whenever `pos0 > 16,384`.
   - Lifts 3-trial `llm-ab-bench` **`edit-greedy` by `+10.2%` (`158.48 → 174.65 tok/s` median, `181.38 tok/s` peak!)** and **`toolcall-greedy` by `+6.1%` (`124.76 → 132.32 tok/s` median, `133.83` peak)**.
4. **16-of-20 WGP Decode `side_` Masking & 20-WGP `idx_side_` Prefill Overlap (`#2652` — [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)):**
   - Restricts decode's routed-expert `side_` stream on `gfx1151` (`20` WGPs = `40` CUs) to `16` WGPs via `hipExtStreamCreateWithCUMask` (`kMask = 0xFFFFU`) so short main-stream launches always find `4` free WGPs without queue-slot stalls — verified `event=side_stream concurrent=true at_init=true after_load=true` with `0` transitions under `GPU_MAX_HW_QUEUES=2`.
   - Moves prompt-prefill's `beside` shared-expert and `latent_down` overlap from the 16-WGP-masked `side_` stream onto the unmasked 20-WGP `idx_side_` stream (idle during prefill), lifting **`8k` cold prefill by `+4.8%` (`2,707.9 → 2,838.6 tok/s`, `2,840.8` peak)** and **`32k` cold prefill to `2,759.5 tok/s` (`2,790.4` peak)** while cutting 16-turn `38k` coding-agent per-turn wall latency by **`-18.6%` (`1.77 → 1.44 s`)**.
5. **Demotion-Safe Queued Prompt Checkpoints (`#2649` — [`streaming.hpp`](../engine/src/runtime/cache/streaming.hpp), [`streaming.cpp`](../engine/src/runtime/cache/streaming.cpp), [`component_text_cache.cpp`](../engine/src/serving/text/component_text_cache.cpp)):**
   - Marks RAM-eviction persistence jobs (`demoted = true`) as unspaced in `PersistenceQueue::TrySubmit` so RAM pressure demoting a deeper checkpoint never coalesces away or displaces an already-queued spaced prompt checkpoint (`UnspacedJobKeepsQueuedPrompts`).

---

## 2. Bit-Exactness & GPU Parity Verification (`gfx1151`)

All 7 build-time CPU test binaries and all 10 `gfx1151` GPU micro-kernel and 95B full-model bit-exactness oracles passed with **`0` differences** (archived in [`assets/generated/oracle_parity_v071.txt`](assets/generated/oracle_parity_v071.txt)):

| Verification Suite | Scope on `gfx1151` (`Aggressive IQ4_NL` + `__embedded__` MTP) | Result |
|---|---|---|
| Build-time CPU gates (`7` suites) | `strigid_core_tests` (`9/9` + 70k-ctx `FindLongRangeCopy`), `cache_retention_test`, `cache_streaming_test` (`UnspacedJobKeepsQueuedPrompts`), `json_schema_test`, `probe_test`, `text_test` (`122/122`), `coupled_test` (`Copies()` + `400k/400k` `CollectNear`) | **`ALL PASS` (`0` failed)** |
| `strigid-stream-kernels-test` | `MoeUp`/`MoeDown` (`rows=1..16`), `MoeGemm` (`rows=1..2048`), `StreamsConcurrent` under `GPU_MAX_HW_QUEUES=1` (`0/5`) vs `GPU_MAX_HW_QUEUES=2` (`5/5` init & `5/5` after 25-stream churn + idle), plus live 16-WGP CU-mask `side_stream` probe (`0` transitions) | **`0` diffs · `5/5` 2-queue persistent (`PASS`)** |
| `strigid-activations-test`, `recurrence-test`, `indexer-test`, `vision-kernels-test` | `Relu2x8` & `Silu8` (`0 / 2^32` differ); `GdpRecur` (`1..333` rows); `131k`-bitmap `FP8` `TopK` (`40/40` tie/tree cases); WMMA ViT vs `FP64` | **`ALL PASS` (`0` failures)** |
| `strigid-gemv-bench` & `prefill-bench --check-only` | `kPaired` `IQ4_NL` + `Q8_0` `GemvQ8`, `[k/64][n][2]` chunk scales, `SwapHalves` `GemmQ8`, `MoeRegW`, `AttentionPrefill` (`1..4096`) | **`ALL CHECKS PASS` (`0` failures)** |
| `strigid-rollback-check` (**`1..16` copy rows**) | Zero-copy `GdpReplayRows` (`64`-bit `path`) across prompts `32`, `240`, `2030`, `2100` (`48,153`-tok corpus), **`verify 1..16 keep 1..16`** (including `9`, `12`, `16`-row copy widths), `tree 1/2`, `VerifyBatch` vs 1-token AR | **`yes` (`0` differences)** |
| `strigid-spec-check` | `AR (logits 230bdd72384863a9) == 3-Stage Screened (74.0 tok/s, 32.9 cand/row) == MTP2 == Chunk 77 == Tree4 == Planned Tree + Copy (119.3 tok/s, 2.91 tok/step) == CoupledSampling == Guided Grammar (112.4 tok/s)` | **Every check `yes` (`0` diffs)** |
| `strigid-batch-check` (**`8` & `16` sessions**) | **`8` sessions** (**`215.9 tok/s`** `DecodeBatch`, **`202.4 tok/s`** `VerifyBatch` `+4.1%`, `163.1` Coupled) & **`16` sessions** (`9 > 2,048` tok: **`270.6 tok/s`** `DecodeBatch`, **`266.4`** Coupled == serial) | **All `8/8` & `16/16` `identical` (`0` diffs)** |

---

## 3. End-to-End Strix Halo (`gfx1151`) Benchmark Results (`v0.7.1` vs `v0.7.0` vs `v0.6.0` vs `v0.5.0`)

![Strigid v0.7.0 → v0.7.1 3-Stage ScreenHead, 15-Token Context Copies, Interleaved SignRow & 20-WGP Prefill Gains](assets/images/strigid-v071-gains.png)

All HTTP benchmarks were measured on client wall-clock over streaming `/v1/chat/completions` on isolated loopback (`127.0.0.1:18735`) with identical model weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf` + `mmproj-BF16.gguf` + `nemochonk.sngram`), `--context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp`, and `--sessions 8`.

Raw outputs: [`strigid-v071-summary.json`](assets/generated/strigid-v071-summary.json), [`strigid-v071-conc-sweep.json`](assets/generated/strigid-v071-conc-sweep.json), [`strigid-v071-det.json`](assets/generated/strigid-v071-det.json), [`strigid-v071-vit-bench.json`](assets/generated/strigid-v071-vit-bench.json), [`gemv_bench_v071.txt`](assets/generated/gemv_bench_v071.txt), and [`oracle_parity_v071.txt`](assets/generated/oracle_parity_v071.txt).

### 3.1 `llm-ab-bench` Single-Stream Decode (3-Trial Medians, Random UUID Nonce per Trial)

| Workload | `v0.5.0` (`IQ4_NL`) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` Median (`Peak`) | `v0.7.1` Median (`tok/s`) | `v0.7.1` Peak Trial | `v0.7.0 → v0.7.1` | `v0.6.0 → v0.7.1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`edit-greedy`** | `83.32` | `155.41` | `158.48` (`162.98`) | **`174.65`** (`162.33` wall) | **`181.38`** | **`+10.2%`** (`+11.3%` pk) | **`+12.4%` (`2.38×` v0.4)** |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `100.11` | `134.53` | `136.65` (`138.62`) | **`136.66`** (`129.14` wall) | **`137.42`** | **`+0.0%`** (flat) | **`+1.6%`** |
| **`toolcall-greedy`** | `77.56` | `119.50` | `124.76` (`132.35`) | **`132.32`** (`126.05` wall) | **`133.83`** | **`+6.1%`** (`+5.7%` wall) | **`+10.7%`** |
| **`code-greedy`** | `71.09` | `107.87` | `119.36` (`119.82`) | **`121.28`** (`118.45` wall) | **`124.07`** | **`+1.6%`** (`+3.5%` pk) | **`+12.4%` (`2.02×` v0.4)** |
| **`think-greedy`** | `74.50` | `91.78` | `101.75` (`103.99`) | **`102.60`** (`100.41` wall) | **`105.32`** | **`+0.8%`** (`+1.3%` pk) | **`+11.8%`** |
| **`code-sampled`** (`T=1, p=0.95, k=20`) | `69.49` | `98.40` | `98.43` (`105.48`) | **`101.42`** (`99.51` wall) | **`102.24`** | **`+3.0%`** | **`+3.1%`** |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `75.73` | `93.97` | `98.93` (`100.39`) | **`98.86`** (`95.76` wall) | **`99.60`** | **`-0.1%`** (flat) | **`+5.2%`** |
| **`prose-greedy`** | `64.24` | `84.11` | `94.35` (`96.37`) | **`94.87`** (`93.37` wall) | **`97.22`** | **`+0.6%`** | **`+12.8%`** |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `71.66` | `80.49` | `80.49` (`81.61`) | **`84.05`** (`82.60` wall) | **`87.42`** | **`+4.4%`** (`+7.1%` pk) | **`+4.4%`** |
| **`prose-sampled`** (`T=1, p=0.95, k=20`) | `62.66` | `74.96` | `76.83` (`77.89`) | **`77.92`** (`76.90` wall) | **`79.38`** | **`+1.4%`** (`+1.9%` pk) | **`+3.9%`** |

### 3.2 Deterministic 6-Prompt Reasoning & Coding Probes (`temperature = 0`)

All 6 deterministic reasoning and coding probes improved in `v0.7.1`, with the two longest reasoning/JSON-synthesis probes (`hard_dag_json` and `hard_mod_math`) gaining **`+8.9%` and `+8.8%`**:

| Task (`Verification Criterion`) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` (`IQ4_NL`) | `v0.7.1` (`IQ4_NL`) | `v0.7.0 → v0.7.1` | Verification |
|---|---:|---:|---:|---:|---|
| **`math`** (`47 * 70 + 15 = 3305`) | `152.81` | `151.00` | **`155.96 tok/s`** (`137.17` wall) | **`+3.3%`** | Exact `3305` |
| **`code`** (`C++20 binary search`) | `138.17` | `136.87` | **`141.90 tok/s`** (`133.62` wall) | **`+3.7%`** | Complete C++20 + 3 `assert`s |
| **`hard_dag_json`** (`shortest path 0..4`) | `124.83` | `120.28` | **`130.97 tok/s`** (`117.38` wall) | **`+8.9%`** | Exact `{"dist":[0,3,2,8,10],"path_to_4":[0,2,1,3,4]}` |
| **`json`** (`primes < 15, count: 6, sum: 41`) | `127.94` | `128.37` | **`130.39 tok/s`** (`109.64` wall) | **`+1.6%`** | Exact `{"primes":[2,3,5,7,11,13],"count":6,"sum":41}` |
| **`logic`** (`bat & ball = 5 cents`) | `125.62` | `125.04` | **`128.99 tok/s`** (`121.44` wall) | **`+3.2%`** | Exact `5 cents` + algebraic proof |
| **`hard_mod_math`** (`7^2026 + 13^2026 mod 100`) | `118.18` | `117.18` | **`127.49 tok/s`** (`125.61` wall) | **`+8.8%`** | Exact `ANSWER: 58` (`874` tok) |

### 3.3 Like-for-Like Multi-User Concurrency (`1..8` HTTP Streams & `8` / `16`-Session GPU Batch), Cold Prefill (`8k..100k`) & Quality Gates

Every comparison below is strictly like-for-like — comparing **full-budget (`400 / 800 / 1,600 / 3,200`-token, 100% completion) `conc_sweep` directly to `conc_sweep`** ([`strigid-v071-conc-sweep.json`](assets/generated/strigid-v071-conc-sweep.json)), **`llm-ab-bench` directly to `llm-ab-bench`**, and **8-/16-session `strigid-batch-check` directly to 8-/16-session `strigid-batch-check`**:

| Metric (Strictly Matched Benchmark Harness) | `v0.6.0` (`IQ4_NL`) | `v0.7.0` (`IQ4_NL`) | `v0.7.1` (`IQ4_NL`, `--sessions 8`) | Like-for-Like `v0.7.0 → v0.7.1` Delta & Notes |
|---|---:|---:|---:|---|
| **Matched Sweep `n=1` Greedy** (`400/400` tok) | `90.51` (`94.4` dec) | `108.17` (`113.6` dec) | **`117.49 tok/s` (`123.9` dec)** | **`+8.6%` wall (`+9.1%` decode)**; `123.67`/stream (`67.8%` MTP acc) |
| **Matched Sweep `n=2` Greedy** (`800/800` tok) | `135.81` (`144.5` dec) | `145.19` (`154.4` dec) | **`152.90 tok/s` (`163.7` dec)** | **`+5.3%` wall (`+6.0%` decode)**; `81.91`/stream (`71.1%` MTP acc) |
| **Matched Sweep `n=4` Greedy** (`1,600/1,600` tok) | `172.87` (`187.6` dec) | `178.80` (`194.1` dec) | **`184.46 tok/s` (`201.6` dec)** | **`+3.2%` wall (`+3.9%` decode)**; `50.27`/stream (`73.0%` MTP acc) |
| **Matched Sweep `n=8` Greedy** (`3,200/3,200` tok) | `195.00` (`215.4` dec) | `214.42` (`238.4` dec) | **`220.82 tok/s` (`246.4` dec)** | **`+3.0%` wall (`+3.4%` decode)**; `30.02`/stream (`+13.2%` vs `v0.6.0`) |
| **Matched Sweep `n=1` Sampled (`T=1`)** (`400/400`) | `91.63` (`95.7` dec) | `86.25` (`89.7` dec) | **`98.49 tok/s` (`103.1` dec)** | **`+14.2%` wall (`+14.9%` decode)**; `+7.5%` vs `v0.6.0` |
| **Matched Sweep `n=2` Sampled (`T=1`)** (`800/800`) | `116.88` (`123.3` dec) | `122.50` (`129.0` dec) | **`137.81 tok/s` (`146.1` dec)** | **`+12.5%` wall (`+13.3%` decode)**; `73.11`/stream (`73.7%` acc) |
| **Matched Sweep `n=4` Sampled (`T=1`)** (`1,600/1,600`) | `143.61` (`153.8` dec) | `157.99` (`170.0` dec) | **`171.88 tok/s` (`185.6` dec)** | **`+8.8%` wall (`+9.2%` decode)**; `46.59`/stream (`79.1%` acc) |
| **Matched Sweep `n=8` Sampled (`T=1`)** (`3,200/3,200`) | `165.58` (`180.9` dec) | `181.36` (`198.7` dec) | **`207.18 tok/s` (`230.3` dec)** | **`+14.2%` wall (`+15.9%` decode)** (`85.7%` acc; `191.3` / `214.6` on `2,895`-tok partial seed) |
| **`llm-ab-bench` `conc=2`** (variable short prompts) | `156.56 tok/s` | `153.27 tok/s` | **`156.64 tok/s`** | **`+2.2%` wall** (`+6.8%` per-stream gen: `88.22 → 94.19 tok/s`) |
| **`llm-ab-bench` `conc=4`** (variable short prompts) | `180.49 tok/s` | `198.56 tok/s` | **`198.79 tok/s`** | **`+0.1%` wall** (`55.39 → 56.03` per-stream; `+10.1%` vs `v0.6.0`) |
| **8-Session GPU Batch (`strigid-batch-check --batch 8`)** | `200.6 tok/s` | `212.5` AR · `194.4` Ver | **`215.9 tok/s` AR · `202.4` Verify** | **`+1.6%` AR · `+4.1%` `VerifyBatch`** (`8/8` identical, `0` diffs) |
| **16-Session GPU Batch (`strigid-batch-check --batch 16`)** | *(8-lane cap)* | `270.3` AR · `263.6` Cpl | **`270.6 tok/s` AR · `266.4` Coupled** | **`+0.1%` AR · `+1.1%` Coupled** (`16/16` identical, `0` diffs) |
| **Cold Prefill `8k` (`6,959` tok)** | `2,723.4 tok/s` | `2,707.9` (`2,722.4` pk) | **`2,838.6 tok/s` (`2,840.8` pk, `2.45 s`)** | **`+4.8%`** (`idx_side_` 20-WGP prefill overlap) |
| **Cold Prefill `32k` (`27,826` tok)** | `2,668.8 tok/s` | `2,726.0` (`2,743.2` pk) | **`2,759.5 tok/s` (`2,790.4` pk, `10.08 s`)** | **`+1.2%` median / `+1.7%` peak** (`+18.5%` vs `Q8_0`) |
| **Cold Prefill `100k` (`99,837` tok)** | `2,570.1 tok/s` | `2,644.5` (`2,647.8` pk) | **`2,654.3 tok/s` (`2,655.5` pk, `37.61 s`)** | **`+0.4%`** (`+3.3%` vs `v0.6.0`) |
| **Coding-Agent `38k` Warm Turn (`16` turns)** | `0.68 s` TTFT | `0.67 s` (`1.77 s` wall) | **`0.66 s` TTFT (`1.44 s` wall)** | **`-18.6%` per-turn wall time** (`0.58 s` min TTFT, `16/16` tool calls) |
| **MTP Draft Acceptance Rate (`34,278` gen tok)** | `74.29%` | `74.46%` | **`75.51%` (`19,288 / 25,544`)** | **`+1.05 pp`** (`86.16%` across 8-stream batched slots `4..7`) |
| **Uncached ViT Vision TTFT (`224² / 1024² / 1540²`)** | `0.185 / 1.521 / 3.758 s` | `0.158 / 1.155 / 2.857 s` | **`0.157 / 1.159 / 2.864 s`** | Unchanged (`<= 0.4%` variance; ViT kernels unchanged in `v0.7.1`) |
| **Structured JSON & Multi-Turn Tool Calls** | `30/30` · `80/80` (`0.52 s`) | `30/30` · `80/80` (`0.51 s`) | **`30/30` JSON · `80/80` Tools (`0.52 s`)** | `100%` accuracy |

### 3.4 Clean-Boot Memory & 16-of-20 WGP `side_` Stream Audit

- **Memory footprint (`--sessions 8`, `262,144` context, `--cache-ram-bytes 17179869184`):**
  - The 3-stage `ScreenHead` adds `+1.0 MiB` (`prefix_scales`) to `ScreenBytes` and `+16.0 MiB` (`left` Stage-1 survivor list) to `ScreenScratchBytes` (`+17.0 MiB` total).
  - At `event=load_completed` (`22.69 s`), `MemAvailable` is `55,847 MiB` (`54.54 GiB`) with `gpu_device_used_mib = 66,614 MiB` and `rss_mib = 394 MiB`.
  - Settled `+4 s` after `PagePool::Warm(8 GiB)` completes pre-allocating all `4,096 × 2 MiB` physical state pages, **`MemAvailable` is `51,583 MiB` (`50.37 GiB`) and `GTT_used` is `70,874 MiB`** (identical within OS page-cache noise to `v0.7.0`'s `51,399 MiB` / `50.19 GiB` and `70,915 MiB` `GTT_used`).
- **16-WGP CU-masked `side_` stream concurrency (`GPU_MAX_HW_QUEUES=2`):**
  - `hipExtStreamCreateWithCUMask(&stream, 1, &kMask)` (`kMask = 0xFFFFU`, 16 of 20 WGPs) binds `side_` to hardware queue 1 (`event=side_stream concurrent=true at_init=true after_load=true`) and records **`0` transitions** across `>= 10 s` idle sleeps followed by `18k` prefill+decode and the full 5-suite `llm-ab-bench` workload.
