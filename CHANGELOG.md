# Changelog

All notable changes and Strix Halo (`gfx1151`, 128 GB unified LPDDR5X) benchmark milestones for **Strigid** (`Mistral 5 Nano` / `NemoChonk-Nano-95B-A7B`).

## [v0.7.1] — 2026-12-28

- **3-stage column- & mean-scaled `ScreenHead` & interleaved `SignRow` MTP shortlist (`#2652`):** Scales output-head columns by an analytical `output_norm_` / column-RMS fit + 8 massive-activation outlier ratios (`dim 2953`), splits RaBitQ head screening into a 2,048-col 1-bit prefix → 1,024-col 1-bit rest → 2nd-bit pipeline (`130.2 → 32.9` exact candidates/row, `4.0×` tighter vs `v0.7.0` / `16.3×` vs `v0.6.0`; `74.0 tok/s` pure-AR decode, `18.74 ms` 3-row verify), and interleaves vocabulary rows across the 128 `2,048`-row sign-head chunks (`74.46% → 75.51%` MTP acceptance across `34,278` tokens; `+8.8%` to `+14.2%` matched full-budget sampled `1..8`-stream throughput, reaching `207.2 tok/s` wall / `230.3 tok/s` sustained decode at `conc=8` sampled and `220.8 tok/s` wall / `246.4 tok/s` sustained decode at `conc=8` greedy).
- **15-token (`16`-row) zero-MTP context copies + `O(1)` `262k` `FindLongRangeCopy` (`#2652` + Strigid extension):** Widens single-session `Engine::Verify` to `16` rows (`64`-bit `GdpReplay::path`, chunked 8-row `IndexerTopKDecodeFiltered`), verifies `>= 16`-token matches at `15` copied tokens/pass without MTP drafting (and `4..15`-token matches at `7` tokens after 1 MTP confirmation step), and extends copy lookup past `16k` across the full `262k` context via `StrigidSessionLookup::FindLongRangeCopy` — lifting `edit-greedy` `+10.2%` (`158.5 → 174.7 tok/s` median, `181.4 tok/s` peak), `toolcall-greedy` `+6.1%` (`124.8 → 132.3 tok/s`), and `code-greedy` to `121.3 tok/s` (`124.1` peak).
- **16-WGP decode `side_` CU mask, 20-WGP `idx_side_` prefill overlap & demotion-safe prompt cache (`#2652`, `#2649`):** Masks decode's `side_` stream to 16 of 20 WGPs (`0xFFFF`) so short `stream_` launches never stall (`concurrent=true`, `50.37 GiB` settled `MemAvailable`), moves prefill's shared-expert/latent overlap onto all 20 WGPs via `idx_side_` (`2,838.6 tok/s` `8k` prefill `+4.8%`, `2,759.5 tok/s` `32k` prefill / `2,790.4` peak, `-18.6%` 38k agent turn wall time `1.77 → 1.44 s`), and preserves queued spaced prompt checkpoints across RAM-eviction demotions (`#2649`).
- Full report: [docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md](docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md).

## [v0.7.0] — 2026-12-27

- **True 2-queue `stream_`/`side_` overlap (`#2512`, `#2537` + idle-only double-checked re-probe):** Creates `stream_` and `side_` before any synchronous default-stream transfer so `side_` stays permanently on a distinct hardware queue under `GPU_MAX_HW_QUEUES=2` (verified across 25-stream async churn & idle, plus zero-allocation post-load and `>= 10 s` post-idle `StreamsConcurrent` re-probing; `+10.7%` to `+12.2%` single-stream `code`, `think`, and `prose` greedy decode).
- **16-row 4-bit RaBitQ `ScreenHead`, dual-issue `kPaired` `IQ4_NL`/`Q8_0` GEMV & single-launch batched MTP (`#2579`, `#2580`):** Shrinks exact LM-head candidates `4.1×` (`537.2 → 130.2` rows/row; `73.1 tok/s` pure-AR decode), pairs `v_dot4_i32_iu8` row accumulators, batches `AcceptBatch` / `LanesFollow` / `MtpEmbedNormBatch` (`+10.0%` on matched full-budget 8-stream sweep to `214.4 tok/s` wall / `238.4 tok/s` sustained decode; `+10.0%` on `llm-ab-bench` `conc=4` from `180.5 → 198.6 tok/s`; `+5.9%` on 8-session `DecodeBatch` from `200.6 → 212.5 tok/s`), and widens `IdxScoreLanes` to 16 lanes (`270.3 tok/s` 16-session GPU `DecodeBatch` across 9 sessions `> 2,048` tokens).
- **Single-arena chunk-ordered `[k/64][n][2]` `IQ4_NL`/`Q8_0` WMMA scales & `131k`-bitmap `FP8` DSA Top-K (`#2583`):** Packs 321 chunk-ordered `half2` scale tables (`339 MiB`; `+161 MiB` net GTT / `50.19 GiB` vs `50.54 GiB` settled post-`PagePool::Warm(8 GiB)` `MemAvailable`) into one 256-byte-aligned device arena with 2-chunk `SwapHalves` WMMA loads (`2,726 tok/s` at `32k`, `2,645 tok/s` at `100k`).
- **WMMA 30-layer ViT vision encoder (`#2598`) & cache/schema hardening (`#2541`, `#2542`, `#2522`, `#2523`):** RDNA 3.5 WMMA ViT tiles + `Staging::kSmall` upload + between-layer `YieldFn` hooks cut uncached HTTP ViT TTFT by `14.9%–24.1%` (`1.18×–1.32×` faster across `224×224..1540×1540`), alongside crash-proof `ReclaimState` (`0.30 s` post-`MiniMax-H3-Image` chat resume), streaming checkpoint checksum verification, and bounded JSON-schema compilation.
- Full report: [docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md](docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md).

## [v0.6.0] — 2026-12-25

- **Gufo `v0.45.0` synchronization + `IQ4_NL` megakernel fusion:** Single-launch `IQ4_NL`-fused `GdpMegaKernel` & 16-row `GdpBatchMega`, RaBitQ 1+2-bit Walsh-Hadamard `ScreenHead` (`72.6 tok/s` pure-AR), `1,536`-dim MTP sign shortlist, zero-copy `GdpReplayRows` (`-1.5 GB` VRAM), calibrated `VerifyPlanner` / `BatchVerifyPlanner` (`74.29%` MTP acceptance, `155.4 tok/s` `edit-greedy`), `CoupledSampling`, sampled `GuidedForced` grammar, and half-wave `SwapHalves` `v_permlanex16` `IQ4_NL` WMMA + 112-row `MoeRegW` prefill (`2,570–2,723 tok/s`, `--sessions 8`).
- Full report: [docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md](docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md).

## [v0.5.0] — 2026-12-23 / 2026-12-24

- **Surgical `IQ4_NL` mixed-dense RDNA 3.5 kernels & `strigid-quantize-dense`:** Direct-from-`BF16` 4.5-bit `IQ4_NL` conversion of 200 GDP/dense/shared/output tensors (`86.4%` of non-head trunk dense traffic), Wave32 `UnpackIq4Nl16` GEMV + WMMA `GemmQ8`, short-`K` L0-resident `GemvQ8` fast path (`+16.3%–21.1%` single-stream decode), and paired pure-AR perplexity / full-262k-vocab `FP64` KL-divergence evaluation (`+0.68%` WikiText-2 ΔPPL, `+0.20%` Code ΔPPL, `0.0134–0.0137` nats mean KL).
- Full reports: [docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md) and [docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md).

## [v0.4.0] — 2026-12-22

- **Lossless prefill, sampled compaction & tree MTP upgrades (`Q8_0` dense):** `4,096`-token `MoeRegW` 96-row tile saturation (`2,166–2,379 tok/s` prefill), GPU `TopRows` sampled compaction, 8-seat `StrigidTreeTopo` hybrid tree, and fused `StoreMqaKvIdx` + MTP norm kernels (`-66` launches/step).
- Full report: [docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md).

## [v0.3.0 / v0.3.1] — 2026-12-21

- **Roofline audit & safety hardening:** Per-length Misra-Gries `.sngram` table, deterministic JSON/tool grammar drafting, `v_perm_b32` `MXFP4` unpack + zero-array ReLU² ballot `MoeDownPairsDot`, zero-LDS `__shfl_xor` `GdpRecurFused`, OCP `FP8 E4M3FN` DSA indexer, and Grok 13-item safety/register-pressure review.
- Full report: [docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md).

## [v0.1.0 / v0.2.0] — 2026-12-20

- **Initial clean-room Strix Halo bring-up:** Single-file Trunk+MTP GGUF loader, constant-time Bearer auth, `--accept-any-model`, answer-room thinking cap, 40-CU narrow-row Wave32 `GemvQ8`, `131k+` zero-copy `StrigidSessionLookup`, native 30-layer ViT (`--mmproj`), and memory-arbitrated `MiniMax-H3-Image` co-residency.
- Full report: [docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md](docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md).
