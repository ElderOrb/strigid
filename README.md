# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.7.0](https://img.shields.io/badge/Release-v0.7.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

Run **Mistral 5 Nano 95B** at **119+ tok/s** on a 128 GB AMD Strix Halo system with an OpenAI-compatible API, native vision, and optional co-resident image generation.

**119.4–158.5 tok/s** single-stream greedy · **214.4 tok/s** across 8 concurrent users (**238.4 tok/s** sustained decode) · **262k context** at **2,726 tok/s** prefill · **0.16 s** (224×224) to **1.15 s** (1024×1024) vision TTFT

[**Quick Start →**](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](docs/architecture-and-roadmap.md) · [Changelog](CHANGELOG.md)

---

## Why Strigid

- **Fast single-user responses:** Streams code, tool calls, and localized code edits at **119.4–158.5 tok/s** (**101.8 tok/s** on sustained reasoning; **73.1 tok/s** pure autoregressive with speculation off).
- **8 concurrent users out of the box:** Serves **8 simultaneous 262k-context sessions** at **214.4 tok/s** aggregate HTTP throughput (**238.4 tok/s** sustained decode) with **50.2 GiB** of unified RAM still free after page-pool warmup.
- **262k context and sub-second agent loops:** Cold prompts prefill at **2,645–2,726 tok/s** out to 100k+ tokens, while a 16 GiB RAM prompt cache keeps 38k-token coding-agent turn TTFT at **0.67 s** (**30/30** schema-valid JSON, **80/80** multi-turn tool calls).
- **Native vision and co-resident image generation on one port:** RDNA 3.5 WMMA ViT vision handles images in **0.16–1.15 s**, and an optional memory-arbitrated MiniMax-H3-Image sidecar serves `/v1/images/{generations,edits}` without unloading the 95B LLM (**0.30 s** chat resume).
- **MIT open source:** Clean-room C++20/HIP and Rust engine built on [Gufo](https://github.com/gufo-org/gufo), bundled with streaming GGUF quantization, 10 GPU parity oracles, and reproducible Podman builds.

---

## Quick Start

**Prerequisites:** 128 GB AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S with 120 GiB Linux GTT enabled), Linux, and Podman (ROCm 10.1 is fetched automatically during the container build).

1. **Stage weights:** Download Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`), convert to the mixed-dense Aggressive IQ4_NL checkpoint (or full Q8_0), and place the `mmproj` vision file under `/models/nemochonk-nano-95b-a7b` using the [Strix Halo Build & Weight Staging Guide](docs/strix-halo-build-and-benchmark-guide.md).

2. **Build and run the server:**

```bash
git clone https://github.com/strigid-ai/strigid.git
cd strigid

sudo podman build --network=host --memory=32g \
  -t localhost/strigid:active \
  -f deploy/strix-halo/Containerfile .

sudo podman run -d --name strigid \
  --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=-1:-1 \
  -p 8080:8080 \
  -v /models/nemochonk-nano-95b-a7b:/models:ro \
  -e STRIGID_ACCEPT_ANY_MODEL=1 \
  -e STRIGID_THINKING_ANSWER_ROOM=1024 \
  -e STRIGID_NEMOCHONK_MEDIUM_EFFORT=low \
  -e STRIGID_NEMOCHONK_DEFAULT_EFFORT=low \
  -e STRIGID_NGRAM_PATH=/models/nemochonk.sngram \
  localhost/strigid:active \
  serve --host 0.0.0.0 --port 8080 --sessions 8 --max-request-bytes 33554432 \
  llm --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf \
      --mmproj /models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
      --served-model-name nemochonk-nano-95b-a7b \
      --accept-any-model --context 262144 --max-tokens 32768 \
      --reasoning-budget 2048 --thinking-answer-room 1024 \
      --cache-ram-bytes 17179869184 --speculative mtp
```

3. **Send a test chat completion:**

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano-95b-a7b",
    "temperature": 0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Explain why Strix Halo suits 95B sparse MoE inference in two sentences."}]
  }'
```

**Production deployment:** Use the hardened systemd Podman Quadlet in [`deploy/strix-halo/strigid.container`](deploy/strix-halo/strigid.container) for Bearer token auth, isolated networking, and optional co-resident MiniMax-H3-Image serving.

![Strigid v0.7.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## Benchmarks

End-to-end streaming HTTP throughput measured on an AMD Ryzen AI Max+ 395 / Radeon 8060S (40 CUs, 128 GB unified LPDDR5X, 8 × 262k session slots) comparing **v0.6.0** and **v0.7.0** on identical Aggressive IQ4_NL mixed-dense weights (50.2 GiB GGUF + 3.1 GiB BF16 ViT + 128 MiB `.sngram`):

| Workload (Strictly Matched Harness) | v0.6.0 | v0.7.0 | Delta & Notes |
|---|---:|---:|---|
| **Single-stream greedy** (code / reasoning / prose) | 107.9 / 91.8 / 84.1 tok/s | **119.4 / 101.8 / 94.4 tok/s** | **+10.7% to +12.2%** (2-queue overlap; 73.1 tok/s pure AR) |
| **Code edits & tool calls** (greedy median) | 155.4 / 119.5 tok/s | **158.5 / 124.8 tok/s** | **+2.0% / +4.4%** (163.0 pk edit; 80/80 tools in 0.51 s, 30/30 JSON) |
| **Concurrent sweep** (2 / 4 / 8 streams, full budget, greedy) | 135.8 / 172.9 / 195.0 tok/s | **145.2 / 178.8 / 214.4 tok/s** | **+6.9% / +3.4% / +10.0%** (**238.4 tok/s** 8-stream decode; +9.5% sampled @ 8) |
| **Main-suite concurrency** (2 / 4 HTTP · 8-session GPU batch) | 156.6 / 180.5 · 200.6 tok/s | **153.3 / 198.6 · 212.5 tok/s** | **-2.1% / +10.0%** HTTP · **+5.9%** 8-sess batch (new **270.3 tok/s** 16-sess mode) |
| **Cold prefill** (8k / 32k / 100k tokens) | 2,723 / 2,669 / 2,570 tok/s | **2,708 / 2,726 / 2,645 tok/s** | **-0.6% / +2.1% / +2.9%** (2,743 pk @ 32k; **0.67 s** warm 38k agent TTFT) |
| **Uncached ViT vision TTFT** (224² / 1024² / 1540²) | 0.185 / 1.521 / 3.758 s | **0.158 / 1.155 / 2.857 s** | **-14.9% to -24.1%** (1.18×–1.32× faster WMMA ViT; **0.30 s** image-gen resume) |

*Notes on flat workloads and memory:* 3-trial sampled code and reasoning medians are unchanged (`98.4` and `80.5 tok/s`; sampled code peak `105.5 tok/s`), 8k cold prefill (`-0.6%`) and short 1-trial deterministic probes (`117.2–151.0 tok/s`, `~-1%`) are within run-to-run noise, and short-prompt `llm-ab-bench` 2-stream wall throughput is `-2.1%` (`+2.5%` per-stream decode). Once the asynchronous 8 GiB `PagePool::Warm` state-page pool finishes settling (~3 s after load), clean-boot free RAM with 8 × 262k slots is **50.54 GiB** on v0.6.0 vs **50.19 GiB** on v0.7.0 (`+161 MiB` net GPU GTT for the 339 MiB chunk-scale arena). Full trial data, kernel-bandwidth tables, and release history live in the [v0.7.0 Benchmark Report](docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md), [docs/assets/generated/](docs/assets/generated/), and [CHANGELOG.md](CHANGELOG.md).

### Quantization Accuracy — Q8_0 vs Aggressive IQ4_NL (Measured on v0.5.0)

Evaluated on v0.5.0 in pure trunk-only autoregressive mode (speculation off, full unscreened 262,144-vocab logits reduced in FP64 on GPU). Model weights are unchanged in v0.7.0, and all 10 v0.7.0 GPU parity oracles verify **0 differences** ([full PPL/KL report](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md)):

| Corpus (Chunks × Context, Scored Window) | Q8_0 PPL | Aggressive IQ4_NL PPL | ΔPPL | Mean KL (nats) | p99 KL (nats) | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2 Test** (572 × 512 = 292,864 tok, ctx-warmed) | 6.6818 | **6.7271** | **+0.0453 (+0.68%)** | **0.0137** | **0.1105** | **94.67%** |
| **WikiText-2 Test** (572 × 512 = 292,864 tok, full-chunk) | 8.5572 | **8.6216** | **+0.0644 (+0.75%)** | **0.0154** | **0.1225** | **94.19%** |
| **Systems Code 32k** (64 × 512 = 32,768 tok, ctx-warmed) | 2.4534 | **2.4582** | **+0.0048 (+0.20%)** | **0.0134** | **0.1303** | **96.37%** |
| **Systems Code 32k** (64 × 512 = 32,768 tok, full-chunk) | 3.7594 | **3.7667** | **+0.0073 (+0.20%)** | **0.0165** | **0.1446** | **95.57%** |

---

## Repository Map

| Path | Description |
|---|---|
| [`CHANGELOG.md`](CHANGELOG.md) | Per-version summary of releases and benchmark milestones (`v0.1.0` through `v0.7.0`) |
| [`docs/strix-halo-build-and-benchmark-guide.md`](docs/strix-halo-build-and-benchmark-guide.md) | BIOS/kernel 120 GiB GTT setup, weight download and quantization, `.sngram` builder, and Quadlet setup |
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room provenance, HIP megakernel design, wave32 bandwidth tables, memory budget, and roadmap |
| [`docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md`](docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md) | Full v0.7.0 benchmark report, clean-boot memory audit, matched concurrency sweeps, and ViT timings |
| [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) | Paired pure-AR perplexity and full-vocabulary KL-divergence evaluation (Q8_0 vs Aggressive IQ4_NL) |
| [`docs/index.md`](docs/index.md) | Index of all architecture notes, historical benchmark reports (`v0.2`–`v0.7`), and generated JSON artifacts |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage Strix Halo `Containerfile`, systemd Podman Quadlet, and MiniMax-H3-Image sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Streaming `BF16 → IQ4_NL` quantizer, `.sngram` builder, tokenizer CLI, HTTP verifier, and unit/oracle suites |
| [`engine/`](engine/) | MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors and `Strigid` contributors) |

---

## Provenance & Attribution

Strigid was developed from scratch in a strict clean room (no proprietary binaries, containers, or closed archives were ever inspected) — led by **Google Gemini** (via Antigravity, including an independent Gemini Neon Extra-High kernel and roofline audit) and assisted by **xAI Grok** (safety and register-pressure review) on top of MIT-licensed [`gufo-org/gufo`](https://github.com/gufo-org/gufo). Etymology, clean-room rules, and full attribution live in [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md#1-goal-clean-room-provenance--ai-led-attribution).
