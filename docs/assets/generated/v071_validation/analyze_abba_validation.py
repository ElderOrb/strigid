#!/usr/bin/env python3
"""Aggregate and cross-check all 4 paired A/B/B/A validation phases (A1, B1, B2, A2)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def stats_summary(vals: list[float], ndigits: int = 2) -> dict:
    if not vals:
        return {}
    lo = min(vals)
    hi = max(vals)
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    spread = hi - lo
    spread_pct = (100.0 * spread / med) if med else 0.0
    return {
        "n": len(vals),
        "median": round(med, ndigits),
        "mean": round(mean, ndigits),
        "min": round(lo, ndigits),
        "max": round(hi, ndigits),
        "spread": round(spread, ndigits),
        "spread_pct": round(spread_pct, 2),
        "trials": [round(v, ndigits) for v in vals],
    }


def main() -> int:
    raw_dir = Path(sys.argv[1])
    a1 = json.loads((raw_dir / "A1_v0.7.0_r1_summary.json").read_text())
    b1 = json.loads((raw_dir / "B1_v0.7.1_r1_summary.json").read_text())
    b2 = json.loads((raw_dir / "B2_v0.7.1_r2_summary.json").read_text())
    a2 = json.loads((raw_dir / "A2_v0.7.0_r2_summary.json").read_text())

    report: dict = {
        "protocol": "Strict counterbalanced A1 (v0.7.0 r1) -> B1 (v0.7.1 r1) -> B2 (v0.7.1 r2) -> A2 (v0.7.0 r2) on identical weights, flags, prompts, seeds, and clean-boot settled thermals",
        "prefill": {},
        "decode": {},
        "det_probes": {},
        "agent": {},
        "sweeps": {"greedy": {}, "sampled": {}, "ab_short_conc": {}},
        "mtp_acceptance": {},
    }

    print("=== 1. COLD PREFILL (A1+A2 vs B1+B2) ===")
    for bucket in ("8k", "32k", "100k"):
        rows70 = a1["prefill"][bucket] + a2["prefill"][bucket]
        rows71 = b1["prefill"][bucket] + b2["prefill"][bucket]
        s70 = stats_summary([r["prefill_tps"] for r in rows70], 1)
        s71 = stats_summary([r["prefill_tps"] for r in rows71], 1)
        pt70 = [r["prompt_tokens"] for r in rows70]
        pt71 = [r["prompt_tokens"] for r in rows71]
        delta = round(100.0 * (s71["median"] - s70["median"]) / s70["median"], 2)
        report["prefill"][bucket] = {
            "prompt_tokens_v070": pt70,
            "prompt_tokens_v071": pt71,
            "prompt_tokens_identical": pt70 == pt71,
            "v070": s70,
            "v071": s71,
            "ttft_v070_s": [r["ttft_s"] for r in rows70],
            "ttft_v071_s": [r["ttft_s"] for r in rows71],
            "median_delta_pct": delta,
        }
        print(
            f"  {bucket:4s}: v0.7.0 med={s70['median']:6.1f} [{s70['min']:.1f}..{s70['max']:.1f}] (pt={pt70}) -> "
            f"v0.7.1 med={s71['median']:6.1f} [{s71['min']:.1f}..{s71['max']:.1f}] (pt={pt71}) | delta={delta:+.2f}%"
        )

    print("\n=== 2. SINGLE-STREAM DECODE (4 PAIRED A/B/B/A TRIALS PER WORKLOAD) ===")
    for key in a1["decode"]:
        rows70 = a1["decode"][key] + a2["decode"][key]
        rows71 = b1["decode"][key] + b2["decode"][key]
        s70 = stats_summary([r["gen_tps"] for r in rows70], 2)
        s71 = stats_summary([r["gen_tps"] for r in rows71], 2)
        w70 = stats_summary([r["wall_tps"] for r in rows70], 2)
        w71 = stats_summary([r["wall_tps"] for r in rows71], 2)
        ct70 = [r["completion_tokens"] for r in rows70]
        ct71 = [r["completion_tokens"] for r in rows71]
        sig70 = [r["output_sha256_16"] for r in rows70]
        sig71 = [r["output_sha256_16"] for r in rows71]
        fin70 = [r["finish"] for r in rows70]
        fin71 = [r["finish"] for r in rows71]
        delta = round(100.0 * (s71["median"] - s70["median"]) / s70["median"], 2)
        wdelta = round(100.0 * (w71["median"] - w70["median"]) / w70["median"], 2)
        report["decode"][key] = {
            "v070_gen_tps": s70,
            "v071_gen_tps": s71,
            "v070_wall_tps": w70,
            "v071_wall_tps": w71,
            "v070_completion_tokens": ct70,
            "v071_completion_tokens": ct71,
            "v070_finish_reasons": fin70,
            "v071_finish_reasons": fin71,
            "token_counts_identical": ct70 == ct71,
            "outputs_byte_identical": sig70 == sig71,
            "median_gen_delta_pct": delta,
            "median_wall_delta_pct": wdelta,
        }
        print(
            f"  {key:26s}: v0.7.0={s70['median']:6.2f} [{s70['min']:6.2f}..{s70['max']:6.2f}] ct={ct70} -> "
            f"v0.7.1={s71['median']:6.2f} [{s71['min']:6.2f}..{s71['max']:6.2f}] ct={ct71} | "
            f"delta={delta:+6.2f}% | byte_eq={sig70 == sig71}"
        )

    print("\n=== 3. DETERMINISTIC 6-PROMPT PROBES (3 PAIRED A/B/B/A TRIALS) ===")
    for key in a1["det_probes"]:
        rows70 = a1["det_probes"][key] + a2["det_probes"][key]
        rows71 = b1["det_probes"][key] + b2["det_probes"][key]
        s70 = stats_summary([r["gen_tps"] for r in rows70], 2)
        s71 = stats_summary([r["gen_tps"] for r in rows71], 2)
        ct70 = [r["completion_tokens"] for r in rows70]
        ct71 = [r["completion_tokens"] for r in rows71]
        sig70 = [r["output_sha256_16"] for r in rows70]
        sig71 = [r["output_sha256_16"] for r in rows71]
        delta = round(100.0 * (s71["median"] - s70["median"]) / s70["median"], 2)
        report["det_probes"][key] = {
            "v070_gen_tps": s70,
            "v071_gen_tps": s71,
            "v070_completion_tokens": ct70,
            "v071_completion_tokens": ct71,
            "outputs_byte_identical": sig70 == sig71,
            "median_gen_delta_pct": delta,
        }
        print(
            f"  {key:14s}: v0.7.0={s70['median']:6.2f} [{s70['min']:6.2f}..{s70['max']:6.2f}] ct={ct70} -> "
            f"v0.7.1={s71['median']:6.2f} [{s71['min']:6.2f}..{s71['max']:6.2f}] ct={ct71} | "
            f"delta={delta:+6.2f}% | byte_eq={sig70 == sig71}"
        )

    print("\n=== 4. MULTI-TURN CODING AGENT (4 SESSIONS = 32 WARM TURNS + 4 FIXED-64 WARM TURNS) ===")
    sess70 = a1["agent"]["sessions"] + a2["agent"]["sessions"]
    sess71 = b1["agent"]["sessions"] + b2["agent"]["sessions"]
    warm70 = [t for s in sess70 for t in s["turns"][1:]]
    warm71 = [t for s in sess71 for t in s["turns"][1:]]
    matched_pairs = [(x, y) for x, y in zip(warm70, warm71) if x["completion_tokens"] == y["completion_tokens"]]
    fix70 = a1["agent"]["fixed64_warm_turns"] + a2["agent"]["fixed64_warm_turns"]
    fix71 = b1["agent"]["fixed64_warm_turns"] + b2["agent"]["fixed64_warm_turns"]

    all_wall70 = stats_summary([r["wall_s"] for r in warm70], 3)
    all_wall71 = stats_summary([r["wall_s"] for r in warm71], 3)
    all_ttft70 = stats_summary([r["ttft_s"] for r in warm70], 3)
    all_ttft71 = stats_summary([r["ttft_s"] for r in warm71], 3)
    ct_med70 = statistics.median([r["completion_tokens"] for r in warm70])
    ct_med71 = statistics.median([r["completion_tokens"] for r in warm71])

    m_wall70 = stats_summary([x["wall_s"] for x, _ in matched_pairs], 3) if matched_pairs else {}
    m_wall71 = stats_summary([y["wall_s"] for _, y in matched_pairs], 3) if matched_pairs else {}
    f_wall70 = stats_summary([r["wall_s"] for r in fix70], 3)
    f_wall71 = stats_summary([r["wall_s"] for r in fix71], 3)
    f_ttft70 = stats_summary([r["ttft_s"] for r in fix70], 3)
    f_ttft71 = stats_summary([r["ttft_s"] for r in fix71], 3)

    report["agent"] = {
        "warm_turns_total": len(warm70),
        "warm_turns_exact_token_matched": len(matched_pairs),
        "all_warm_v070_ct_median": ct_med70,
        "all_warm_v071_ct_median": ct_med71,
        "all_warm_v070_wall_s": all_wall70,
        "all_warm_v071_wall_s": all_wall71,
        "all_warm_v070_ttft_s": all_ttft70,
        "all_warm_v071_ttft_s": all_ttft71,
        "all_warm_wall_delta_pct": round(100.0 * (all_wall71["median"] - all_wall70["median"]) / all_wall70["median"], 2),
        "token_matched_v070_wall_s": m_wall70,
        "token_matched_v071_wall_s": m_wall71,
        "token_matched_wall_delta_pct": round(100.0 * (m_wall71["median"] - m_wall70["median"]) / m_wall70["median"], 2) if matched_pairs else None,
        "fixed64_v070_ct": [r["completion_tokens"] for r in fix70],
        "fixed64_v071_ct": [r["completion_tokens"] for r in fix71],
        "fixed64_v070_wall_s": f_wall70,
        "fixed64_v071_wall_s": f_wall71,
        "fixed64_v070_ttft_s": f_ttft70,
        "fixed64_v071_ttft_s": f_ttft71,
        "fixed64_wall_delta_pct": round(100.0 * (f_wall71["median"] - f_wall70["median"]) / f_wall70["median"], 2),
    }
    print(f"  All 32 warm turns: v0.7.0 med wall={all_wall70['median']:.3f}s (ttft={all_ttft70['median']:.3f}s, ct_med={ct_med70}) -> "
          f"v0.7.1 med wall={all_wall71['median']:.3f}s (ttft={all_ttft71['median']:.3f}s, ct_med={ct_med71}) | "
          f"delta={report['agent']['all_warm_wall_delta_pct']:+.2f}%")
    print(f"  Exact token-matched turns ({len(matched_pairs)}/{len(warm70)}): "
          f"v0.7.0={m_wall70.get('median')}s -> v0.7.1={m_wall71.get('median')}s | delta={report['agent']['token_matched_wall_delta_pct']}%")
    print(f"  Fixed-64 warm turns (4): v0.7.0={f_wall70['median']:.3f}s ct={[r['completion_tokens'] for r in fix70]} -> "
          f"v0.7.1={f_wall71['median']:.3f}s ct={[r['completion_tokens'] for r in fix71]} | delta={report['agent']['fixed64_wall_delta_pct']:+.2f}%")

    print("\n=== 5. CONCURRENCY SWEEPS (FULL-BUDGET FILTERED & ALL-SEED TRANSPARENT) ===")
    for mode in ("greedy", "sampled"):
        for n in ("1", "2", "4", "8"):
            rows70 = a1["sweeps"][mode][n] + a2["sweeps"][mode][n]
            rows71 = b1["sweeps"][mode][n] + b2["sweeps"][mode][n]
            paired_full = [(x, y) for x, y in zip(rows70, rows71) if x["all_streams_full_budget"] and y["all_streams_full_budget"]]
            early = [
                {
                    "seed_or_trial": x["trial_id"],
                    "v070_tokens": x["total_completion_tokens"],
                    "v070_full": x["all_streams_full_budget"],
                    "v070_wall_tps": x["wall_aggregate_tps"],
                    "v071_tokens": y["total_completion_tokens"],
                    "v071_full": y["all_streams_full_budget"],
                    "v071_wall_tps": y["wall_aggregate_tps"],
                }
                for x, y in zip(rows70, rows71)
                if not (x["all_streams_full_budget"] and y["all_streams_full_budget"])
            ]
            s70_w = stats_summary([x["wall_aggregate_tps"] for x, _ in paired_full], 2)
            s71_w = stats_summary([y["wall_aggregate_tps"] for _, y in paired_full], 2)
            s70_d = stats_summary([x["sustained_decode_aggregate_tps"] for x, _ in paired_full], 1)
            s71_d = stats_summary([y["sustained_decode_aggregate_tps"] for _, y in paired_full], 1)
            per_seed_gains = [
                round(100.0 * (y["wall_aggregate_tps"] - x["wall_aggregate_tps"]) / x["wall_aggregate_tps"], 2)
                for x, y in paired_full
            ]
            med_delta = round(100.0 * (s71_w["median"] - s70_w["median"]) / s70_w["median"], 2) if paired_full else None
            dec_delta = round(100.0 * (s71_d["median"] - s70_d["median"]) / s70_d["median"], 2) if paired_full else None
            paired_gain_stats = stats_summary(per_seed_gains, 2) if per_seed_gains else {}
            report["sweeps"][mode][n] = {
                "total_paired_runs": len(rows70),
                "full_budget_paired_runs": len(paired_full),
                "full_budget_seeds_or_trials": [x["trial_id"] for x, _ in paired_full],
                "early_stop_runs_excluded_from_headline": early,
                "v070_wall_tps": s70_w,
                "v071_wall_tps": s71_w,
                "v070_sustained_decode_tps": s70_d,
                "v071_sustained_decode_tps": s71_d,
                "ratio_of_medians_wall_delta_pct": med_delta,
                "ratio_of_medians_decode_delta_pct": dec_delta,
                "paired_per_seed_wall_gain_pct": paired_gain_stats,
                "raw_v070_runs": rows70,
                "raw_v071_runs": rows71,
            }
            print(
                f"  {mode:7s} n={n} ({len(paired_full)}/{len(rows70)} full {400*int(n)} tok): "
                f"v0.7.0={s70_w.get('median')} [{s70_w.get('min')}..{s70_w.get('max')}] (dec {s70_d.get('median')}) -> "
                f"v0.7.1={s71_w.get('median')} [{s71_w.get('min')}..{s71_w.get('max')}] (dec {s71_d.get('median')}) | "
                f"med_ratio={med_delta}% | paired_seed_gain_med={paired_gain_stats.get('median')}% [{paired_gain_stats.get('min')}..{paired_gain_stats.get('max')}%]"
            )
            if early:
                print(f"    [early-stop excluded]: {early}")

    for n in ("2", "4"):
        r70 = a1["sweeps"]["ab_short_conc"][n] + a2["sweeps"]["ab_short_conc"][n]
        r71 = b1["sweeps"]["ab_short_conc"][n] + b2["sweeps"]["ab_short_conc"][n]
        s70 = stats_summary([x["total_tps"] for x in r70], 2)
        s71 = stats_summary([y["total_tps"] for y in r71], 2)
        d = round(100.0 * (s71["median"] - s70["median"]) / s70["median"], 2)
        report["sweeps"]["ab_short_conc"][n] = {
            "v070_total_tps": s70,
            "v071_total_tps": s71,
            "v070_tokens": [x["total_completion_tokens"] for x in r70],
            "v071_tokens": [y["total_completion_tokens"] for y in r71],
            "median_delta_pct": d,
        }
        print(f"  ab_short_conc n={n}: v0.7.0={s70['median']} {s70['trials']} -> v0.7.1={s71['median']} {s71['trials']} | delta={d:+.2f}%")

    print("\n=== 6. MATCHED PROMETHEUS MTP ACCEPTANCE (EXACT SAME WORKLOAD MIX) ===")
    m70_dt = a1["mtp_metrics_delta"]["draft_tokens_total"] + a2["mtp_metrics_delta"]["draft_tokens_total"]
    m70_da = a1["mtp_metrics_delta"]["accepted_tokens_total"] + a2["mtp_metrics_delta"]["accepted_tokens_total"]
    m70_tp = a1["mtp_metrics_delta"]["tokens_predicted_total"] + a2["mtp_metrics_delta"]["tokens_predicted_total"]
    m70_s47_dt = a1["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"] + a2["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"]
    m70_s47_da = a1["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"] + a2["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"]

    m71_dt = b1["mtp_metrics_delta"]["draft_tokens_total"] + b2["mtp_metrics_delta"]["draft_tokens_total"]
    m71_da = b1["mtp_metrics_delta"]["accepted_tokens_total"] + b2["mtp_metrics_delta"]["accepted_tokens_total"]
    m71_tp = b1["mtp_metrics_delta"]["tokens_predicted_total"] + b2["mtp_metrics_delta"]["tokens_predicted_total"]
    m71_s47_dt = b1["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"] + b2["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"]
    m71_s47_da = b1["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"] + b2["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"]

    acc70 = round(100.0 * m70_da / m70_dt, 2)
    acc71 = round(100.0 * m71_da / m71_dt, 2)
    s47_70 = round(100.0 * m70_s47_da / m70_s47_dt, 2) if m70_s47_dt else 0.0
    s47_71 = round(100.0 * m71_s47_da / m71_s47_dt, 2) if m71_s47_dt else 0.0
    report["mtp_acceptance"] = {
        "v070": {
            "tokens_predicted_total": m70_tp,
            "draft_tokens_total": m70_dt,
            "accepted_tokens_total": m70_da,
            "overall_acceptance_pct": acc70,
            "slots_4_to_7_draft_tokens": m70_s47_dt,
            "slots_4_to_7_accepted_tokens": m70_s47_da,
            "slots_4_to_7_acceptance_pct": s47_70,
        },
        "v071": {
            "tokens_predicted_total": m71_tp,
            "draft_tokens_total": m71_dt,
            "accepted_tokens_total": m71_da,
            "overall_acceptance_pct": acc71,
            "slots_4_to_7_draft_tokens": m71_s47_dt,
            "slots_4_to_7_accepted_tokens": m71_s47_da,
            "slots_4_to_7_acceptance_pct": s47_71,
        },
        "overall_delta_pp": round(acc71 - acc70, 2),
        "slots_4_to_7_delta_pp": round(s47_71 - s47_70, 2),
    }
    print(f"  v0.7.0 ({m70_tp} tok): {m70_da}/{m70_dt} = {acc70:.2f}% (slots 4..7: {m70_s47_da}/{m70_s47_dt} = {s47_70:.2f}%)")
    print(f"  v0.7.1 ({m71_tp} tok): {m71_da}/{m71_dt} = {acc71:.2f}% (slots 4..7: {m71_s47_da}/{m71_s47_dt} = {s47_71:.2f}%) | delta={acc71 - acc70:+.2f} pp")

    out_path = raw_dir / "abba_aggregated_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
