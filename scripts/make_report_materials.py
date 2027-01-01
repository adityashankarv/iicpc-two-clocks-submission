"""Build plots (PNG) and CSV tables for the report from a practice run.

  python scripts/make_report_materials.py --practice results/practice.json \
      --oracle results/cpu_twoclocks/oracle_cpu_fp16.json --out docs/report_materials

Needs matplotlib. Reads practice.json, its _counters.json and _summary.json (run twoclocks.metrics first).
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARS = ["baseline", "optimized", "ablation"]
COL = dict(baseline="#888888", optimized="#1f77b4", ablation="#ff7f0e")


def median_trial_index(trials, key):
    vals = [t[key] for t in trials]
    m = statistics.median(vals)
    return min(range(len(vals)), key=lambda i: abs(vals[i] - m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", type=Path, default=Path("results/practice.json"))
    ap.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/report_materials"))
    a = ap.parse_args()
    pr = json.loads(a.practice.read_text())
    ctr = json.loads(a.practice.with_name(a.practice.stem + "_counters.json").read_text())
    sm = json.loads(a.practice.with_name(a.practice.stem + "_summary.json").read_text())
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from twoclocks.kit import read_kit_text
    inputs = json.loads(read_kit_text(a.inputs))
    env = pr["environment"]
    tag = "official T4" if env.get("official") else f"CPU {env.get('dtype')} - NOT official T4"
    out = a.out
    (out / "tables").mkdir(parents=True, exist_ok=True)

    # ---- tables -----------------------------------------------------------------------------------
    with open(out / "tables" / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "variant", "exact_min", "makespan_ms_median", "ttft_p95_ms_median",
                    "gap_p95_ms_median", "peak_allocated_mib_median", "trial_values_primary"])
        for wl, vs in sm.items():
            for v in VARS:
                if v not in vs:
                    continue
                s = vs[v]
                key = "ttft_p95_ms" if wl == "burst" else "gap_p95_ms"
                w.writerow([wl, v, s["exact_fraction_min"], round(s["makespan_ms"], 1), round(s["ttft_p95_ms"], 1),
                            round(s.get("gap_p95_ms") or 0, 1) if wl == "pressure" else "",
                            s["peak_allocated_mib"], ";".join(f"{t[key]:.1f}" for t in s["trials"])])
    with open(out / "tables" / "counters.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["steps", "decode_forwards", "decode_tokens", "prefill_chunks", "prefill_tokens",
                "prefix_hit_tokens", "full_prompt_hits"]
        w.writerow(["workload", "variant", "trial"] + keys + ["mean_step_ms", "max_step_ms"])
        for wl, vs in ctr["workloads"].items():
            for v in VARS:
                for i, t in enumerate(vs.get(v, {}).get("trials", [])):
                    durs = [s["dur_ms"] for s in t["trace"]]
                    w.writerow([wl, v, i + 1] + [t["counters"][k] for k in keys]
                               + [round(statistics.mean(durs), 1), round(max(durs), 1)])
    with open(out / "tables" / "burst_ttft_per_request.csv", "w", newline="") as f:
        w = csv.writer(f)
        rids = [r["request_id"] for r in inputs["burst"]]
        w.writerow(["variant", "trial"] + rids)
        for v in VARS:
            for i, t in enumerate(sm["burst"].get(v, {}).get("trials", [])):
                w.writerow([v, i + 1] + [round(t["ttft_ms"][r], 1) for r in rids])
    with open(out / "tables" / "pressure_steady_worst_gaps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "trial", "s0", "s1", "s2", "s3", "p95(max)", "p95_ttft_all"])
        for v in VARS:
            for i, t in enumerate(sm["pressure"].get(v, {}).get("trials", [])):
                g = t["steady_worst_gap_ms"]
                w.writerow([v, i + 1] + [round(g[k], 1) for k in ("s0", "s1", "s2", "s3")]
                           + [round(t["gap_p95_ms"], 1), round(t["ttft_p95_ms"], 1)])

    # ---- fig1: primary metrics ----------------------------------------------------------------------
    panels = [("burst", "ttft_p95_ms", "Burst p95 TTFT"), ("pressure", "gap_p95_ms", "Pressure p95 worst steady gap"),
              ("pressure", "ttft_p95_ms", "Pressure p95 TTFT (guard)"), ("burst", "makespan_ms", "Burst makespan (guard)"),
              ("pressure", "makespan_ms", "Pressure makespan (guard)")]
    fig, axs = plt.subplots(1, len(panels), figsize=(18, 3.8))
    for ax, (wl, key, title) in zip(axs, panels):
        for j, v in enumerate(VARS):
            if v not in sm[wl]:
                continue
            vals = [t[key] for t in sm[wl][v]["trials"]]
            med = statistics.median(vals)
            ax.bar(j, med, color=COL[v])
            ax.plot([j] * len(vals), vals, "k.", ms=4)
            ax.text(j, med, f"{med:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3), VARS, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("ms")
    fig.suptitle(f"Primary and guard metrics, median of trials (dots = trials) [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_primary_metrics.png", dpi=130)
    plt.close(fig)

    # ---- fig2: burst per-request TTFT ---------------------------------------------------------------
    rids = [r["request_id"] for r in inputs["burst"]]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for j, v in enumerate(VARS):
        if v not in sm["burst"]:
            continue
        tr = sm["burst"][v]["trials"]
        t = tr[median_trial_index(tr, "ttft_p95_ms")]
        ax.bar([i + (j - 1) * 0.27 for i in range(len(rids))], [t["ttft_ms"][r] for r in rids], 0.27, color=COL[v], label=v)
    lens = {r["request_id"]: len(r["prompt_ids"]) for r in inputs["burst"]}
    arr = {r["request_id"]: r["arrival_ms"] for r in inputs["burst"]}
    ax.set_xticks(range(len(rids)), [f"{r}\n{lens[r]}t@{arr[r]}ms" for r in rids], fontsize=7)
    ax.set_ylabel("TTFT ms")
    ax.legend(fontsize=8)
    ax.set_title(f"Burst: TTFT per request (median trial). Label = prompt tokens @ release [{tag}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig2_burst_ttft_per_request.png", dpi=130)
    plt.close(fig)

    # ---- fig3: pressure steady-stream timelines ---------------------------------------------------------
    steady = [r["request_id"] for r in inputs["pressure"] if r.get("steady")]
    longs = [r["request_id"] for r in inputs["pressure"] if not r.get("steady")]
    vs = [v for v in VARS if v in sm["pressure"]]
    fig, axs = plt.subplots(len(vs), 1, figsize=(11, 2.8 * len(vs)), sharex=True)
    for ax, v in zip(axs, vs):
        tr = sm["pressure"][v]["trials"]
        i = median_trial_index(tr, "gap_p95_ms")
        t = pr["workloads"]["pressure"][v]["trials"][i]
        for k, s in enumerate(steady):
            ax.plot(t["commit_ms"][s], range(1, len(t["commit_ms"][s]) + 1), ".-", ms=3, lw=0.8, label=s)
        for l in longs:
            ax.axvline(t["scheduled_arrival_ms"][l], color="r", lw=0.6, alpha=0.5)
            ax.plot(t["commit_ms"][l][0], 1, "rv", ms=5)
        trig = ctr["workloads"]["pressure"][v]["trials"][i]["trigger_ms"]
        ax.axvline(trig, color="k", ls="--", lw=0.8)
        ax.set_ylabel("steady token #")
        ax.set_title(f"{v}: steady commits (lines), long-prompt releases (red lines), long first tokens (red v), "
                     f"trigger (dashed). Worst gap p95 = {tr[i]['gap_p95_ms']:.0f} ms", fontsize=8)
        ax.legend(fontsize=7, loc="lower right")
    axs[-1].set_xlabel(f"ms from replay start [{tag}]")
    fig.tight_layout()
    fig.savefig(out / "fig3_pressure_steady_timeline.png", dpi=130)
    plt.close(fig)

    # ---- fig4: steady gaps over time -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for v in vs:
        tr = sm["pressure"][v]["trials"]
        i = median_trial_index(tr, "gap_p95_ms")
        t = pr["workloads"]["pressure"][v]["trials"][i]
        xs, ys = [], []
        for s in steady:
            c = t["commit_ms"][s]
            xs += c[1:]
            ys += [b - a for a, b in zip(c, c[1:])]
        ax.plot(xs, ys, ".", ms=3, color=COL[v], label=v)
    ax.set_xlabel("commit time ms")
    ax.set_ylabel("gap to previous token ms")
    ax.legend(fontsize=8)
    ax.set_title(f"Pressure: every steady-stream inter-token gap (median trial) [{tag}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig4_pressure_gaps.png", dpi=130)
    plt.close(fig)

    # ---- fig5: engine step trace (mechanism evidence) ---------------------------------------------------------
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
    for ax, wl in zip(axs, ["pressure", "burst"]):
        for v in vs:
            tr = sm[wl][v]["trials"]
            key = "gap_p95_ms" if wl == "pressure" else "ttft_p95_ms"
            i = median_trial_index(tr, key)
            trace = ctr["workloads"][wl][v]["trials"][i]["trace"]
            ax.step([s["t"] for s in trace], [s["decode_forwards"] for s in trace], where="post", color=COL[v],
                    lw=0.9, label=f"{v}: decode forwards / step")
        ax.set_ylabel("forwards per step")
        ax.set_title(f"{wl}: target decode forwards per engine step (counter in twoclocks/engine.py trace) [{tag}]",
                     fontsize=9)
        ax.legend(fontsize=7)
    axs[-1].set_xlabel("ms since first step")
    fig.tight_layout()
    fig.savefig(out / "fig5_step_trace_decode_forwards.png", dpi=130)
    plt.close(fig)

    # ---- fig6: step duration vs decode batch size --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    for v in vs:
        xs, ys = [], []
        for t in ctr["workloads"]["pressure"][v]["trials"]:
            for s in t["trace"]:
                xs.append(s["decode_batch"] + (0.15 if s.get("chunk_rid") else -0.15) + (VARS.index(v) - 1) * 0.05)
                ys.append(s["dur_ms"])
        ax.plot(xs, ys, ".", ms=3, color=COL[v], label=v, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("decode batch size this step (right of tick = step also ran a prefill chunk)", fontsize=8)
    ax.set_ylabel("step duration ms (log)")
    ax.set_title(f"Pressure: step cost vs number of decoding streams [{tag}]", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig6_step_cost_vs_batch.png", dpi=130)
    plt.close(fig)
    # ---- fig7: decode microbenchmark (scripts/bench_decode_batch.py) -------------------------------------------
    for bench in sorted((out / "tables").glob("decode_batch_bench_*.csv")):
        rows = list(csv.DictReader(open(bench)))
        fig, ax = plt.subplots(figsize=(7, 4))
        styles = {"separate": (COL["ablation"], "B separate HF forwards (baseline)"),
                  "batched": (COL["optimized"], "one batched forward (optimized @cbd4308)"),
                  "lean_separate": ("#d62728", "B separate lean forwards (ablation, lean)"),
                  "lean_batched": ("#2ca02c", "one lean batched forward (optimized, lean)")}
        for mode, (c, lab) in styles.items():
            rr = [r for r in rows if r["mode"] == mode]
            if not rr:
                continue
            ax.errorbar([int(r["batch"]) for r in rr], [float(r["median_ms"]) for r in rr],
                        yerr=[[float(r["median_ms"]) - float(r["min_ms"]) for r in rr],
                              [float(r["max_ms"]) - float(r["median_ms"]) for r in rr]],
                        marker="o", color=c, capsize=3, label=lab)
        ax.set_xlabel("decoding streams B")
        ax.set_ylabel("ms to advance all B streams by one token")
        ax.set_title(f"Decode step cost vs streams, median (min-max) [{bench.stem.replace('decode_batch_bench_', '')}]", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"fig7_{bench.stem}.png", dpi=130)
        plt.close(fig)
    print("wrote", sorted(p.name for p in out.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
