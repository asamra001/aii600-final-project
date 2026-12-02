"""Simulation check with known parameters (checklist item 3; Plan v2 section 3; D4).

For each simulated city: draw true parameters, simulate data, fit the full model and the naive model,
and record whether each 90% posterior interval contains the truth. Results are appended to a CSV after
every city, so the run can be stopped and resumed.

Usage:
    python sim_check.py --sims 50 --workers 4        # the full check (each worker fits one city at a time)
    python sim_check.py --summary                    # coverage table from the results so far
Each city's true post-2019 payment shift is drawn around 0 (sd 0.3); the model assumes --assumed-shift (D37),
so the results show both coverage and how much a wrong assumption costs.
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

AREAS = ["Commercial Core", "Ballard", "Pike-Pine", "Capitol Hill", "First Hill", "Columbia City"]
GROUPS = ["beta", "beta0", "rho", "psi_pre", "theta_post"]


def run_one(args):
    sim_id, opts = args
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
    import jax  # noqa: F401  (import inside the worker so each process owns its device)
    import simcity as sc
    import model as m

    rates = pd.read_csv(opts["rates"], parse_dates=["effective_date"])
    # truth: a citywide post-2019 payment shift plus small area differences; the model assumes SHIFT (D37)
    sim = sc.simulate(rates, AREAS, seed=1000 + sim_id, blocks_per_area=opts["blocks"],
                      eps_sd=opts["true_shift_sd"], area_eps_sd=0.1, rate_rule=opts.get("rate_rule"),
                      cell_sd=opts.get("cell_sd", 0.0), ar_sd=opts.get("ar_sd", 0.0), ar_rho=opts.get("ar_rho", 0.9),
                      season_sd=opts.get("season_sd", 0.0))
    agg = sc.aggregate(sim.obs)
    m.SHIFT = opts["assumed_shift"]
    m.CELL_EFFECTS = opts.get("variant", "cells") == "cells"
    m.SEASONS = opts.get("seasons", True)
    t0 = time.time()
    full = m.fit(m.full_model, agg, sim.calib, AREAS, sim.years, seed=sim_id, warmup=opts["warmup"],
                 samples=opts["samples"], chains=2)
    post = {k: np.asarray(v) for k, v in full.get_samples().items()}
    from numpyro.diagnostics import summary
    rhat = summary({k: np.asarray(v) for k, v in full.get_samples(group_by_chain=True).items() if k in GROUPS})
    div = int(np.asarray(full.get_extra_fields()["diverging"]).sum())
    naive = m.fit(m.naive_model, agg, sim.calib, AREAS, sim.years, seed=sim_id, warmup=opts["warmup"],
                  samples=opts["samples"], chains=1)
    nbeta = np.asarray(naive.get_samples()["beta"])
    secs = time.time() - t0

    tr = sim.truth
    truth = {"beta": tr.beta, "beta0": np.array([tr.beta0]), "rho": tr.rho, "psi_pre": tr.psi_pre,
             "theta_post": (1 - tr.rho) * tr.psi_pre * np.exp(tr.eps)}
    rows = []
    for g in GROUPS:
        draws = post[g].reshape(post[g].shape[0], -1)
        lo, hi = np.percentile(draws, [5, 95], axis=0)
        names = ["all"] if g == "beta0" else AREAS
        for i, name in enumerate(names):
            t = float(truth[g][i])
            row = {"sim": sim_id, "param": g, "area": name, "truth": t, "mean": float(draws[:, i].mean()),
                   "lo90": float(lo[i]), "hi90": float(hi[i]), "covered": bool(lo[i] <= t <= hi[i]),
                   "rhat": float(np.max(rhat[g]["r_hat"])), "divergences": div, "seconds": round(secs),
                   "true_shift": float(np.mean(tr.eps)), "assumed_shift": opts["assumed_shift"],
                   "variant": opts.get("variant", "cells"), "rate_rule": opts.get("rate_rule") or "real"}
            if g == "beta":
                row["naive_mean"] = float(nbeta[:, i].mean())
            rows.append(row)
    return rows


def summarise(path):
    r = pd.read_csv(path)
    n = r.sim.nunique()
    ok = r.groupby("sim").rhat.max() < 1.05
    print(f"{n} simulated cities ({ok.sum()} with all R-hat < 1.05; "
          f"{(r.groupby('sim').divergences.first() > 0).sum()} with any divergences)\n")
    t = r.groupby("param").agg(coverage_90=("covered", "mean"), intervals=("covered", "size"),
                               mean_width=("hi90", lambda s: (s - r.loc[s.index, "lo90"]).mean()),
                               mean_error=("mean", lambda s: (s - r.loc[s.index, "truth"]).mean()))
    t["coverage_90"] = (100 * t.coverage_90).round(1)
    print("Coverage of 90% intervals (target about 90%):\n" + t.round(3).to_string())
    b = r[r.param == "beta"]
    print(f"\nPrice elasticity, mean error: full model {np.mean(b['mean'] - b.truth):+.3f}, "
          f"naive model {np.mean(b.naive_mean - b.truth):+.3f}  (negative truth; error toward 0 is positive)")
    k = len(r[r.param == "beta"]) or 1
    lo = 0.9 - 1.96 * np.sqrt(0.09 / k)
    print(f"With {k} elasticity intervals, coverage between {100 * lo:.0f}% and {100 * (1.8 - lo):.0f}% "
          "is consistent with a true 90%.")
    print("\nElasticity by gap between true and assumed post-2019 shift:")
    by_shift(path)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=10, help="blocks per area")
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--assumed-shift", type=float, default=0.0, help="post-2019 shift the model assumes (D37)")
    ap.add_argument("--true-shift-sd", type=float, default=0.3, help="spread of the true shift across cities")
    ap.add_argument("--rate-rule", choices=["real", "sdot"], default="real",
                    help="sdot: SDOT's rule sets each city's rates from its simulated occupancy (D42)")
    ap.add_argument("--cell-sd", type=float, default=0.0, help="spread of zone x period demand levels (D42)")
    ap.add_argument("--ar-sd", type=float, default=0.0, help="weekly demand swing, AR(1) innovation sd (D42)")
    ap.add_argument("--ar-rho", type=float, default=0.95)
    ap.add_argument("--season-sd", type=float, default=0.0, help="spread of each area's yearly pattern (D46)")
    ap.add_argument("--no-seasons", action="store_true", help="fit without the yearly pattern (D46 comparison)")
    ap.add_argument("--variant", choices=["cells", "zone"], default="cells",
                    help="cells: zone x period levels + Mundlak (D42); zone: the earlier model")
    ap.add_argument("--rates", default="data/rate_history.csv")
    ap.add_argument("--out", default="results/sim_check.csv")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary:
        summarise(out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out).sim) if out.exists() else set()
    todo = [i for i in range(a.sims) if i not in done]
    opts = dict(blocks=a.blocks, warmup=a.warmup, samples=a.samples, rates=a.rates,
                assumed_shift=a.assumed_shift, true_shift_sd=a.true_shift_sd,
                rate_rule=None if a.rate_rule == "real" else a.rate_rule, cell_sd=a.cell_sd, ar_sd=a.ar_sd,
                ar_rho=a.ar_rho, variant=a.variant, season_sd=a.season_sd, seasons=not a.no_seasons)
    print(f"{len(done)} cities done, {len(todo)} to run with {a.workers} worker(s)", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for rows in pool.imap_unordered(run_one, [(i, opts) for i in todo]):
            df = pd.DataFrame(rows)
            df.to_csv(out, mode="a", header=not out.exists(), index=False)
            b = df[df.param == "beta"]
            print(f"city {df.sim.iloc[0]}: {df.seconds.iloc[0]}s, elasticity coverage {b.covered.mean():.0%}, "
                  f"max R-hat {df.rhat.max():.2f}, divergences {df.divergences.iloc[0]}", flush=True)
    summarise(out)


def by_shift(path):
    """Elasticity error against how far the true shift was from the assumed one."""
    r = pd.read_csv(path)
    b = r[r.param == "beta"].copy()
    b["gap"] = (b.true_shift - b.assumed_shift).abs()
    b["band"] = pd.cut(b.gap, [0, 0.1, 0.2, 0.4, 10], labels=["<0.1", "0.1-0.2", "0.2-0.4", ">0.4"])
    print(b.groupby("band", observed=True).agg(intervals=("covered", "size"), coverage_90=("covered", "mean"),
                                               mean_error=("mean", lambda s: (s - b.loc[s.index, "truth"]).mean()))
          .round(3).to_string())


if __name__ == "__main__":
    main()
