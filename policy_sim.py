"""Main evidence for the pricing rule (D17, D52): policies scored against known truth in simulated cities.

For each simulated city (sim/simcity.py, with SDOT's +/-$0.50 rule setting 2021-2025 rates from its own
simulated occupancy, zone x period demand levels, slow weekly swings, seasons and time-of-day price reactions):
  1. fit the full and naive models on 2021-2024 only (sim/model.py, the same code as the real fit)
  2. let every policy choose 2025 rates with the exact machinery of decide_2025.py
  3. score every policy with the city's TRUE demand: expected occupied share (capacity-capped) at the chosen rate,
     for each 2025 week, loss = r (occ - 0.85)+ + (0.70 - occ)+ in space-hours, r = 2
Policies: ours r=2, ours capped (+/-$1 a cycle, own path), point forecast, ours r=1, naive model, SDOT rule
(what the simulated SDOT actually did in 2025), no change, and perfect info (best rate with the true demand).
The true payment ratio is unchanged since 2018-19 in these cities and the model assumes so (shift 0), so this
tests the pricing rule, not the payment assumption (that is the job of the payment scenarios in decide_2025.py).

Outputs: results/policy_sim/city_<seed>.csv, results/policy_sim/summary.csv, figures/10_policy_sim.png
Usage (repo root, sim files in sim/):
  python policy_sim.py --cities 5                 # about 10-20 min per city on a laptop
  python policy_sim.py --cities 3 --start 103     # more cities later; finished cities are kept
  python policy_sim.py --summary                  # reprint the summary from saved cities
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_raw_plots as mrp
import evaluate_2025 as ev
import decide_2025 as dc

AREAS = ev.AREAS
OUT = Path("results/policy_sim")
POLICIES = ["perfect info", "ours r=2", "ours capped", "point forecast", "ours r=1", "naive model", "SDOT rule",
            "no change"]
CITY = dict(blocks_per_area=10, eps_sd=0.0, rate_rule="sdot", cell_sd=0.3, ar_sd=0.05, ar_rho=0.95,
            season_sd=0.15, beta_period_sd=0.15)


def draws_from(mcmc, n=ev.N_DRAWS):
    d = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    pick = ev.rng.choice(len(d["beta0"]), min(n, len(d["beta0"])), replace=False)
    return {k: v[pick] for k, v in d.items()}


def city_tables(sim):
    agg = __import__("simcity").aggregate(sim.obs)
    cyc = sim.obs.groupby(["zone", "period", "week"]).effective_date.first().rename("effective_date")
    agg = agg.merge(cyc.reset_index(), on=["zone", "period", "week"], how="left")
    agg["year"] = agg.week.dt.year
    agg["split"] = np.where(agg.year == 2025, "holdout", "fit")
    agg["dt"] = 0
    fit = agg[agg.split == "fit"].copy()
    years = sorted(fit.year.unique())
    fit["y_i"] = fit.year.map({y: i for i, y in enumerate(years)})
    return agg, fit, [int(y) for y in years]


def true_loss(sim, zone, period, cycle, price):
    """True expected loss per week (space-hours outside the band) if `price` had been charged for this cycle."""
    t = sim.truth
    o = sim.obs[(sim.obs.zone == zone) & (sim.obs.period == period) & (sim.obs.week.dt.year == 2025)
                & (sim.obs.effective_date.dt.date == cycle)]
    if o.empty:
        return np.nan
    beta = t.beta[o.a.to_numpy()] + t.beta_p[o.p.to_numpy()]
    mean = np.exp(t.alpha[o.b.to_numpy()] + t.gamma[o.p.to_numpy()] + t.delta[o.a.to_numpy(), o.y_i.to_numpy()]
                  + o.extra.to_numpy() + beta * np.log(price))
    cap = o.capacity.to_numpy().astype(int)
    occupied = ev.expected_censored(mean[None, :], np.array([[t.phi_d]]), cap)[0]
    g = pd.DataFrame({"week": o.week.to_numpy(), "occ": occupied, "spaces": o.spaces.to_numpy()}).groupby("week").sum()
    share = g.occ / g.spaces
    return float((dc.loss(share.to_numpy(), dc.R_HEAD) * g.spaces.to_numpy()).sum() / len(g))


def run_city(seed, rates, m, warmup, samples):
    import simcity as sc
    t0 = time.time()
    sim = sc.simulate(rates, AREAS, seed=seed, **CITY)
    agg, fit, years = city_tables(sim)
    m.SHIFT = 0.0                                               # true payment ratio unchanged in these cities
    full = m.fit(m.full_model, fit, sim.calib, AREAS, years, seed=seed, warmup=warmup, samples=samples, chains=2)
    naive = m.fit(m.naive_model, fit, sim.calib, AREAS, years, seed=seed, warmup=warmup, samples=samples, chains=2)
    draws, ndraws = draws_from(full), draws_from(naive)
    meta = dict(scenario="sim", shift=0.0)
    draws["_meta"] = meta
    dc.HEAD_META.clear()
    dc.HEAD_META.update(meta)
    fit_e, hold = ev.prepare(agg)
    recs = dc.decide(fit_e, hold, draws, ndraws, {})[0]
    col = {"ours r=2": "rate ours r=2", "ours capped": "rate ours capped", "point forecast": "rate point forecast",
           "ours r=1": "rate ours r=1", "naive model": "rate naive model", "SDOT rule": "rate SDOT actual",
           "no change": "rate no change"}
    out = []
    for _, r in recs.iterrows():
        losses = {k: true_loss(sim, r.zone, r.period, r.cycle, r[c]) for k, c in col.items()}
        grid = [true_loss(sim, r.zone, r.period, r.cycle, p) for p in dc.GRID]
        losses["perfect info"] = float(np.nanmin(grid))
        for k, v in losses.items():
            out.append(dict(seed=seed, zone=r.zone, period=r.period, cycle=r.cycle, policy=k,
                            rate=r[col[k]] if k in col else float(dc.GRID[int(np.nanargmin(grid))]), true_loss=v))
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"city_{seed}.csv", index=False)
    print(f"  city {seed}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return df


def summary():
    files = sorted(OUT.glob("city_*.csv"))
    if not files:
        print(f"No cities in {OUT}")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_cyc = df.groupby("seed").cycle.nunique()
    tot = df.groupby(["seed", "policy"]).true_loss.sum().unstack()
    tot = tot.div(n_cyc, axis=0)
    rel = 100 * (tot.div(tot["SDOT rule"], axis=0) - 1)
    s = pd.DataFrame({"mean loss per week": tot.mean(), "vs SDOT rule, mean %": rel.mean(),
                      "min %": rel.min(), "max %": rel.max(),
                      "cities better than SDOT": (rel < 0).sum().astype(int).astype(str) + f"/{len(rel)}"})
    s = s.reindex([p for p in POLICIES if p in s.index])
    s.round(1).to_csv(OUT / "summary.csv")
    print(f"\nTrue loss in 2025 across {len(rel)} simulated cities (space-hours outside 70-85% per week, r = 2):")
    print(s.round(1).to_string())
    gap = 100 * (1 - (tot["SDOT rule"] - tot["ours r=2"]) / (tot["SDOT rule"] - tot["perfect info"]))
    print(f"\nOurs (r = 2) closes {100 - gap.mean():.0f}% of the gap between SDOT's rule and perfect info on average.")
    plot(rel)


def plot(rel):
    order = [p for p in POLICIES if p in rel.columns and p != "SDOT rule"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axvline(0, color=mrp.INK2, lw=1)
    for y, p in enumerate(order[::-1]):
        col = mrp.BLUE if p.startswith("ours") else mrp.ORANGE if p == "naive model" else "#9a9a9a"
        ax.scatter(rel[p], np.full(len(rel), y) + np.random.default_rng(y).uniform(-0.12, 0.12, len(rel)),
                   color=col, alpha=0.6, s=22, lw=0)
        ax.scatter(rel[p].mean(), y, color=col, marker="D", s=50, edgecolor="white", lw=1.5, zorder=3)
        ax.text(rel[p].mean(), y + 0.3, f"{rel[p].mean():+.0f}%", ha="center", fontsize=8, color=mrp.INK)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.set_xlabel("True 2025 loss vs SDOT's rule (%), each dot one simulated city; diamond = mean")
    ax.set_title("Simulated cities with known demand: which pricing policy keeps streets 70-85% full?",
                 loc="left", fontsize=10, color=mrp.INK)
    fig.tight_layout()
    mrp.FIG.mkdir(exist_ok=True)
    fig.savefig(mrp.FIG / "10_policy_sim.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", type=int, default=5)
    ap.add_argument("--start", type=int, default=101, help="first city seed")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--sim-dir", default="sim")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summary()
        return
    sys.path.insert(0, str(Path(a.sim_dir).resolve()))
    import model as m
    rates = pd.read_csv(Path(a.sim_dir) / "rate_history.csv" if (Path(a.sim_dir) / "rate_history.csv").exists()
                        else mrp.RATES, parse_dates=["effective_date"])
    seeds = [s for s in range(a.start, a.start + a.cities) if not (OUT / f"city_{s}.csv").exists()]
    print(f"Simulating and fitting {len(seeds)} cities ({', '.join(map(str, seeds)) or 'none left'})")
    for s in seeds:
        run_city(s, rates, m, a.warmup, a.samples)
    summary()


if __name__ == "__main__":
    main()
