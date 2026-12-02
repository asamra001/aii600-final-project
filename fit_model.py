"""Fit the parking model to the real data (checklist item 4).

Fits 2021-2024 (data/model/agg.csv, split == "fit"); 2025 stays held out for evaluation (D28).
Runs the headline payment shift and each sensitivity scenario from model.SHIFT_SCENARIOS (D37, D38, D40),
plus the naive model (paid cars taken as all cars, no capacity limit) for comparison (D18).

Outputs to results/fit/ (results/fit_quick/ with --quick):
  <scenario>.npz      posterior draws, kept by chain (for forecasts, the decision rule and EVPI later)
  fit_summary.csv     mean, sd, 90% interval, R-hat and effective sample size for the main parameters
  diagnostics.csv     per scenario: worst R-hat, smallest effective sample size, divergences, minutes
Finished scenarios are skipped on a rerun (use --force to refit).

Usage (repo root; the simulation files simcity.py and model.py in sim/):
  python prepare_model_data.py
  python fit_model.py --quick                  # 2-3 minute smoke test, results not for use
  python fit_model.py --workers 2              # all default scenarios + naive
  python fit_model.py --scenarios per_area     # optional: each area its own shift, from estimate_shift.py
  python fit_model.py --summary                # reprint the tables from saved results
Each worker runs 2 chains in parallel, so it uses about 2 CPU cores and 1-2 GB of memory.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")  # before jax loads (also in workers)

import numpy as np
import pandas as pd

AREAS = ["Commercial Core", "Ballard", "Pike-Pine", "Capitol Hill", "First Hill", "Columbia City"]
DATA = Path("data/model")
SHIFT_SUMMARY = Path("figures/5_shift_summary.csv")
PARAMS = ["beta", "beta0", "tau", "rho", "psi_pre", "theta_post", "sigma_zone", "phi_d", "phi_y",
          "beta_ap", "beta_period", "beta_sat", "tau_ap", "sat_factor", "rho_carry"]
PERIODS = ["morning", "afternoon", "evening"]
PER_AREA = ["beta", "rho", "psi_pre", "theta_post"]


def model_hash(sim_dir, name=None):
    """Fingerprint of model.py, so a changed model is refitted even when the data did not change."""
    return hashlib.md5((Path(sim_dir) / "model.py").read_bytes()).hexdigest()[:12]


def load_model(sim_dir):
    sys.path.insert(0, str(Path(sim_dir).resolve()))
    import model as m
    return m


def per_area_shift():
    """Each area's pooled shift from estimate_shift.py (main window, Mon-Fri)."""
    if not SHIFT_SUMMARY.exists():
        sys.exit(f"per_area needs {SHIFT_SUMMARY}: run python estimate_shift.py first")
    s = pd.read_csv(SHIFT_SUMMARY)
    s = s[(s.window == "main (8-4 wk before)") & (s.weekdays == "Mon-Fri") & s.group.str.startswith("area ")]
    vals = {g[5:]: round(float(v), 2) for g, v in zip(s.group, s["shift"])}
    missing = [a for a in AREAS if a not in vals]
    if missing:
        sys.exit(f"No per-area shift for {missing} in {SHIFT_SUMMARY}")
    return vals


def load_tables():
    agg = pd.read_csv(DATA / "agg.csv", parse_dates=["week"])
    calib = pd.read_csv(DATA / "calib.csv")
    fit = agg[agg.split == "fit"].copy()
    years = sorted(fit.year.unique())
    fit["y_i"] = fit.year.map({y: i for i, y in enumerate(years)})
    fit["a"] = fit.area.map({a: i for i, a in enumerate(AREAS)})
    calib["a"] = calib.area.map({a: i for i, a in enumerate(AREAS)})
    return fit.reset_index(drop=True), calib, [int(y) for y in years]


def run_one(job):
    name, shift, opts = job
    out = Path(opts["out"])
    m = load_model(opts["sim_dir"])
    fit, calib, years = load_tables()
    model = m.naive_model if name == "naive" else m.full_model
    if name != "naive":
        m.SHIFT = shift
    t0 = time.time()
    mcmc = m.fit(model, fit, calib, AREAS, years, seed=opts["seed"], warmup=opts["warmup"],
                 samples=opts["samples"], chains=opts["chains"])
    draws = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    minutes = round((time.time() - t0) / 60, 1)
    np.savez_compressed(out / f"{name}.npz", **draws,
                        _meta=np.array([json.dumps(dict(scenario=name, shift=shift, years=years, areas=AREAS,
                                                        divergences=div, minutes=minutes, warmup=opts["warmup"],
                                                        samples=opts["samples"], n_rows=len(fit),
                                                        model_hash=model_hash(opts["sim_dir"], name)))]))
    print(f"  {name}: done in {minutes} min, {div} divergences", flush=True)
    return name


def summarise(out):
    from numpyro.diagnostics import summary
    rows, diag = [], []
    for f in sorted(out.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["_meta"][0]))
        draws = {k: z[k] for k in z.files if not k.startswith("_")}
        stats = summary(draws, prob=0.9)
        worst_rhat, min_ess = 0.0, np.inf
        for k, s in stats.items():
            worst_rhat = max(worst_rhat, float(np.nanmax(s["r_hat"])))
            min_ess = min(min_ess, float(np.nanmin(s["n_eff"])))
        diag.append(dict(scenario=meta["scenario"], shift=str(meta["shift"]), max_rhat=round(worst_rhat, 3),
                         min_ess=round(min_ess), divergences=meta["divergences"], minutes=meta["minutes"]))
        for p in PARAMS:
            if p not in stats:
                continue
            s = stats[p]
            mean = np.asarray(s["mean"])
            if p == "beta_ap":                                   # area x period (D48)
                labels = [(AREAS[i], PERIODS[j]) for i in range(mean.shape[0]) for j in range(mean.shape[1])]
            elif p == "beta_period":
                labels = [("all", q) for q in PERIODS]
            else:
                mean = np.atleast_1d(mean)
                labels = [(AREAS[i] if p in PER_AREA else "all", "") for i in range(len(mean))]
            flat = {k: np.asarray(s[k]).reshape(-1) for k in ["mean", "std", "5.0%", "95.0%", "r_hat", "n_eff"]}
            for i, (ar, per) in enumerate(labels):
                rows.append(dict(scenario=meta["scenario"], param=p, area=ar, period=per,
                                 mean=float(flat["mean"][i]), sd=float(flat["std"][i]), lo90=float(flat["5.0%"][i]),
                                 hi90=float(flat["95.0%"][i]), r_hat=float(flat["r_hat"][i]),
                                 ess=float(flat["n_eff"][i])))
    if not rows:
        print(f"No results in {out}")
        return
    res = pd.DataFrame(rows).round(4)
    res.to_csv(out / "fit_summary.csv", index=False)
    d = pd.DataFrame(diag)
    d.to_csv(out / "diagnostics.csv", index=False)
    print("\nDiagnostics (want max R-hat < 1.01-1.05, min ESS > 100-200, few divergences):")
    print(d.to_string(index=False))
    b = res[(res.param == "beta")].copy()
    b["cell"] = b.apply(lambda r: f"{r['mean']:+.2f} [{r.lo90:+.2f}, {r.hi90:+.2f}]", axis=1)
    tab = b.pivot(index="area", columns="scenario", values="cell").reindex(AREAS)
    order = [c for c in ["headline", "no_change", "more_pay", "fewer_pay", "much_fewer_pay", "split_periods",
                         "per_area", "naive"] if c in tab.columns]
    print("\nPrice elasticity by area (average over times of day, weekdays): mean [90% interval]. "
          "-0.3 means a 10% higher rate gives ~3% fewer cars.")
    print(tab[order].to_string())
    b0 = res[res.param == "beta0"].set_index("scenario")
    print("\nCitywide average elasticity (beta0):")
    print(b0[["mean", "lo90", "hi90"]].reindex([c for c in order if c in b0.index]).round(3).to_string())
    head = "headline" if "headline" in set(res.scenario) else res.scenario.iloc[0]
    ap = res[(res.param == "beta_ap") & (res.scenario == head)]
    if len(ap):
        ap = ap.assign(cell=ap.apply(lambda r: f"{r['mean']:+.2f} [{r.lo90:+.2f}, {r.hi90:+.2f}]", axis=1))
        print(f"\nPrice elasticity by area and time of day ({head}, weekdays):")
        print(ap.pivot(index="area", columns="period", values="cell").reindex(AREAS)[PERIODS].to_string())
        bp = res[(res.param == "beta_period") & (res.scenario == head)].set_index("period")
        print("Citywide shift by time of day: " + ", ".join(
            f"{q} {bp.loc[q, 'mean']:+.2f} [{bp.loc[q, 'lo90']:+.2f}, {bp.loc[q, 'hi90']:+.2f}]" for q in PERIODS))
        sf = res[(res.param == "sat_factor") & (res.scenario == head)]
        sb = res[(res.param == "beta_sat") & (res.scenario == head)]
        if len(sf):                                                   # D49: Saturday multiplies the reaction
            r_ = sf.iloc[0]
            print(f"Saturday reaction = weekday reaction x {r_['mean']:.2f} [{r_.lo90:.2f}, {r_.hi90:.2f}]")
        elif len(sb):
            r_ = sb.iloc[0]
            print(f"Saturday shift: {r_['mean']:+.2f} [{r_.lo90:+.2f}, {r_.hi90:+.2f}] (added on Saturdays)")
    print(f"\nWrote {out / 'fit_summary.csv'} and {out / 'diagnostics.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", help="names from model.SHIFT_SCENARIOS, per_area, naive (default: all but per_area)")
    ap.add_argument("--workers", type=int, default=1, help="scenarios fitted at once (each uses ~2 cores)")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim-dir", default="sim", help="folder with model.py and simcity.py (default sim)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 40 warmup + 40 samples, headline + naive")
    ap.add_argument("--force", action="store_true", help="refit scenarios that already have results")
    ap.add_argument("--summary", action="store_true", help="only reprint tables from saved results")
    a = ap.parse_args()

    out = Path("results/fit_quick" if a.quick else "results/fit")
    out.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summarise(out)
        return
    if not (DATA / "agg.csv").exists():
        sys.exit("Missing data/model/agg.csv: run python prepare_model_data.py first")
    if not (Path(a.sim_dir) / "model.py").exists():
        sys.exit(f"model.py not found in {a.sim_dir}/ (set --sim-dir)")

    m = load_model(a.sim_dir)
    scen = dict(m.SHIFT_SCENARIOS)
    names = a.scenarios or (["headline", "naive"] if a.quick else list(scen) + ["naive"])
    if "per_area" in names:
        scen["per_area"] = per_area_shift()
        print("per_area shifts:", scen["per_area"])
    old = out / "carry_over.npz"                               # D57's one-off fit; D58 made carry-over the default
    if old.exists():
        old.rename(out / "carry_over.npz.old")
        print(f"Renamed {old} to carry_over.npz.old (carry-over is now part of every fit, D58)")
    unknown = [n for n in names if n not in scen and n != "naive"]
    if unknown:
        sys.exit(f"Unknown scenarios {unknown}; choose from {list(scen) + ['per_area', 'naive']}")
    if a.quick:
        a.warmup, a.samples = 40, 40
    fit, calib, years = load_tables()

    def stale(n):
        """A saved fit is reused only if it was made from the same data (row count) and the same model.py."""
        f = out / f"{n}.npz"
        if not f.exists():
            return True
        try:
            meta = json.loads(str(np.load(f, allow_pickle=False)["_meta"][0]))
        except Exception:
            return True
        return meta.get("n_rows") != len(fit) or meta.get("model_hash") != model_hash(a.sim_dir, n)

    old_fits = [n for n in names if (out / f"{n}.npz").exists() and stale(n)]
    if old_fits:
        print("Saved fits made from different data or an older model.py will be refitted:", ", ".join(old_fits))
    todo = [n for n in names if a.force or stale(n)]
    skipped = [n for n in names if n not in todo]
    if skipped:
        print("Already fitted with this data (skipped):", ", ".join(skipped))
    print(f"Fitting {len(fit):,} zone-period-weeks ({years[0]}-{years[-1]}) and {len(calib):,} manual-count rows; "
          f"scenarios: {', '.join(todo) or 'none'}")
    opts = dict(out=str(out), sim_dir=a.sim_dir, warmup=a.warmup, samples=a.samples, chains=a.chains, seed=a.seed)
    jobs = [(n, scen.get(n), opts) for n in todo]
    if a.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for _ in pool.imap_unordered(run_one, jobs):
                pass
    else:
        for j in jobs:
            run_one(j)
    summarise(out)


if __name__ == "__main__":
    main()
