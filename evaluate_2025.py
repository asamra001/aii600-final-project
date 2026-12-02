"""Out-of-sample test on 2025 (checklist items 5 and 7; D6, D28, D44).

The model was fitted on 2021-2024 only. Here every saved fit forecasts every 2025 zone x period x week,
and the forecasts are compared with what happened.

How a forecast is made (per posterior draw):
  yearly pattern (D46) at each 2025 week, when the fit has one
  demand level for 2025 = the area's 2024 level + a random step whose size is the typical year-to-year change
  in that draw (so the forecast is honest about not knowing how 2025 differs from 2024)
  paid share = payment ratio x expected occupied share (capacity-capped) at the 2025 rate in force, plus noise

Compared with:
  naive model        paid cars taken as all cars, no capacity limit (same forecasting rule)
  last 8 weeks       each zone-period's average paid share over its last 8 weeks of 2024
  same week 2024     each zone-period's paid share in the same calendar week of 2024
Two levels: single weeks, and the average over each 2025 rate period (the level a pricing decision uses);
weekday and Saturday rows are scored separately (D48).
Scores: MAE (average miss, percentage points of paid share), and for the models the share of 90% ranges that
contain the actual value (want about 90%) and the average range width.

Rate response: for zone-periods whose rate changed at a 2025 cycle, the change in log paid occupancy
(weeks 2-10 after vs the 8 weeks before), minus the same change for zone-periods whose rate did not change,
compared with what the model's elasticity predicts.

Outputs: results/eval2025/{predictions.csv, metrics.csv, metrics_by_area.csv, rate_response.csv},
         figures/7_eval2025.png
Usage (after fit_model.py):  python evaluate_2025.py            (headline + naive)
                             python evaluate_2025.py --all      (every saved scenario)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln

import make_raw_plots as mrp

AREAS = ["Commercial Core", "Ballard", "Pike-Pine", "Capitol Hill", "First Hill", "Columbia City"]
DATA = Path("data/model")
FITS = Path("results/fit")
OUT = Path("results/eval2025")
KAPPA = 1.25
N_DRAWS = 400
rng = np.random.default_rng(2025)


# ---------------------------------------------------------------- data
def load():
    return prepare(pd.read_csv(DATA / "agg.csv", parse_dates=["week", "effective_date"]))


def prepare(agg):
    """Fit and held-out tables with the model's cell index and centred cell-mean log rate (also used by policy_sim)."""
    fit = agg[agg.split == "fit"].copy()
    hold = agg[agg.split == "holdout"].copy()
    for df in (fit, hold):
        if "dt" not in df:
            df["dt"] = 0
        df["dt"] = df["dt"].astype(int)
    cells = {c: i for i, c in enumerate(sorted(set(zip(fit.zone, fit.p, fit.dt))))}   # as model.to_arrays (D48)
    lr = np.log(fit.rate_usd)
    cmean = lr.groupby([fit.zone, fit.p, fit.dt]).mean() - lr.mean()                # same centring as model.to_arrays
    for df in (fit, hold):
        df["cell"] = [cells.get(c, -1) for c in zip(df.zone, df.p, df.dt)]
        df["cmlr"] = [cmean.get(c, np.nan) for c in zip(df.zone, df.p, df.dt)]
        df["a"] = df.area.map({a: i for i, a in enumerate(AREAS)})
    new = hold[hold.cell < 0]
    if len(new):
        print(f"Left out: {new[['zone', 'period']].drop_duplicates().shape[0]} zone-periods not in the fit data")
    return fit, hold[hold.cell >= 0].reset_index(drop=True)


def load_draws(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["_meta"][0]))
    n_fit = int((pd.read_csv(DATA / "agg.csv", usecols=["split"]).split == "fit").sum())
    if meta.get("n_rows") != n_fit:
        raise SystemExit(f"{path} was fitted on {meta.get('n_rows')} rows but data/model/agg.csv now has {n_fit}. "
                         "Rerun python fit_model.py (it refits out-of-date scenarios), then this script.")
    d = {k: z[k].reshape((-1,) + z[k].shape[2:]) for k in z.files if not k.startswith("_")}
    n = len(d["beta0"])
    pick = rng.choice(n, min(N_DRAWS, n), replace=False)
    return {k: v[pick] for k, v in d.items()}, meta


# ---------------------------------------------------------------- model forecasts
def expected_censored(mean, conc, cap):
    """E[min(D, cap)], D ~ NegBin(mean, conc); mean (S, R), conc (S, 1), cap (R,)."""
    kmax = int(cap.max())
    k = np.arange(kmax + 1)[None, None, :]
    m = np.maximum(mean, 1e-12)[..., None]
    c = conc[..., None]
    logp = gammaln(k + c) - gammaln(c) - gammaln(k + 1) + c * np.log(c / (c + m)) + k * np.log(m / (c + m))
    p = np.exp(logp)
    below = k < cap[None, :, None]
    return (p * k * below).sum(-1) + cap[None, :] * (1 - (p * below).sum(-1))


def season_basis(week):
    """Same sin/cos basis as model.season_basis (1 and 2 cycles a year, middle of the week)."""
    w = pd.to_datetime(pd.Series(week))
    t = 2 * np.pi * ((w + pd.Timedelta(days=3)).dt.day_of_year.to_numpy() - 1) / 365.25
    return np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)])


def beta_rows(draws, rows):
    """Price reaction for each draw x row: by area and period, plus the Saturday offset (D48), or by area only."""
    a = rows.a.to_numpy()
    if "beta_ap" in draws and "sat_factor" in draws:          # D49: Saturday multiplies the (negative) reaction
        return draws["beta_ap"][:, a, rows.p.to_numpy()] * draws["sat_factor"][:, None] ** rows.dt.to_numpy()[None, :]
    if "beta_ap" in draws:
        return draws["beta_ap"][:, a, rows.p.to_numpy()] + draws["beta_sat"][:, None] * rows.dt.to_numpy()[None, :]
    return draws["beta"][:, a]


def sigma_rows(draws, rows):
    """Weekly noise sd for each draw x row: by area and day type (D48), or by area only."""
    a = rows.a.to_numpy()
    sig = draws["sigma"]
    return sig[:, a, rows.dt.to_numpy()] if sig.ndim == 3 else sig[:, a]


def shift_2025(meta):
    s = meta["shift"]
    if isinstance(s, dict):
        return float(s.get("2025", s.get(2025, np.mean(list(s.values())))))
    return float(s or 0.0)


def weekly_noise(draws, rows, shape):
    """Weekly errors (S, R): independent, or carrying over from the cell's previous week when the fit has
    rho_carry (D58), so averages over several weeks get honest, wider ranges."""
    sig = sigma_rows(draws, rows)
    z = rng.normal(0, 1, shape)
    if "rho_carry" not in draws:
        return z * sig
    prev, gap = carry_prev(rows)
    e = np.empty(shape)
    rc = draws["rho_carry"][:, None]
    for i in np.argsort(rows.week.to_numpy(), kind="stable"):    # earlier weeks first
        if prev[i] < 0:
            e[:, i] = z[:, i] * sig[:, i]
        else:
            rk = rc[:, 0] ** gap[i]
            e[:, i] = rk * e[:, prev[i]] + np.sqrt(1 - rk ** 2) * z[:, i] * sig[:, i]
    return e


def carry_prev(rows):
    """Index of the same zone x period x day type's previous row (-1 if none) and the gap in weeks (D58)."""
    r = rows.reset_index(drop=True)
    dt = r.dt.astype(int).astype(str) if "dt" in r else "0"
    key = (r.zone.astype(str) + "|" + r.period.astype(str) + "|" + dt).to_numpy()
    order = np.lexsort((r.week.to_numpy(), key))
    prev, gap = np.full(len(r), -1), np.ones(len(r))
    k, w = key[order], r.week.to_numpy()[order]
    same = k[1:] == k[:-1]
    prev[order[1:][same]] = order[:-1][same]
    gap[order[1:][same]] = np.maximum((w[1:] - w[:-1])[same].astype("timedelta64[D]").astype(float) / 7, 1)
    return prev, gap


def forecast(draws, meta, hold, naive=False):
    """Posterior predictive draws (S, R) of paid share for the held-out rows."""
    S_ = len(draws["beta0"])
    a, p = hold.a.to_numpy(), hold.p.to_numpy()
    dlt = draws["dlt"]                                          # (S, A, Y-1)
    delta = np.concatenate([np.zeros(dlt.shape[:2] + (1,)), dlt], axis=2)
    step_sd = np.diff(delta, axis=2).reshape(S_, -1).std(axis=1)
    d25 = delta[:, :, -1] + rng.normal(0, 1, (S_, len(AREAS))) * step_sd[:, None]
    gamma = np.concatenate([np.zeros((S_, 1)), draws["g"]], axis=1)
    eta = (draws["alpha"][:, a] + gamma[:, p] + d25[:, a]
           + beta_rows(draws, hold) * np.log(hold.rate_usd.to_numpy())[None, :])
    if "uc" in draws:
        eta = eta + draws["sigma_cell"][:, None] * draws["uc"][:, hold.cell.to_numpy()] \
                  + draws["mundlak"][:, None] * hold.cmlr.to_numpy()[None, :]
    if "seas" in draws:                                         # yearly pattern (D46)
        eta = eta + (draws["seas"][:, a, :] * season_basis(hold.week)[None, :, :]).sum(-1)
    lam = np.exp(eta)
    noise = weekly_noise(draws, hold, lam.shape)
    if naive:
        return lam + noise
    S = hold.mean_spaces.to_numpy()
    cap = np.maximum(1, np.round(KAPPA * S)).astype(int)
    occ = np.empty_like(lam)
    for i in range(0, lam.shape[1], 200):                       # chunks keep memory small
        sl = slice(i, i + 200)
        occ[:, sl] = expected_censored(S[sl][None, :] * lam[:, sl], draws["phi_d"][:, None], cap[sl]) / S[sl]
    ratio = (1 - draws["rho"]) * draws["psi_pre"] * np.exp(shift_2025(meta))
    return ratio[:, a] * occ + noise


# ---------------------------------------------------------------- baselines
def baselines(fit, hold):
    last = fit.sort_values("week").groupby(["zone", "period", "dt"]).tail(8)
    persist = last.groupby(["zone", "period", "dt"]).paid_share.mean()
    f24 = fit[fit.year == 2024].copy()
    f24["woy"] = f24.week.dt.isocalendar().week.astype(int)
    seas = f24.groupby(["zone", "period", "dt", "woy"]).paid_share.mean()   # ISO week 1 can occur twice a year
    woy = hold.week.dt.isocalendar().week.astype(int)
    b = pd.DataFrame(index=hold.index)
    b["last 8 weeks"] = [persist.get((z, p, t), np.nan) for z, p, t in zip(hold.zone, hold.period, hold.dt)]
    b["same week 2024"] = [seas.get((z, p, t, w), np.nan) for z, p, t, w in zip(hold.zone, hold.period, hold.dt, woy)]
    b["same week 2024"] = b["same week 2024"].fillna(b["last 8 weeks"])
    return b


# ---------------------------------------------------------------- scoring
def score(obs, point, draws=None):
    r = dict(n=len(obs), mae_pp=100 * np.mean(np.abs(obs - point)), bias_pp=100 * np.mean(point - obs))
    if draws is not None:
        lo, hi = np.percentile(draws, [5, 95], axis=0)
        r.update(coverage90=np.mean((obs >= lo) & (obs <= hi)), width_pp=100 * np.mean(hi - lo))
    return r


def evaluate(hold, preds, base):
    """preds: {method: (S, R) draws}. Returns metrics at week and rate-period level, overall and by area."""
    grp = hold.groupby(["zone", "period", "dt", "effective_date"]).indices
    rows, by_area = [], []
    for level in ["week", "rate period"]:
        if level == "week":
            obs, idx = hold.paid_share.to_numpy(), None
        else:
            keys = list(grp)
            obs = np.array([hold.paid_share.to_numpy()[grp[k]].mean() for k in keys])
            area = np.array([hold.area.to_numpy()[grp[k][0]] for k in keys])
        for m, D in preds.items():
            if level == "rate period":
                D = np.column_stack([D[:, grp[k]].mean(axis=1) for k in keys])
            pt = D.mean(axis=0)
            rows.append(dict(method=m, level=level, **score(obs, pt, D)))
            ar = hold.area.to_numpy() if level == "week" else area
            for A in AREAS:
                s = ar == A
                if s.any():
                    by_area.append(dict(method=m, level=level, area=A, **score(obs[s], pt[s], D[:, s])))
        for m in base.columns:
            b = base[m].to_numpy()
            pt = b if level == "week" else np.array([b[grp[k]].mean() for k in keys])
            rows.append(dict(method=m, level=level, **score(obs, pt)))
            ar = hold.area.to_numpy() if level == "week" else area
            for A in AREAS:
                s = ar == A
                if s.any():
                    by_area.append(dict(method=m, level=level, area=A, **score(obs[s], pt[s])))
    return pd.DataFrame(rows), pd.DataFrame(by_area)


def rate_response(fit, hold, draws):
    """Out-of-sample price response at each 2025 cycle, net of unchanged zone-periods."""
    allw = pd.concat([fit, hold], ignore_index=True)
    allw["lp"] = np.log(allw.paid_share.clip(lower=1e-4))
    out = []
    for c in sorted(hold.effective_date.unique()):
        c = pd.Timestamp(c)
        pre = allw[(allw.week >= c - pd.Timedelta(weeks=8)) & (allw.week < c)]
        post = allw[(allw.week >= c + pd.Timedelta(weeks=2)) & (allw.week < c + pd.Timedelta(weeks=10))
                    & (allw.effective_date == c)]
        if pre.empty or post.empty:
            continue
        pre, post = pre[pre.dt == 0], post[post.dt == 0]                 # weekdays: steadier than single Saturdays
        a = pre.groupby(["area", "zone", "period"]).agg(lp_pre=("lp", "mean"), rate_pre=("rate_usd", "last"))
        b = post.groupby(["area", "zone", "period"]).agg(lp_post=("lp", "mean"), rate_post=("rate_usd", "first"))
        j = a.join(b, how="inner").reset_index()
        j["cycle"] = c.date()
        j["dlog_rate"] = np.log(j.rate_post / j.rate_pre)
        j["obs_change"] = j.lp_post - j.lp_pre
        ctrl = j.loc[j.dlog_rate == 0, "obs_change"]
        j["obs_net"] = j.obs_change - (ctrl.mean() if len(ctrl) else np.nan)
        out.append(j)
    r = pd.concat(out, ignore_index=True)
    P = {"morning": 0, "afternoon": 1, "evening": 2}
    if "beta_ap" in draws:
        bap = draws["beta_ap"].mean(axis=0)
        r["pred_net"] = [bap[AREAS.index(a), P[p]] * d for a, p, d in zip(r.area, r.period, r.dlog_rate)]
    else:
        beta = draws["beta"].mean(axis=0)
        r["pred_net"] = [beta[AREAS.index(a)] * d for a, d in zip(r.area, r.dlog_rate)]
    return r


# ---------------------------------------------------------------- figure
def plot(metrics, hold, preds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    m = metrics[metrics.level == "rate period"].sort_values("mae_pp", ascending=False)
    ax = axes[0]
    colors = [mrp.BLUE if x.startswith("model") else mrp.ORANGE if x.startswith("naive") else "#b4b4b4"
              for x in m.method]
    ax.barh(m.method, m.mae_pp, color=colors, height=0.6)
    for y, (v, cov) in enumerate(zip(m.mae_pp, m.get("coverage90", pd.Series([np.nan] * len(m))))):
        label = f"{v:.1f}" + (f"   ({cov:.0%} in 90% range)" if pd.notna(cov) else "")
        ax.text(v + 0.1, y, label, va="center", fontsize=8, color=mrp.INK)
    ax.set_xlabel("Average miss per rate period (percentage points of paid share)")
    ax.set_title("2025 forecast error, lower is better", loc="left", fontsize=10, color=mrp.INK)
    ax.set_xlim(0, m.mae_pp.max() * 1.7)
    ax = axes[1]
    key = [k for k in preds if k.startswith("model")][0]
    grp = hold.groupby(["zone", "period", "dt", "effective_date"]).indices
    keys = list(grp)
    obs = np.array([hold.paid_share.to_numpy()[grp[k]].mean() for k in keys])
    D = np.column_stack([preds[key][:, grp[k]].mean(axis=1) for k in keys])
    pt, (lo, hi) = D.mean(0), np.percentile(D, [5, 95], axis=0)
    inside = (obs >= lo) & (obs <= hi)
    lim = [0, max(obs.max(), hi.max()) * 1.05]
    ax.plot(lim, lim, color=mrp.INK2, lw=1)
    for ok, col, lab in [(True, mrp.BLUE, "actual inside 90% range"), (False, mrp.ORANGE, "outside")]:
        s = inside == ok
        ax.errorbar(100 * pt[s], 100 * obs[s], xerr=[100 * (pt - lo)[s], 100 * (hi - pt)[s]], fmt="o", ms=4,
                    color=col, ecolor=col, alpha=0.8, lw=1, label=f"{lab} ({s.sum()})")
    ax.set_xlim(0, 100 * lim[1]); ax.set_ylim(0, 100 * lim[1])
    ax.set_xlabel(f"Forecast paid share, % ({key})"); ax.set_ylabel("Actual paid share, %")
    ax.set_title("Each 2025 zone-period-rate period: forecast vs actual", loc="left", fontsize=10, color=mrp.INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    mrp.FIG.mkdir(exist_ok=True)
    fig.savefig(mrp.FIG / "7_eval2025.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="evaluate every saved scenario, not just headline + naive")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fit, hold = load()
    print(f"2025 held-out: {len(hold):,} zone-period-weeks, "
          f"{hold.groupby(['zone', 'period', 'dt', 'effective_date']).ngroups} zone-period-daytype-rate periods")
    names = sorted(p.stem for p in FITS.glob("*.npz")) if a.all else ["headline", "naive"]
    preds, head = {}, None
    for n in names:
        f = FITS / f"{n}.npz"
        if not f.exists():
            print(f"  {f} not found (run fit_model.py), skipped")
            continue
        draws, meta = load_draws(f)
        label = "naive model" if n == "naive" else f"model: {n}"
        preds[label] = forecast(draws, meta, hold, naive=(n == "naive"))
        if n == "headline":
            head = draws
        print(f"  forecast from {n}: {preds[label].shape[0]} draws")
    base = baselines(fit, hold)
    metrics, by_area = evaluate(hold, preds, base)
    metrics.round(4).to_csv(OUT / "metrics.csv", index=False)
    by_area.round(4).to_csv(OUT / "metrics_by_area.csv", index=False)
    pr = hold[["area", "zone", "period", "week", "effective_date", "rate_usd", "paid_share"]].copy()
    for m, D in preds.items():
        pr[f"{m} mean"] = D.mean(0)
        pr[f"{m} lo90"], pr[f"{m} hi90"] = np.percentile(D, [5, 95], axis=0)
    for m in base.columns:
        pr[m] = base[m]
    pr.round({c: 4 for c in pr.select_dtypes("number").columns}).to_csv(OUT / "predictions.csv", index=False)

    show = metrics.copy()
    show["coverage90"] = show.coverage90.map(lambda v: f"{v:.0%}" if pd.notna(v) else "")
    for c in ["mae_pp", "bias_pp", "width_pp"]:
        show[c] = show[c].map(lambda v: f"{v:.1f}" if pd.notna(v) else "")
    print("\nForecast accuracy on 2025 (pp = percentage points of paid share; bias > 0 = forecast too high):")
    for lvl in ["week", "rate period"]:
        print(f"\n  by {lvl}:")
        print(show[show.level == lvl].drop(columns="level").to_string(index=False))
    key = [k for k in preds if k.startswith("model")]
    if key:
        c = by_area[(by_area.method == key[0]) & (by_area.level == "rate period")]
        print(f"\n90% range coverage by area ({key[0]}, rate periods):")
        print(c[["area", "n", "mae_pp", "coverage90", "width_pp"]].round(2).to_string(index=False))
    if head is not None:
        rr = rate_response(fit, hold, head)
        rr.round({c: 4 for c in rr.select_dtypes("number").columns}).to_csv(OUT / "rate_response.csv", index=False)
        ch = rr[rr.dlog_rate != 0].dropna(subset=["obs_net"])
        if len(ch) >= 3:
            slope = np.polyfit(ch.dlog_rate, ch.obs_net, 1)[0]
            agree = np.mean(np.sign(ch.obs_net) == np.sign(ch.pred_net))
            print(f"\n2025 rate changes: {len(ch)} zone-periods changed rate. Net of unchanged ones, the implied "
                  f"elasticity is {slope:+.2f} (model's average for them: "
                  f"{np.mean(ch.pred_net / ch.dlog_rate):+.2f}); direction matches the model in {agree:.0%}.")
            print("  Caveat: SDOT changes rates where occupancy just moved, so part of this is bounce-back, not price.")
    if preds:
        plot(metrics, hold, preds)
        print(f"\nWrote {mrp.FIG / '7_eval2025.png'} and {OUT}/")


if __name__ == "__main__":
    main()
