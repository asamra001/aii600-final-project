"""Four extra checks on the model and the decision (D55). No refit; run after fit_model.py and decide_2025.py.

1 Short vs long run   Own-price effect on weekday log paid occupancy, measured 2-10, 10-18 and 18-26 weeks after each
                      rate change (review x period fixed effects). If the same zone-period's rate changes again before
                      the window ends, that later change enters as its own term, so it does not blur the first.
2 Carry-over          Residuals of the headline fit (actual minus fitted paid share, 2021-2024) correlated with the
                      same cell's residual 1, 2, 4 and 8 weeks later. Positive correlation means busy weeks follow busy
                      weeks, which the model treats as independent, so its intervals are too narrow by about
                      sqrt((1 + rho) / (1 - rho)) for averages over many weeks.
3 Revenue             Expected meter revenue per week in 2025 at our rates (r = 2), the capped rule and SDOT's rates:
                      rate x expected paid share at that rate x paid space-hours (headline draws).
4 Up vs down          Short-run (2-10 week) effect split into rate increases and rate decreases.
Checks 1 and 4 use only the data (no model), so they carry SDOT's bounce-back: rates change where occupancy just
moved. Intervals: bootstrap over zones.

Outputs: results/extra_checks/{long_run.csv, carry_over.csv, revenue.csv, up_down.csv}
Usage (repo root):  python extra_checks.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_2025 as ev
import decide_2025 as dc

OUT = Path("results/extra_checks")
B = 999
rng = np.random.default_rng(55)
WINDOWS = [(2, 10), (10, 18), (18, 26)]


# ---------------------------------------------------------------- events (checks 1 and 4)
def change_events(agg):
    w = agg[agg.dt == 0].copy() if "dt" in agg else agg.copy()
    w["lp"] = np.log(w.paid_share.clip(lower=1e-4))
    # rate history per cell from the data: rate in force and its start date, by week
    cell_rates = (w.sort_values("week").groupby(["zone", "period", "effective_date"], as_index=False)
                  .agg(rate=("rate_usd", "first")))
    rows = []
    for (z, p), g in cell_rates.groupby(["zone", "period"]):
        g = g.sort_values("effective_date").reset_index(drop=True)
        cw = w[(w.zone == z) & (w.period == p)]
        for i in range(1, len(g)):
            c, r_new, r_old = g.effective_date.iloc[i], g.rate.iloc[i], g.rate.iloc[i - 1]
            pre = cw[(cw.week >= c - pd.Timedelta(weeks=8)) & (cw.week < c)]
            if pre.empty:
                continue
            for lo, hi in WINDOWS:
                post = cw[(cw.week >= c + pd.Timedelta(weeks=lo)) & (cw.week < c + pd.Timedelta(weeks=hi))]
                if len(post) < 3:
                    continue
                later = g[(g.effective_date > c) & (g.effective_date < c + pd.Timedelta(weeks=hi))]
                d_next = float(np.log(later.rate.iloc[-1] / r_new)) if len(later) else 0.0
                rows.append(dict(zone=z, period=p, cycle=pd.Timestamp(c).date(), window=f"{lo}-{hi} wk",
                                 d_occ=post.lp.mean() - pre.lp.mean(), d_rate=float(np.log(r_new / r_old)),
                                 d_rate_later=d_next))
    return pd.DataFrame(rows)


def ols(e, cols):
    fe = pd.get_dummies(e.cycle.astype(str) + "|" + e.period, drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(e))] + [e[c].to_numpy() for c in cols] + [fe.to_numpy()])
    return np.linalg.lstsq(X, e.d_occ.to_numpy(), rcond=None)[0][1:1 + len(cols)]


def boot(e, cols):
    zones = e.zone.unique()
    by = {z: e[e.zone == z] for z in zones}
    out = []
    for _ in range(B):
        pick = rng.choice(zones, len(zones), replace=True)
        try:
            out.append(ols(pd.concat([by[z] for z in pick], ignore_index=True), cols))
        except np.linalg.LinAlgError:
            continue
    return np.percentile(np.array(out), [5, 95], axis=0)


def check_long_run(ev_):
    rows = []
    for win in [f"{lo}-{hi} wk" for lo, hi in WINDOWS]:
        e = ev_[ev_.window == win]
        cols = ["d_rate", "d_rate_later"]
        est, (lo, hi) = ols(e, cols), boot(e, cols)
        rows.append(dict(window=win, events=len(e), changed=int((e.d_rate != 0).sum()), effect=est[0],
                         lo90=lo[0], hi90=hi[0]))
    return pd.DataFrame(rows)


def check_up_down(ev_):
    e = ev_[ev_.window == "2-10 wk"].copy()
    e["d_up"] = e.d_rate.clip(lower=0)
    e["d_down"] = e.d_rate.clip(upper=0)
    cols = ["d_up", "d_down", "d_rate_later"]
    est, (lo, hi) = ols(e, cols), boot(e, cols)
    return pd.DataFrame([dict(change="increase", events=int((e.d_rate > 0).sum()), effect=est[0], lo90=lo[0], hi90=hi[0]),
                         dict(change="decrease", events=int((e.d_rate < 0).sum()), effect=est[1], lo90=lo[1], hi90=hi[1])])


# ---------------------------------------------------------------- check 2: carry-over in residuals
def fitted_paid(draws, meta, rows):
    """Posterior-mean fitted paid share for in-sample rows (each row's own year level)."""
    a, p = rows.a.to_numpy(), rows.p.to_numpy()
    S_ = len(draws["beta0"])
    dlt = draws["dlt"]
    delta = np.concatenate([np.zeros(dlt.shape[:2] + (1,)), dlt], axis=2)
    gamma = np.concatenate([np.zeros((S_, 1)), draws["g"]], axis=1)
    eta = draws["alpha"][:, a] + gamma[:, p] + delta[:, a, rows.y_i.to_numpy()] \
        + ev.beta_rows(draws, rows) * np.log(rows.rate_usd.to_numpy())[None, :]
    if "uc" in draws:
        eta = eta + draws["sigma_cell"][:, None] * draws["uc"][:, rows.cell.to_numpy()] \
                  + draws["mundlak"][:, None] * rows.cmlr.to_numpy()[None, :]
    if "seas" in draws:
        eta = eta + (draws["seas"][:, a, :] * ev.season_basis(rows.week)[None, :, :]).sum(-1)
    lam = np.exp(eta)
    S = rows.mean_spaces.to_numpy()
    cap = np.maximum(1, np.round(ev.KAPPA * S)).astype(int)
    occ = np.empty_like(lam)
    for i in range(0, lam.shape[1], 200):
        sl = slice(i, i + 200)
        occ[:, sl] = ev.expected_censored(S[sl][None, :] * lam[:, sl], draws["phi_d"][:, None], cap[sl]) / S[sl]
    shift = meta.get("shift") or 0.0
    if isinstance(shift, dict):
        years = meta.get("years", [])
        sh = np.array([float(shift.get(str(years[i]), shift.get(years[i], 0.0))) for i in rows.y_i])[None, :]
    else:
        sh = float(shift)
    ratio = (1 - draws["rho"]) * draws["psi_pre"]
    return (ratio[:, a] * np.exp(sh) * occ).mean(0)


def check_carry_over(fit, draws, meta):
    keep = rng.choice(len(draws["beta0"]), min(100, len(draws["beta0"])), replace=False)
    d = {k: v[keep] for k, v in draws.items() if k != "_meta"}
    years = sorted(fit.year.unique())
    f = fit.copy()
    f["y_i"] = f.year.map({y: i for i, y in enumerate(years)})
    f["resid"] = f.paid_share.to_numpy() - fitted_paid(d, meta, f)
    rows = []
    for lag in [1, 2, 4, 8]:
        pairs = []
        for _, g in f.sort_values("week").groupby(["zone", "period", "dt"]):
            s = g.set_index("week").resid
            later = s.reindex(s.index + pd.Timedelta(weeks=lag))
            ok = later.notna().to_numpy()
            pairs.append(np.column_stack([s.to_numpy()[ok], later.to_numpy()[ok]]))
        pr = np.vstack(pairs)
        rho = float(np.corrcoef(pr[:, 0], pr[:, 1])[0, 1])
        rows.append(dict(lag_weeks=lag, pairs=len(pr), correlation=rho))
    out = pd.DataFrame(rows)
    r1 = out.correlation.iloc[0]
    out["interval_widen_factor"] = np.where(out.lag_weeks == 1, np.sqrt((1 + r1) / (1 - r1)) if r1 < 1 else np.inf,
                                            np.nan)
    return out, f


# ---------------------------------------------------------------- check 3: revenue
def check_revenue(fit, hold, draws, meta, recs):
    d25 = dc.demand_2025(draws)
    occ = dc.occupancy_grid(draws, hold, d25)                       # true occupancy (S, R, G), weekly swings in
    ratio = ((1 - draws["rho"]) * draws["psi_pre"] * np.exp(ev.shift_2025(meta)))[:, hold.a.to_numpy()]
    paid = occ * ratio[:, :, None]                                 # expected paid share at each grid rate
    units = hold.groupby(["zone", "period", "effective_date"]).indices
    pol = {"ours r=2": "rate ours r=2", "ours capped": "rate ours capped", "SDOT actual": "rate SDOT actual"}
    r = recs.copy()
    r["cycle"] = pd.to_datetime(r.cycle)
    rev = {k: [] for k in pol}
    obs = []
    for (z, p, c), idx in units.items():
        rr = r[(r.zone == z) & (r.period == p) & (r.cycle == pd.Timestamp(c))]
        if rr.empty:
            continue
        w = hold.spaces.to_numpy()[idx]                            # paid space-hours each week
        nweeks = hold.iloc[idx].week.nunique()
        for k, col in pol.items():
            price = float(rr[col].iloc[0])
            g = dc.rate_index(price)
            rev[k].append((price * paid[:, idx, g] * w[None, :]).sum(1) / nweeks)   # $ per week, per draw
        obs.append((hold.rate_usd.to_numpy()[idx] * hold.paid_share.to_numpy()[idx] * w).sum() / nweeks)
    n_cyc = r.cycle.nunique()
    tot = {k: np.sum(v, axis=0) / n_cyc for k, v in rev.items()}
    base = tot["SDOT actual"]
    rows = [dict(policy=k, revenue_per_week=float(v.mean()), lo90=float(np.percentile(v, 5)),
                 hi90=float(np.percentile(v, 95)), vs_sdot_pct=float(100 * np.mean(v / base - 1)))
            for k, v in tot.items()]
    rows.append(dict(policy="SDOT actual, observed", revenue_per_week=float(np.sum(obs) / n_cyc), lo90=np.nan,
                     hi90=np.nan, vs_sdot_pct=np.nan))
    return pd.DataFrame(rows)


def show(df, pct_cols=(), money=False):
    d = df.copy()
    for c in d.select_dtypes("number").columns:
        if c in ("events", "changed", "pairs", "lag_weeks"):
            continue
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"${v:,.0f}" if money and c in ("revenue_per_week", "lo90", "hi90")
                                                        else f"{v:+.3f}" if c not in pct_cols else f"{v:+.1f}%"))
    return d.to_string(index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(ev.DATA / "agg.csv", parse_dates=["week", "effective_date"])
    fit, hold = ev.load()
    draws, meta = ev.load_draws(ev.FITS / "headline.npz")
    draws["_meta"] = meta

    print("1. Short vs long run: effect of a log rate change on log paid occupancy (data only, weekdays)")
    e = change_events(agg)
    lr = check_long_run(e)
    lr.to_csv(OUT / "long_run.csv", index=False)
    print(show(lr))
    print("   Reading: about the same in every window = drivers react quickly and fully; growing more negative ="
          " the long-run reaction is larger than the model's.")

    print("\n2. Carry-over: correlation of the headline fit's residuals with the same cell's residual k weeks later")
    co, _ = check_carry_over(fit, draws, meta)
    co.to_csv(OUT / "carry_over.csv", index=False)
    print(show(co))
    r1 = co.correlation.iloc[0]
    if "rho_carry" in draws:                                   # D58: the model now includes the carry-over
        rc = np.quantile(draws["rho_carry"], [0.05, 0.5, 0.95])
        print(f"   Reading: week-to-week correlation {r1:+.2f} in the raw residuals; the model now includes this "
              f"carry-over ({rc[1]:.2f} [{rc[0]:.2f}, {rc[2]:.2f}]), so its intervals already allow for it.")
    else:
        print(f"   Reading: week-to-week correlation {r1:+.2f}; intervals for multi-week averages are about "
              f"{co.interval_widen_factor.iloc[0]:.1f}x too narrow if left as is (1.0 = fine).")

    print("\n3. Revenue in 2025 (study zones, $ per week, average cycle; model-based)")
    recs = pd.read_csv(dc.OUT / "recommendations.csv")
    rv = check_revenue(fit, hold, draws, meta, recs)
    rv.to_csv(OUT / "revenue.csv", index=False)
    print(show(rv, pct_cols=("vs_sdot_pct",), money=True))

    print("\n4. Increases vs decreases: short-run (2-10 week) effect (data only, weekdays)")
    ud = check_up_down(e)
    ud.to_csv(OUT / "up_down.csv", index=False)
    print(show(ud))
    print("   Reading: similar = the model's symmetric response is fine; different = cuts and rises should be treated"
          " differently in the decision.")
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
