"""March 2024 natural experiment: an independent check of the price elasticity (D16, D29, D32, D43).

On 2024-03-18 a new legal minimum raised every $0.50 zone-period to $1.00 (22 zone-periods citywide,
Uptown excluded). Those increases came from the law, not from how busy the streets were, so comparing them
with zone-periods whose rate did not change gives a clean estimate of how much parking falls when the price doubles.

Outcome: log paid occupancy (paid cars / paid spaces) per zone x period x week, Monday-Saturday.
Window: 13 weeks before (weeks starting 2023-12-18 to 2024-03-11) and 12 weeks after, skipping the 2 adjustment
weeks (weeks starting 2024-04-01 to 2024-06-17). No other rate cycle falls inside it (Oct 15, 2023 and Jul 15, 2024).

Two comparisons (theta = change in log paid occupancy caused by the doubling; elasticity = theta / log 2):
  A  all unchanged     treated vs every zone-period whose rate stayed the same; cell + week effects (main result)
  B  mornings only     treated vs unchanged mornings (only 4), cell + week effects (stricter check)
A within-zone comparison was dropped (D44): 20 of 22 treated cells are mornings, so with period x week effects
it cannot separate the price effect from what happened to mornings in general.
90% intervals: bootstrap over zones (each zone's weeks stay together).

Compared with the fitted model (results/fit/fit_summary.csv): the model's elasticity times log 2, by treated area.

Outputs: figures/6_march2024_event_study.png, results/march2024/{cells.csv, did.csv, event_study.csv}

Needs occupancy for the non-study areas around March 2024 (once, about 420 area-weeks); one line in PowerShell:
  python download_data.py --skip-manual --years 2023 2024 --from 2023-12-01 --to 2024-07-14 --areas "12th Avenue" "15th Avenue E" "Belltown" "Cherry Hill" "Chinatown/ID" "Denny Triangle" "Fremont" "Pioneer Square" "Roosevelt" "South Lake Union" "University District" "Uptown Triangle" "Westlake Ave N"
  python download_data.py --combine
Usage:  python march2024_experiment.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_raw_plots as mrp
import prepare_model_data as pm
from estimate_shift import zone_mapper

LAW_DATE = pd.Timestamp("2024-03-18")
PRE = (pd.Timestamp("2023-12-18"), pd.Timestamp("2024-03-11"))
POST = (pd.Timestamp("2024-04-01"), pd.Timestamp("2024-06-17"))
MIN_WEEKS = 8           # a cell needs at least this many weeks both before and after
B = 499
OUT = Path("results/march2024")
FIT = Path("results/fit/fit_summary.csv")
EXCLUDE_AREAS = {"Uptown"}   # event pricing (D10)
rng = np.random.default_rng(2024)


# ---------------------------------------------------------------- groups and data
def groups(rates):
    """Treated: the law raised $0.50 to $1.00. Control: rate unchanged at the March 2024 cycle."""
    m = rates[(rates.effective_date == LAW_DATE) & rates.is_paid & ~rates.area.isin(EXCLUDE_AREAS)].copy()
    m["group"] = np.where(m.law_min_2024.astype(str).str.lower() == "true", "treated",
                          np.where(m.change_usd == 0, "control", None))
    return m.dropna(subset=["group"])[["area", "zone", "period", "group", "prev_rate_usd", "rate_usd"]]


def weekly_cells(g, rates):
    mapper = zone_mapper(rates[["zone", "area"]])
    parts, missing = [], []
    for area in sorted(g.area.unique()):
        for y in (2023, 2024):
            f = mrp.COMBINED / f"occupancy_{mrp.slug(area)}_{y}.csv.gz"
            if not f.exists():
                missing.append(f.name)
                continue
            o = pd.read_csv(f, parse_dates=["day"])
            o = o[(o["space_count"] > 0) & (o["day"] >= PRE[0]) & (o["day"] <= POST[1] + pd.Timedelta(days=6))]
            if len(o):
                parts.append(pm.weekly(o, mapper))
    if missing:
        print(f"Missing {len(missing)} files (those areas are left out): {', '.join(missing)}")
        print("  Download them with the command in this script's header, then rerun.\n")
    w = pd.concat(parts, ignore_index=True)
    w = w.groupby(["area", "zone", "period", "week"], as_index=False).agg(
        paid=("paid", "sum"), spaces=("spaces", "sum"), days=("days", "sum"))
    w = w.merge(g, on=["area", "zone", "period"], how="inner")
    w["post"] = w.week >= LAW_DATE
    w = w[w.week.between(*PRE) | w.week.between(*POST)]
    w = w[(w.days >= pm.MIN_DAYS) & (w.paid > 0)]
    n = w.groupby(["zone", "period"]).post.agg(pre=lambda s: (~s).sum(), post="sum")
    keep = n[(n.pre >= MIN_WEEKS) & (n.post >= MIN_WEEKS)].index
    dropped = n.index.difference(keep)
    if len(dropped):
        print(f"Left out for too few weeks: {', '.join(f'{z} {p}' for z, p in dropped)}")
    w = w.set_index(["zone", "period"]).loc[keep].reset_index()
    w["y"] = np.log(w.paid / w.spaces)
    w["D"] = ((w.group == "treated") & w.post).astype(float)
    w["cell"] = w.zone + " | " + w.period
    return w


# ---------------------------------------------------------------- regression
def fe_ols(d, fe, extra=None):
    """theta (and extras) from OLS of y on D plus the listed fixed effects (dummies)."""
    X = [d[["D"]] if extra is None else d[extra]]
    for f in fe:
        key = d[f].astype(str) if isinstance(f, str) else d[list(f)].astype(str).agg("|".join, axis=1)
        X.append(pd.get_dummies(key, drop_first=True, dtype=float))
    X = np.column_stack([np.ones(len(d))] + [x.to_numpy(float) for x in X])
    coef = np.linalg.lstsq(X, d.y.to_numpy(), rcond=None)[0]
    k = 1 if extra is None else len(extra)
    return coef[1:1 + k]


SPECS = {
    "A all unchanged": dict(rows=lambda w: w, fe=["cell", "week"]),
    "B mornings only": dict(rows=lambda w: w[w.period == "morning"], fe=["cell", "week"]),
}


def cluster_boot(d, fn):
    zones = d.zone.unique()
    by = {z: d[d.zone == z] for z in zones}
    out = []
    for _ in range(B):
        pick = rng.choice(zones, len(zones), replace=True)
        bd = pd.concat([by[z].assign(zone=f"{z}#{i}", cell=lambda x, i=i: x.cell + f"#{i}")
                        for i, z in enumerate(pick)], ignore_index=True)
        if bd.D.sum() == 0 or (bd.D == 0).all():
            continue
        try:
            out.append(fn(bd))
        except np.linalg.LinAlgError:
            continue
    return np.array(out)


def did(w):
    rows = []
    for name, s in SPECS.items():
        d = s["rows"](w)
        nt, nc = d[d.group == "treated"].cell.nunique(), d[d.group == "control"].cell.nunique()
        if nt == 0 or nc == 0:
            rows.append(dict(spec=name, treated_cells=nt, control_cells=nc))
            continue
        fn = lambda x, fe=s["fe"]: float(fe_ols(x, fe)[0])
        th = fn(d)
        bs = cluster_boot(d, fn)
        lo, hi = np.percentile(bs, [5, 95])
        rows.append(dict(spec=name, treated_cells=nt, control_cells=nc, zones=d.zone.nunique(), theta=th,
                         lo90=lo, hi90=hi, pct_change=100 * (np.exp(th) - 1),
                         elasticity=th / np.log(2), e_lo90=lo / np.log(2), e_hi90=hi / np.log(2)))
    return pd.DataFrame(rows)


def event_study(w):
    """Treated-vs-control gap each week, relative to the last week before the change (spec A)."""
    d = w.copy()
    weeks = sorted(d.week.unique())
    ref = max(x for x in weeks if x < LAW_DATE)
    cols = []
    for wk in weeks:
        if wk == ref:
            continue
        c = f"t_{pd.Timestamp(wk).date()}"
        d[c] = ((d.group == "treated") & (d.week == wk)).astype(float)
        cols.append(c)
    fn = lambda x: fe_ols(x, ["cell", "week"], extra=cols)
    est = fn(d)
    bs = cluster_boot(d, fn)
    lo, hi = np.percentile(bs, [5, 95], axis=0)
    es = pd.DataFrame({"week": [pd.Timestamp(c[2:]) for c in cols], "gap": est, "lo90": lo, "hi90": hi})
    return pd.concat([es, pd.DataFrame({"week": [ref], "gap": [0.0], "lo90": [0.0], "hi90": [0.0]})]
                     ).sort_values("week").reset_index(drop=True)


# ---------------------------------------------------------------- model comparison
def model_prediction(w):
    """What the fitted model predicts for these treated cells: elasticity x log 2. Uses each cell's area and time of
    day when the fit has them (D48); non-study areas get the citywide value for that time of day."""
    if not FIT.exists():
        return None
    f = pd.read_csv(FIT)
    out = []
    t = w[w.group == "treated"][["area", "period", "cell"]].drop_duplicates()
    for scen in ["headline", "no_change", "fewer_pay", "much_fewer_pay", "naive"]:
        s = f[f.scenario == scen]
        if s.empty:
            continue
        b0 = float(s[s.param == "beta0"]["mean"].iloc[0])
        if "period" in s and (s.param == "beta_ap").any():      # by area and time of day (D48)
            bap = s[s.param == "beta_ap"].set_index(["area", "period"])["mean"]
            bp = s[s.param == "beta_period"].set_index("period")["mean"]
            e = np.mean([bap.get((a, p), b0 + bp.get(p, 0.0)) for a, p in zip(t.area, t.period)])
        else:
            b = s[s.param == "beta"].set_index("area")["mean"]
            e = np.mean([b.get(a, b0) for a in t.area])
        out.append(dict(scenario=scen, elasticity=e, theta=e * np.log(2), pct_change=100 * (2 ** e - 1)))
    return pd.DataFrame(out)


def plot(es, res, pred):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axhline(0, color=mrp.INK2, lw=1)
    ax.axvline(LAW_DATE, color=mrp.INK2, lw=1, ls=":")
    ax.fill_between(es.week, es.lo90, es.hi90, color=mrp.BLUE, alpha=0.15, lw=0)
    ax.plot(es.week, es.gap, color=mrp.BLUE, lw=2, marker="o", ms=4)
    a = res.set_index("spec").loc["A all unchanged"]
    ax.hlines(a.theta, POST[0], POST[1] + pd.Timedelta(days=6), color=mrp.ORANGE, lw=2)
    ax.text(POST[1] + pd.Timedelta(days=8), a.theta, f"average after: {a.theta:+.3f}", color=mrp.INK, fontsize=8,
            va="center")
    if pred is not None and (pred.scenario == "headline").any():
        p = float(pred.set_index("scenario").loc["headline", "theta"])
        ax.hlines(p, POST[0], POST[1] + pd.Timedelta(days=6), color=mrp.INK2, lw=1.5, ls="--")
        ax.text(POST[1] + pd.Timedelta(days=8), p, f"model predicts: {p:+.3f}", color=mrp.INK2, fontsize=8,
                va="center")
    ax.text(LAW_DATE, ax.get_ylim()[0], " rate change", color=mrp.INK2, fontsize=8, va="bottom")
    ax.set_ylabel("Treated minus unchanged\n(log paid occupancy, vs last week before)")
    ax.set_title("March 2024 legal minimum: paid occupancy where \\$0.50 became \\$1.00, vs unchanged zone-periods",
                 loc="left", color=mrp.INK, fontsize=10)
    fig.text(0.01, -0.02, "Weekly gap with 90% bootstrap band (resampling zones). Before the line: should hover "
             "near 0 if the groups moved together. Monday-Saturday.", fontsize=8, color=mrp.INK2)
    fig.tight_layout()
    mrp.FIG.mkdir(exist_ok=True)
    fig.savefig(mrp.FIG / "6_march2024_event_study.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(mrp.RATES, parse_dates=["effective_date"])
    r["is_paid"] = r["paid"].astype(str).str.lower().isin(["true", "1", "yes"])
    r = r.drop(columns="paid").rename(columns={"rate_zone": "zone", "occupancy_area": "area"})
    g = groups(r)
    print(f"March 2024 cycle: {(g.group == 'treated').sum()} treated zone-periods, "
          f"{(g.group == 'control').sum()} unchanged (Uptown excluded)")
    w = weekly_cells(g, r)
    cells = w.groupby(["group", "area", "zone", "period"]).agg(
        weeks_pre=("post", lambda s: int((~s).sum())), weeks_post=("post", "sum"),
        rate_before=("prev_rate_usd", "first"), rate_after=("rate_usd", "first")).reset_index()
    pre = w[~w.post].groupby(["zone", "period"]).apply(lambda x: x.paid.sum() / x.spaces.sum(), include_groups=False)
    postv = w[w.post].groupby(["zone", "period"]).apply(lambda x: x.paid.sum() / x.spaces.sum(), include_groups=False)
    cells["paid_occ_pre"] = [round(100 * pre.get((z, p), np.nan), 1) for z, p in zip(cells.zone, cells.period)]
    cells["paid_occ_post"] = [round(100 * postv.get((z, p), np.nan), 1) for z, p in zip(cells.zone, cells.period)]
    cells.to_csv(OUT / "cells.csv", index=False)
    print(f"Cells used: {(cells.group == 'treated').sum()} treated, {(cells.group == 'control').sum()} control, "
          f"{w.zone.nunique()} zones, {len(w):,} zone-period-weeks")
    tr = cells[cells.group == "treated"]
    print(f"Treated cells' paid occupancy: {tr.paid_occ_pre.median():.0f}% before, {tr.paid_occ_post.median():.0f}% "
          f"after (medians; seasonal change included)\n")

    res = did(w)
    res.round(4).to_csv(OUT / "did.csv", index=False)
    show = res.copy()
    for c in ["theta", "lo90", "hi90", "elasticity", "e_lo90", "e_hi90"]:
        show[c] = show[c].map(lambda v: f"{v:+.3f}" if pd.notna(v) else "")
    show["pct_change"] = show["pct_change"].map(lambda v: f"{v:+.1f}%" if pd.notna(v) else "")
    print("Effect of doubling the rate (theta = change in log paid occupancy):")
    print(show.to_string(index=False))

    pred = model_prediction(w)
    if pred is not None:
        pred.round(4).to_csv(OUT / "model_prediction.csv", index=False)
        print("\nWhat the fitted model predicts for the same treated cells:")
        print(pred.round(3).to_string(index=False))
    else:
        print(f"\n({FIT} not found: run fit_model.py to compare with the model)")

    es = event_study(w)
    es.assign(**{c: es[c].round(4) for c in ["gap", "lo90", "hi90"]}).to_csv(OUT / "event_study.csv", index=False)
    pre_es = es[es.week < LAW_DATE]
    outside = int(((pre_es.lo90 > 0) | (pre_es.hi90 < 0)).sum())
    print(f"\nPre-change check: {outside} of {len(pre_es) - 1} weeks before the change have a 90% band that "
          f"excludes 0 (want about 10% or fewer).")
    plot(es, res, pred)
    print(f"Wrote {mrp.FIG / '6_march2024_event_study.png'} and {OUT}/")


if __name__ == "__main__":
    main()
