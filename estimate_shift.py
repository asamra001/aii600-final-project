"""Estimate the post-2019 payment shift from SDOT's published occupancy (D38, D39).

The model assumes the share of parked cars that pay is the same after 2019 as in the 2018-19 manual counts
(SHIFT = 0, D37). This script checks that against SDOT's own published occupancy for 2021 and 2024.

For each zone x period x SDOT rate review:
  after  = log( our paid occupancy / SDOT published occupancy )          weekdays, weeks before the review
  before = log( paid cars / counted cars ), 2018-19 cleaned manual-count matches (same zone and period)
  shift  = after - before          0 = same share pays; -0.3 = about 26% fewer pay; +0.3 = about 35% more pay

SDOT's published numbers come from its own model: payment data corrected with manual counts it keeps
collecting (2021 and 2023 annual reports). So this measures how much SDOT's corrections have moved
since 2019. It is not an independent count.

SDOT does not publish the dates behind each review. The main window is 8 to 4 weeks before the rate change
(the February 2021 change used data from about 6 weeks before it). Other windows are reported as checks.

Outputs to figures/:
  5_shift_cells.csv     one row per zone x period x review x window
  5_shift_summary.csv   pooled shift with a 90% bootstrap interval, by review, year and overall
  5_shift_estimate.png  shift per zone-period and review, with the D37/D38 scenario lines

Usage (repo root, after download_data.py --combine):  python estimate_shift.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_raw_plots as mrp

PUBLISHED = Path("data/sdot_published_occupancy.csv")
FIG = mrp.FIG
PERIODS = ["morning", "afternoon", "evening"]
WINDOWS = {"main (8-4 wk before)": (8, 4), "early (6-2 wk)": (6, 2), "late (10-6 wk)": (10, 6)}
MAIN = "main (8-4 wk before)"
WEEKDAYS = {"Mon-Fri": 5, "Mon-Sat": 6}
B = 1000
SCENARIOS = {"headline 0": 0.0, "+0.3": 0.3, "-0.3": -0.3, "-0.5": -0.5}
rng = np.random.default_rng(600)


# ---------------------------------------------------------------- zones
def zone_mapper(zones):
    """Map (area, paidparkingsubarea) to an SDOT rate zone name such as 'Ballard Core'."""
    by_area = {}
    for z, a in zones[["zone", "area"]].drop_duplicates().itertuples(index=False):
        by_area.setdefault(a, []).append(z)

    def f(area, sub):
        cands = by_area.get(area, [])
        if len(cands) == 1:
            return cands[0]
        s = "" if pd.isna(sub) else str(sub).strip()
        for c in cands:
            if s.lower() in (c.lower(), c.lower().replace(area.lower(), "").strip()):
                return c
        for c in cands:  # last resort: the subarea's last word, e.g. "Core" or "North"
            if s and c.lower().endswith(s.lower().split()[-1]):
                return c
        return None
    return f


def add_zone(df, mapper):
    if "paidparkingsubarea" not in df.columns:   # single-zone areas: the portal omits an all-empty column
        df = df.assign(paidparkingsubarea=np.nan)
    keys = df[["area", "paidparkingsubarea"]].drop_duplicates()
    keys["zone"] = [mapper(a, s) for a, s in keys.itertuples(index=False)]
    out = df.merge(keys, on=["area", "paidparkingsubarea"], how="left")
    miss = keys[keys["zone"].isna()]
    if len(miss):
        print("Subareas not matched to a rate zone (dropped):\n" + miss.to_string(index=False))
    return out.dropna(subset=["zone"])


def add_period(df):
    df["period"] = df["hour"].map(mrp.period_of)
    return df.dropna(subset=["period"])


# ---------------------------------------------------------------- before: 2018-19 paid / counted
def before_units(occ1819, mapper, ndays):
    """Block-day sums of paid and counted cars from the cleaned manual-count matches."""
    j, _ = mrp.clean_matches(mrp.load_manual(), occ1819)
    j = add_period(add_zone(j, mapper))
    j = j[j["day"].dt.day_of_week < ndays]
    return (j.groupby(["zone", "period", "elmntkey", "day"])
              .agg(num=("paid_occupancy", "sum"), den=("total_vehicle_count", "sum")).reset_index())


# ---------------------------------------------------------------- after: paid occupancy near each review
def after_units(occ, pub, mapper, lags, ndays):
    """Day sums of paid cars and paid spaces per zone-period, inside each review's window."""
    occ = add_period(add_zone(occ, mapper))
    occ = occ[occ["day"].dt.day_of_week < ndays]
    parts = []
    for review, eff in pub[["review", "effective_date"]].drop_duplicates().itertuples(index=False):
        eff = pd.Timestamp(eff)
        d0, d1 = eff - pd.Timedelta(weeks=lags[0]), eff - pd.Timedelta(weeks=lags[1])
        w = occ[(occ["day"] >= d0) & (occ["day"] < d1)]
        g = (w.groupby(["zone", "period", "day"])
               .agg(num=("paid_occupancy", "sum"), den=("space_count", "sum")).reset_index())
        g["review"] = review
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def boot_log_ratio(u):
    """Point estimate and B bootstrap draws of log(sum num / sum den), resampling units."""
    num, den = u["num"].to_numpy(float), u["den"].to_numpy(float)
    if len(u) == 0 or num.sum() <= 0 or den.sum() <= 0:
        return np.nan, np.full(B, np.nan)
    idx = rng.integers(0, len(u), size=(B, len(u)))
    with np.errstate(divide="ignore"):
        draws = np.log(num[idx].sum(1)) - np.log(den[idx].sum(1))
    return np.log(num.sum() / den.sum()), draws


# ---------------------------------------------------------------- one window x weekday setting
def estimate(occ_after, occ1819, pub, mapper, window, wk):
    ndays = WEEKDAYS[wk]
    pre = before_units(occ1819, mapper, ndays)
    post = after_units(occ_after, pub, mapper, WINDOWS[window], ndays)
    long = pub.melt(id_vars=["review", "effective_date", "zone", "area", "verification"], value_vars=PERIODS,
                    var_name="period", value_name="sdot_pct").dropna(subset=["sdot_pct"])
    pre_cache, rows, draws = {}, [], {}
    for r in long.itertuples(index=False):
        key = (r.zone, r.period)
        if key not in pre_cache:
            pre_cache[key] = boot_log_ratio(pre[(pre.zone == r.zone) & (pre.period == r.period)]) + \
                             (int(((pre.zone == r.zone) & (pre.period == r.period)).sum()),)
        b_pt, b_dr, n_pre = pre_cache[key]
        u = post[(post.review == r.review) & (post.zone == r.zone) & (post.period == r.period)]
        a_pt, a_dr = boot_log_ratio(u)
        log_sdot = np.log(r.sdot_pct / 100)
        rows.append(dict(window=window, weekdays=wk, review=r.review, year=r.review[:4], zone=r.zone, area=r.area,
                         period=r.period, verification=r.verification, sdot_pct=r.sdot_pct,
                         paid_pct=round(100 * np.exp(a_pt), 1) if np.isfinite(a_pt) else np.nan,
                         paid_share_after=round(np.exp(a_pt - log_sdot), 3) if np.isfinite(a_pt) else np.nan,
                         paid_share_before=round(np.exp(b_pt), 3) if np.isfinite(b_pt) else np.nan,
                         shift=a_pt - log_sdot - b_pt, n_days_after=len(u), n_block_days_before=n_pre))
        draws[len(rows) - 1] = a_dr - log_sdot - b_dr
    cells = pd.DataFrame(rows)
    D = np.vstack([draws[i] for i in range(len(rows))])  # cells x B
    return cells, D


def pooled(cells, D, mask, label):
    ok = mask & np.isfinite(cells["shift"].to_numpy())
    if ok.sum() == 0:
        return dict(group=label, n_cells=0)
    d = np.nanmean(D[ok], axis=0)
    return dict(group=label, n_cells=int(ok.sum()), shift=round(float(cells.loc[ok, "shift"].mean()), 3),
                lo90=round(float(np.nanpercentile(d, 5)), 3), hi90=round(float(np.nanpercentile(d, 95)), 3),
                median_cell=round(float(cells.loc[ok, "shift"].median()), 3),
                sd_cells=round(float(cells.loc[ok, "shift"].std()), 3))


def summarise(cells, D):
    out = []
    groups = [("all reviews", np.ones(len(cells), bool)),
              ("2021", (cells.year == "2021").to_numpy()), ("2024", (cells.year == "2024").to_numpy()),
              ("confirmed only (2021)", (cells.verification == "confirmed").to_numpy())]
    groups += [(f"review {r}", (cells.review == r).to_numpy()) for r in sorted(cells.review.unique())]
    groups += [(f"area {a}", (cells.area == a).to_numpy()) for a in mrp.AREAS]
    groups += [(f"period {p}", (cells.period == p).to_numpy()) for p in PERIODS]
    for label, m in groups:
        row = pooled(cells, D, m, label)
        row.update(window=cells.window.iloc[0], weekdays=cells.weekdays.iloc[0])
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- D39 rule, fixed before seeing the result
def d39_decision(summ):
    s = summ.set_index("group")
    allr, y21, y24 = s.loc["all reviews"], s.loc["2021"], s.loc["2024"]
    lines = [f"Pooled shift (main window, Mon-Fri): {allr['shift']:+.2f}  90% interval [{allr.lo90:+.2f}, {allr.hi90:+.2f}]",
             f"  2021: {y21['shift']:+.2f} [{y21.lo90:+.2f}, {y21.hi90:+.2f}]   2024: {y24['shift']:+.2f} [{y24.lo90:+.2f}, {y24.hi90:+.2f}]",
             f"  about {100 * (np.exp(allr['shift']) - 1):+.0f}% change in the share of cars that pay, vs 2018-19"]
    if abs(allr["shift"]) < 0.1 and allr.lo90 > -0.3 and allr.hi90 < 0.3:
        lines.append("D39 outcome: keep headline SHIFT = 0; run the D37/D38 scenarios (+0.3, -0.3, -0.5) as planned.")
    else:
        h = round(allr["shift"] / 0.05) * 0.05
        extra = "" if h - 0.3 <= -0.5 + 1e-9 else ", plus -0.50"
        lines.append(f"D39 outcome: headline SHIFT = {h:+.2f}; sensitivity at {h - 0.3:+.2f} and {h + 0.3:+.2f}{extra}. "
                     f"Keep SHIFT = 0 as a comparison run.")
    if abs(y21["shift"] - y24["shift"]) > 0.2:
        lines.append("D39 note: 2021 and 2024 differ by more than 0.2. Also run the fit with the 2021 value for "
                     "2021-22 and the 2024 value for 2023-25, and report both.")
    return "\n".join(lines)


# ---------------------------------------------------------------- figure
def plot(cells, summ):
    reviews = sorted(cells.review.unique())
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, v in SCENARIOS.items():
        ax.axhline(v, color=mrp.INK2 if v == 0 else "#9a9a9a", lw=1.2 if v == 0 else 1, ls="-" if v == 0 else "--", zorder=1)
        ax.text(len(reviews) - 0.45, v, name, fontsize=8, color=mrp.INK2, va="center")
    s = summ.set_index("group")
    for i, r in enumerate(reviews):
        c = cells[cells.review == r]
        x = i + rng.uniform(-0.18, 0.18, len(c))
        ax.scatter(x, c["shift"], s=22, color=mrp.BLUE, alpha=0.55, lw=0, zorder=2)
        g = s.loc[f"review {r}"]
        ax.errorbar(i + 0.3, g["shift"], yerr=[[g["shift"] - g.lo90], [g.hi90 - g["shift"]]], fmt="o", ms=7,
                    color=mrp.ORANGE, mec="white", mew=2, capsize=0, lw=2, zorder=3)
    ax.set_xticks(range(len(reviews)), [f"{r}\n({'2 sources' if r.startswith('2021') else '1 source'})" for r in reviews])
    ax.set_xlim(-0.5, len(reviews) - 0.1)
    ax.set_ylabel("Shift vs 2018-19 (log scale)\nbelow 0 = fewer cars pay")
    a = s.loc["all reviews"]
    ax.set_title(f"Post-2019 payment shift from SDOT's published occupancy: pooled {a['shift']:+.2f} "
                 f"[{a.lo90:+.2f}, {a.hi90:+.2f}]", loc="left", color=mrp.INK)
    fig.text(0.01, -0.02, "Blue dots: one zone x period each. Orange: review mean with 90% bootstrap interval. "
             "Dashed lines: shift scenarios (D37, D38). Weekdays, 8 to 4 weeks before each rate change.",
             fontsize=8, color=mrp.INK2)
    fig.tight_layout()
    fig.savefig(FIG / "5_shift_estimate.png")
    plt.close(fig)
    print("5_shift_estimate.png")


def main():
    FIG.mkdir(exist_ok=True)
    if not PUBLISHED.exists():
        sys.exit(f"Missing {PUBLISHED}")
    pub = pd.read_csv(PUBLISHED)
    pub = pub[pub["area"].isin(mrp.AREAS)]
    mapper = zone_mapper(pub)
    occ1819 = mrp.load_occupancy([2018, 2019])
    years = sorted({int(r[:4]) for r in pub.review})
    occ_after = mrp.load_occupancy(years)

    all_cells, all_summ = [], []
    for window in WINDOWS:
        for wk in WEEKDAYS:
            cells, D = estimate(occ_after, occ1819, pub, mapper, window, wk)
            summ = summarise(cells, D)
            all_cells.append(cells)
            all_summ.append(summ)
            if window == MAIN and wk == "Mon-Fri":
                main_cells, main_summ = cells, summ
    cells = pd.concat(all_cells, ignore_index=True)
    cells["shift"] = cells["shift"].round(3)
    cells.to_csv(FIG / "5_shift_cells.csv", index=False)
    summ = pd.concat(all_summ, ignore_index=True)
    summ.to_csv(FIG / "5_shift_summary.csv", index=False)

    print("\nMain estimate by group (window 8-4 weeks before, Mon-Fri):")
    print(main_summ[["group", "n_cells", "shift", "lo90", "hi90", "median_cell", "sd_cells"]].to_string(index=False))
    print("\nRobustness (pooled over all reviews):")
    print(summ[summ.group == "all reviews"][["window", "weekdays", "n_cells", "shift", "lo90", "hi90"]].to_string(index=False))
    thin = main_cells[(main_cells.n_days_after < 10) | (main_cells.n_block_days_before < 20)]
    if len(thin):
        print(f"\n{len(thin)} cells have thin data (<10 days after or <20 block-days before); see 5_shift_cells.csv")
    plot(main_cells, main_summ)
    print("\n" + d39_decision(main_summ))


if __name__ == "__main__":
    main()
