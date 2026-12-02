"""Week-1 raw-data plots (checklist item 2).

Reads the files written by download_data.py plus data/rate_history.csv and writes, to figures/:
  1_weekday_profile.png     hourly paid occupancy on a typical weekday, one panel per area
  2_march2024_change.png    weekly occupancy around the March 18, 2024 minimum-rate change
  3_paid_vs_counted.png     paid occupancy vs manually counted cars, 2018-2019
Each figure also gets a CSV of the numbers it plots (the table view).

Usage (from the repo root):  python make_raw_plots.py
Needs: pip install pandas matplotlib
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW = Path("data/raw")
COMBINED = RAW / "combined"
RATES = Path("data/rate_history.csv")
FIG = Path("figures")
AREAS = ["Commercial Core", "Ballard", "Pike-Pine", "Capitol Hill", "First Hill", "Columbia City"]
PERIOD_HOURS = {"morning": range(8, 11), "afternoon": range(11, 17), "evening": range(17, 20)}
CHANGE = pd.Timestamp("2024-03-18")

# Reference palette (dataviz skill, light mode) and recessive inks
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlesize": 11,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def slug(area):
    return area.lower().replace(" ", "_").replace("/", "-")


def load_occupancy(years):
    parts = []
    for area in AREAS:
        for y in years:
            f = COMBINED / f"occupancy_{slug(area)}_{y}.csv.gz"
            if f.exists():
                parts.append(pd.read_csv(f))
    if not parts:
        sys.exit(f"No combined files for {years} in {COMBINED}. Run: python download_data.py --combine")
    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.to_datetime(df["day"])
    df = df[df["space_count"] > 0]
    df["weekday"] = df["day"].dt.day_of_week < 5
    return df


def period_of(hour):
    for p, hrs in PERIOD_HOURS.items():
        if hour in hrs:
            return p
    return None


# ---------------------------------------------------------------- plot 1
def plot_weekday_profile(occ):
    """Area occupancy = paid cars / paid spaces, summed over blocks, per weekday hour; median and IQR across days."""
    d = occ[occ["weekday"] & occ["day"].dt.year.between(2022, 2025) & (occ["hour"] >= 8)]
    by_day = d.groupby(["area", "day", "hour"])[["paid_occupancy", "space_count"]].sum()
    by_day["occ"] = 100 * by_day["paid_occupancy"] / by_day["space_count"]
    prof = by_day.groupby(["area", "hour"])["occ"].describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%"]]
    prof.columns = ["p25", "median", "p75"]
    prof = prof.reset_index()
    prof.to_csv(FIG / "1_weekday_profile.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    ymax = max(110, np.ceil(prof["p75"].max() / 10) * 10)
    for ax, area in zip(axes.flat, AREAS):
        p = prof[prof["area"] == area]
        ax.axhspan(70, 85, color=BAND, zorder=0)
        for h in (11, 17):
            ax.axvline(h, color=GRID, lw=1, zorder=0)
        ax.fill_between(p["hour"], p["p25"], p["p75"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(p["hour"], p["median"], color=BLUE, lw=2)
        ax.set_title(area, loc="left", color=INK)
        ax.set_ylim(0, ymax)
        ax.set_xticks([8, 11, 14, 17, 20], ["8am", "11am", "2pm", "5pm", "8pm"])
    axes[0, 0].text(7.3, 77.5, "target\n70-85%", fontsize=8, color=INK2, va="center")
    for ax in axes[:, 0]:
        ax.set_ylabel("Paid occupancy (%)")
    fig.suptitle("Paid occupancy across a typical weekday, 2022-2025", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.005, "Line: median weekday. Band: middle half of weekdays. Grey stripe: SDOT's 70-85% target. "
             "Paid cars only, so true occupancy is higher.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(FIG / "1_weekday_profile.png")
    plt.close(fig)
    print("1_weekday_profile.png")


# ---------------------------------------------------------------- plot 2
def march_groups():
    """Classify each area x period on 2024-03-18 from the rate history: all zones moved $0.50->$1.00 by law
    ('treated'), all zones unchanged ('unchanged'), or anything else ('other', not plotted)."""
    r = pd.read_csv(RATES, parse_dates=["effective_date"])
    r = r[(r["effective_date"] == CHANGE) & r["occupancy_area"].isin(AREAS) & r["paid"]]
    rows = []
    for (area, per), g in r.groupby(["occupancy_area", "period"]):
        if g["law_min_2024"].all():
            grp = "treated"
        elif (g["change_usd"].fillna(0) == 0).all():
            grp = "unchanged"
        else:
            grp = "other"
        rows.append({"area": area, "period": per, "group": grp,
                     "zones": ", ".join(g["rate_zone"]), "new_rate": ", ".join(f"${x:.2f}" for x in g["rate_usd"])})
    return pd.DataFrame(rows)


def plot_march_2024(occ):
    groups = march_groups()
    groups.to_csv(FIG / "2_march2024_groups.csv", index=False)
    d = occ[occ["weekday"] & occ["day"].between(CHANGE - pd.Timedelta(weeks=10), CHANGE + pd.Timedelta(weeks=10))].copy()
    d["period"] = d["hour"].map(period_of)
    d = d.merge(groups[groups["group"] != "other"], on=["area", "period"])
    if d.empty:
        print("2_march2024_change.png skipped: no treated or unchanged area-periods found")
        return
    d["week"] = d["day"] - pd.to_timedelta(d["day"].dt.day_of_week, unit="D")
    w = d.groupby(["group", "week"])[["paid_occupancy", "space_count"]].sum()
    w["occ"] = 100 * w["paid_occupancy"] / w["space_count"]
    w = w.reset_index()
    # Index each group to its own pre-change mean (= 100): treated mornings and unchanged periods differ in level
    pre = w[w["week"] < CHANGE].groupby("group")["occ"].mean()
    w["index"] = 100 * w["occ"] / w["group"].map(pre)
    w.to_csv(FIG / "2_march2024_change.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axvspan(CHANGE, CHANGE + pd.Timedelta(weeks=2), color=BAND, zorder=0)
    ax.axvline(CHANGE, color=INK2, lw=1, ls="--")
    ax.axhline(100, color=INK2, lw=0.8, zorder=1)
    names = {"treated": "Raised \\$0.50 \u2192 \\$1.00 by law", "unchanged": "Rate unchanged"}
    for grp, color in (("treated", ORANGE), ("unchanged", BLUE)):
        g = w[w["group"] == grp]
        if g.empty:
            continue
        lvl = pre[grp]
        ax.plot(g["week"], g["index"], color=color, lw=2, marker="o", ms=4,
                label=f"{names[grp]} (before: {lvl:.0f}% occupied)")
        ax.text(g["week"].iloc[-1] + pd.Timedelta(days=3), g["index"].iloc[-1], names[grp], color=INK, fontsize=9, va="center")
    lo, hi = w["index"].min(), w["index"].max()
    pad = max(5, (hi - lo) * 0.15)
    ax.set_ylim(lo - pad, hi + pad * 2.2)
    ax.text(CHANGE + pd.Timedelta(days=2), hi + pad * 2.0, "Mar 18: legal minimum \\$0.50 \u2192 \\$1.00\n"
            "first two weeks excluded (shaded)", fontsize=8, color=INK2, va="top")
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.set_ylabel("Paid occupancy, weekdays\n(index: before-change average = 100)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    n_t = (groups["group"] == "treated").sum()
    n_u = (groups["group"] == "unchanged").sum()
    ax.set_title(f"Occupancy around the March 2024 minimum-rate change ({n_t} treated, {n_u} unchanged area-periods)",
                 loc="left", color=INK)
    fig.text(0.01, -0.02, "Study areas only, so this is a first look, not the estimate: the experiment itself uses all "
             "law-driven changes citywide (D32). Groups listed in 2_march2024_groups.csv.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "2_march2024_change.png")
    plt.close(fig)
    print("2_march2024_change.png")


# ---------------------------------------------------------------- plot 3
def load_manual():
    f = RAW / "manual_counts" / "annual_parking_study_2014_2019.csv.gz"
    if not f.exists():
        sys.exit(f"Missing {f}. Run: python download_data.py")
    m = pd.read_csv(f, low_memory=False)
    stamp = pd.to_datetime(m.get("date_time"), errors="coerce")
    if stamp.isna().mean() > 0.5 and "time_stamp" in m:
        stamp = pd.to_datetime(m["time_stamp"], errors="coerce")
    m["day"] = stamp.dt.normalize()
    m["hour"] = stamp.dt.hour
    m["elmntkey"] = pd.to_numeric(m["elmntkey"], errors="coerce")
    for c in ("total_vehicle_count", "parking_spaces"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    return m.dropna(subset=["day", "hour", "elmntkey", "total_vehicle_count"])


PAID_HOURS = range(8, 20)  # 8 am to 8 pm: paid in every study area


def flagged(s):
    """True where a yes/no-style column is set (handles Y/N, 1/0, true/false, free text)."""
    v = s.astype(object).where(s.notna(), "").astype(str).str.strip().str.lower()
    return ~v.isin(["", "nan", "none", "n", "no", "0", "0.0", "false"])


def clean_matches(man, occ):
    """Match manual counts to paid occupancy and drop rows where paying wasn't required.
    Returns the cleaned rows and a step-by-step funnel of how many rows each filter removed."""
    o = occ[occ["day"].dt.year.isin([2018, 2019])]
    j = man.merge(o, left_on=["elmntkey", "day", "hour"], right_on=["sourceelementkey", "day", "hour"])
    funnel = [("matched to paid occupancy", len(j))]
    steps = [
        ("paid hours only (8 am - 8 pm)", lambda d: d["hour"].isin(PAID_HOURS)),
        ("Monday-Saturday (Sunday is free)", lambda d: d["day"].dt.day_of_week < 6),
        ("no construction flag", lambda d: ~flagged(d["construction"]) if "construction" in d else True),
        ("no event/closure flag", lambda d: ~flagged(d["event_closure"]) if "event_closure" in d else True),
        ("space counts agree (within 1)", lambda d: (d["parking_spaces"] - d["space_count"]).abs() <= 1),
        ("at least one space", lambda d: d["parking_spaces"] > 0),
    ]
    for name, keep in steps:
        mask = keep(j)
        j = j[mask] if not isinstance(mask, bool) else j
        funnel.append((name, len(j)))
    return j, pd.DataFrame(funnel, columns=["step", "rows_left"])


def breakdown(j):
    """Paid share and placard share on the SAME rows (those with a placard count), by area and permit-zone block."""
    d = j.dropna(subset=["dp_count"]).copy() if "dp_count" in j else j.iloc[0:0].copy()
    if d.empty:
        return pd.DataFrame()
    d["rpz_block"] = flagged(d["rpz_blocks"]) if "rpz_blocks" in d else False
    g = d.groupby(["area", "rpz_block"]).agg(block_hours=("paid_occupancy", "size"),
                                              counted=("total_vehicle_count", "sum"),
                                              placard=("dp_count", "sum"), paid=("paid_occupancy", "sum"))
    g["paid_share"] = (g["paid"] / g["counted"]).round(3)
    g["placard_share"] = (g["placard"] / g["counted"]).round(3)
    g["paid_per_nonplacard"] = (g["paid"] / (g["counted"] - g["placard"])).round(3)
    g["paid_over_100pct_rows"] = d.assign(o=d["paid_occupancy"] > d["parking_spaces"]).groupby(
        ["area", "rpz_block"])["o"].mean().round(3)
    return g.reset_index()


def plot_paid_vs_counted(occ):
    man = load_manual()
    j, funnel = clean_matches(man, occ)
    funnel.to_csv(FIG / "3_cleaning_steps.csv", index=False)
    print("\nCleaning steps for the manual-count match:\n" + funnel.to_string(index=False))
    if "rpz_blocks" in man:
        print("\nrpz_blocks values seen:", man["rpz_blocks"].value_counts(dropna=False).head(8).to_dict())
    if j.empty:
        print("3_paid_vs_counted.png skipped: no rows left after cleaning (see 3_cleaning_steps.csv)")
        return
    j["counted_pct"] = 100 * j["total_vehicle_count"] / j["parking_spaces"]
    j["paid_pct"] = 100 * j["paid_occupancy"] / j["parking_spaces"]
    cols = ["area", "elmntkey", "day", "hour", "parking_spaces", "space_count", "total_vehicle_count",
            "paid_occupancy", "counted_pct", "paid_pct"] + [c for c in ("dp_count", "rpz_blocks") if c in j]
    j[cols].to_csv(FIG / "3_paid_vs_counted.csv", index=False)
    b = breakdown(j)
    b.to_csv(FIG / "4_paid_share_breakdown.csv", index=False)
    if len(b):
        print("\n4_paid_share_breakdown.csv (rows with a placard count; same rows for every share):\n" + b.to_string(index=False))

    summ = j.groupby("area").agg(block_hours=("paid_pct", "size"), counted=("total_vehicle_count", "sum"),
                                 paid=("paid_occupancy", "sum"))
    summ["paid_share"] = (summ["paid"] / summ["counted"]).round(3)
    summ.to_csv(FIG / "3_paid_share_by_area.csv")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    lim = float(np.nanpercentile(np.r_[j["counted_pct"], j["paid_pct"]], 99)) * 1.05
    for ax, area in zip(axes.flat, AREAS):
        g = j[j["area"] == area]
        ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--", zorder=1)
        if len(g):
            ax.scatter(g["counted_pct"], g["paid_pct"], s=8, color=BLUE, alpha=0.25, lw=0, zorder=2)
            share = summ.loc[area, "paid_share"]
            ax.text(0.04, 0.95, f"paid ÷ counted = {share:.0%}\n{len(g):,} block-hours", transform=ax.transAxes,
                    fontsize=8, color=INK, va="top")
        else:
            ax.text(0.5, 0.5, "no matched counts", transform=ax.transAxes, ha="center", color=INK2)
        ax.set_title(area, loc="left", color=INK)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    for ax in axes[-1, :]:
        ax.set_xlabel("Counted cars (% of spaces)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Paid cars (% of spaces)")
    fig.suptitle("Paid occupancy vs counted cars, cleaned matches (manual counts, 2018-2019)", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.005, "Each dot is one block-hour, paid hours Mon-Sat only, no construction or closures. Dashed line: paid = counted. "
             "Below it: cars that didn't pay. Above it: paid time outlasting the car.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(FIG / "3_paid_vs_counted.png")
    plt.close(fig)
    print("3_paid_vs_counted.png")
    print("\nPaid share by area (cleaned):\n" + summ.to_string())


def main():
    FIG.mkdir(exist_ok=True)
    if not RATES.exists():
        sys.exit(f"Missing {RATES}")
    occ = load_occupancy([2022, 2023, 2024, 2025])
    plot_weekday_profile(occ)
    plot_march_2024(occ)
    plot_paid_vs_counted(load_occupancy([2018, 2019]))
    print(f"\nFigures and their data tables are in {FIG.resolve()}")


if __name__ == "__main__":
    main()
