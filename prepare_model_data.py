"""Build the tables the model is fitted to (checklist item 4).

Writes to data/model/:
  agg.csv     one row per rate zone x period x day type x week (D7, D36, D48), 2021-2025, with the rate in force
              day type: weekday (Monday-Friday) or Saturday; weekdays need >= 3 days of data, Saturday 1
              split = "fit" for 2021-2024 and "holdout" for 2025 (D28: 2025 is the test year)
  calib.csv   2018-19 manual counts matched to paid occupancy (D33): counted cars N, paid snapshots Y, placards dp
  prep_summary.csv   rows, weeks and mean paid share by area and year (also printed)

Definitions (same as the simulation check, so its results carry over):
  periods         morning 8-11, afternoon 11-17, evening 17-20; Monday to Saturday (Sunday is free)
  paid_share      paid cars / paid spaces, summed over the zone's block-hours in that period and week
  mean_spaces     average paid spaces per block-hour (the model's "typical block")
  rate_usd        the rate in force on the week's Monday; unpaid zone-periods are dropped
  adjustment      the 2 weeks after each rate cycle start are dropped, as in the simulation check
  thin weeks      weeks with fewer than 3 days of data are dropped; missing weeks stay missing (D34)

Usage (repo root, after download_data.py --combine):  python prepare_model_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import make_raw_plots as mrp
from estimate_shift import zone_mapper, add_zone

OUT = Path("data/model")
AREAS = mrp.AREAS
PERIODS = ["morning", "afternoon", "evening"]
YEARS = [2021, 2022, 2023, 2024, 2025]
HOLDOUT_YEAR = 2025
ADJUST_WEEKS = 2
MIN_DAYS = 3


def load_rates():
    r = pd.read_csv(mrp.RATES, parse_dates=["effective_date"])
    r = r[r.occupancy_area.isin(AREAS)].copy()
    r["is_paid"] = r["paid"].astype(str).str.lower().isin(["true", "1", "yes"])
    return r.drop(columns="paid").rename(columns={"rate_zone": "zone", "occupancy_area": "area"})


def weekly(occ_year, mapper):
    """Zone x period x week sums for one area-year of block-hour rows."""
    o = occ_year[occ_year["day"].dt.day_of_week < 6].copy()
    o["dt"] = (o["day"].dt.day_of_week == 5).astype(int)          # D48: 0 = Monday-Friday, 1 = Saturday
    o["period"] = o["hour"].map(mrp.period_of)
    o = add_zone(o.dropna(subset=["period"]), mapper)
    o["week"] = o["day"] - pd.to_timedelta(o["day"].dt.day_of_week, unit="D")
    return o.groupby(["area", "zone", "period", "dt", "week"], as_index=False).agg(
        paid=("paid_occupancy", "sum"), spaces=("space_count", "sum"), block_hours=("space_count", "size"),
        blocks=("sourceelementkey", "nunique"), days=("day", "nunique"))


def attach_rates(g, rates):
    """Rate in force on each week's Monday (paid and unpaid rows both count, so a period that became free stays free)."""
    r = rates[["zone", "period", "effective_date", "is_paid", "rate_usd", "law_min_2024"]].sort_values("effective_date")
    g = g.sort_values("week")
    out = pd.merge_asof(g, r, left_on="week", right_on="effective_date", by=["zone", "period"])
    out["weeks_since_change"] = (out["week"] - out["effective_date"]).dt.days // 7
    n0 = len(out)
    out = out[out["is_paid"].fillna(False).astype(bool) & out["rate_usd"].notna()]
    n1 = len(out)
    out = out[out["weeks_since_change"] >= ADJUST_WEEKS]
    n2 = len(out)
    out = out[out["days"] >= np.where(out["dt"] == 1, 1, MIN_DAYS)]
    print(f"  zone-period-daytype-weeks: {n0:,} -> {n1:,} paid with a known rate -> {n2:,} after adjustment weeks "
          f"-> {len(out):,} with enough days (weekdays >= {MIN_DAYS}, Saturday 1)")
    return out


def build_agg(rates, mapper):
    parts, missing = [], []
    for area in AREAS:
        for y in YEARS:
            f = mrp.COMBINED / f"occupancy_{mrp.slug(area)}_{y}.csv.gz"
            if not f.exists():
                missing.append(f.name)
                continue
            o = pd.read_csv(f, parse_dates=["day"])
            o = o[o["space_count"] > 0]
            parts.append(weekly(o, mapper))
    if missing:
        print(f"  {len(missing)} area-year files missing (skipped): " + ", ".join(missing))
    g = pd.concat(parts, ignore_index=True)
    # a week spanning New Year comes from two files: add its pieces together
    g = g.groupby(["area", "zone", "period", "dt", "week"], as_index=False).agg(
        paid=("paid", "sum"), spaces=("spaces", "sum"), block_hours=("block_hours", "sum"),
        blocks=("blocks", "max"), days=("days", "sum"))
    g = attach_rates(g, rates)
    g["paid_share"] = g["paid"] / g["spaces"]
    g["mean_spaces"] = g["spaces"] / g["block_hours"]
    g["year"] = g["week"].dt.year
    g["split"] = np.where(g["year"] == HOLDOUT_YEAR, "holdout", "fit")
    g["a"] = g["area"].map({a: i for i, a in enumerate(AREAS)})
    g["p"] = g["period"].map({p: i for i, p in enumerate(PERIODS)})
    g["daytype"] = np.where(g["dt"] == 1, "saturday", "weekday")
    cols = ["area", "a", "zone", "period", "p", "daytype", "dt", "week", "year", "split", "rate_usd", "effective_date",
            "weeks_since_change", "law_min_2024", "paid_share", "mean_spaces", "paid", "spaces", "block_hours",
            "blocks", "days"]
    return g[cols].sort_values(["area", "zone", "period", "dt", "week"]).reset_index(drop=True)


def build_calib(mapper):
    occ = mrp.load_occupancy([2018, 2019])
    j, funnel = mrp.clean_matches(mrp.load_manual(), occ)
    print("  manual-count cleaning:\n" + funnel.to_string(index=False))
    j = add_zone(j, mapper)
    c = pd.DataFrame({
        "area": j["area"], "a": j["area"].map({a: i for i, a in enumerate(AREAS)}), "zone": j["zone"],
        "block": j["elmntkey"], "day": j["day"], "hour": j["hour"],
        "N": j["total_vehicle_count"].round().astype(int),
        "Y": (4 * j["paid_occupancy"]).round().astype(int),   # paid cars summed over the hour's 4 snapshots
        "dp": pd.to_numeric(j.get("dp_count"), errors="coerce"),
    })
    return c.dropna(subset=["a"]).astype({"a": int})


def summary(agg, calib):
    s = agg.groupby(["area", "year", "daytype"]).agg(rows=("paid_share", "size"), weeks=("week", "nunique"),
                                         zones=("zone", "nunique"), mean_paid_share=("paid_share", "mean"),
                                         min_rate=("rate_usd", "min"), max_rate=("rate_usd", "max")).round(3)
    c = calib.groupby("area").agg(calib_rows=("N", "size"), counted=("N", "sum"), paid_x4=("Y", "sum"),
                                  placard_rows=("dp", lambda x: int(x.notna().sum())))
    c["paid_share"] = (c.paid_x4 / 4 / c.counted).round(3)
    return s, c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rates = load_rates()
    mapper = zone_mapper(rates[["zone", "area"]])
    print("Building zone x period x week table...")
    agg = build_agg(rates, mapper)
    agg.to_csv(OUT / "agg.csv", index=False)
    print("Building calibration table (2018-19 manual counts)...")
    calib = build_calib(mapper)
    calib.to_csv(OUT / "calib.csv", index=False)
    s, c = summary(agg, calib)
    s.to_csv(OUT / "prep_summary.csv")
    print("\nModel rows by area and year:\n" + s.to_string())
    print("\nCalibration rows by area:\n" + c.to_string())
    print(f"\nFit rows: {(agg.split == 'fit').sum():,}   holdout rows (2025): {(agg.split == 'holdout').sum():,}")
    print(f"Wrote {OUT / 'agg.csv'} and {OUT / 'calib.csv'}")


if __name__ == "__main__":
    main()
