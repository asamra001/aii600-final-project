"""Download the project's raw data from the Seattle Open Data portal.

Occupancy: 15-minute snapshots aggregated server-side to block x hour, one area-week per
request, saved as one small CSV per area-week so an interrupted run resumes where it stopped.
Manual counts: the full Annual Parking Study (2014-2019), about 168k rows.

Usage (from the repo root):
    pip install requests pandas
    python download_data.py                    # everything (study areas, 2018-2019 and 2021-2025)
    python download_data.py --years 2024       # one year
    python download_data.py --areas Ballard    # one area
    python download_data.py --dry-run          # list the requests without sending them
    python download_data.py --combine          # merge saved weeks into one file per area-year

Optional: set SOCRATA_APP_TOKEN (free from data.seattle.gov) to avoid throttling.
"""
import argparse
import csv
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.seattle.gov/resource/{}.json"
OCCUPANCY_IDS = {  # yearly "Paid Parking Occupancy" datasets (2017 and earlier are zip-only archives)
    2018: "6yaw-2m8q", 2019: "qktt-2bsy",
    2021: "jb6y-98nr", 2022: "bwk6-iycu", 2023: "3uar-q5py", 2024: "snbb-v8b9", 2025: "7c2e-uany",
}
MANUAL_COUNTS_ID = "7jzm-ucez"
STUDY_AREAS = ["Commercial Core", "Ballard", "Pike-Pine", "Capitol Hill", "First Hill", "Columbia City"]  # D22
DEFAULT_YEARS = [2018, 2019, 2021, 2022, 2023, 2024, 2025]  # 2018-19 to match manual counts; 2021-25 main window
FIRST_HOUR, LAST_HOUR = 7, 22  # paid hours run roughly 8 am to 8-10 pm
PAGE = 50000
RETRIES = 4
TIMEOUT = 300


def session():
    s = requests.Session()
    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        s.headers["X-App-Token"] = token
    return s


def get(s, dataset, params):
    """One SoQL request with retries and backoff. Returns a list of row dicts."""
    q = {f"${k}": v for k, v in params.items()}
    for attempt in range(1, RETRIES + 1):
        try:
            r = s.get(BASE.format(dataset), params=q, timeout=TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == RETRIES:
                raise
            wait = 15 * 2 ** (attempt - 1)
            print(f"    retry {attempt}/{RETRIES - 1} in {wait}s ({type(e).__name__}: {e})", flush=True)
            time.sleep(wait)


def get_all(s, dataset, params):
    """Page through results PAGE rows at a time."""
    rows, offset = [], 0
    while True:
        batch = get(s, dataset, {**params, "limit": PAGE, "offset": offset})
        rows.extend(batch)
        if len(batch) < PAGE:
            return rows
        offset += PAGE


def weeks(year):
    """Monday-start weeks clipped to the calendar year, so each request hits one yearly dataset."""
    start, end = date(year, 1, 1), date(year, 12, 31)
    d = start - timedelta(days=start.weekday())
    while d <= end:
        yield max(d, start), min(d + timedelta(days=6), end)
        d += timedelta(days=7)


def slug(area):
    return area.lower().replace(" ", "_").replace("/", "-")


def occupancy_query(area, d0, d1):
    return {
        "select": "sourceelementkey, paidparkingsubarea, date_trunc_ymd(occupancydatetime) as day, "
                  "date_extract_hh(occupancydatetime) as hour, avg(paidoccupancy) as paid_occupancy, "
                  "max(parkingspacecount) as space_count, count(*) as n_snapshots",
        "where": f"paidparkingarea = '{area}' "
                 f"AND occupancydatetime between '{d0}T00:00:00' and '{d1}T23:59:59' "
                 f"AND date_extract_mm(occupancydatetime) in (0, 15, 30, 45) "
                 f"AND date_extract_hh(occupancydatetime) between {FIRST_HOUR} and {LAST_HOUR}",
        "group": "sourceelementkey, paidparkingsubarea, day, hour",
        "order": "sourceelementkey, day, hour",
    }


def log(path, **row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "item", "status", "rows", "seconds", "error"])
        if new:
            w.writeheader()
        w.writerow({"time": datetime.now().isoformat(timespec="seconds"), **row})


def download_occupancy(s, out, areas, years, dry_run, date_from=None, date_to=None):
    jobs = [(a, y, d0, d1) for y in years for a in areas for d0, d1 in weeks(y)
            if (date_from is None or d1 >= date_from) and (date_to is None or d0 <= date_to)]
    todo = [j for j in jobs if not (out / "occupancy" / slug(j[0]) / str(j[1]) / f"{j[2]}.csv.gz").exists()]
    print(f"Occupancy: {len(jobs)} area-weeks, {len(jobs) - len(todo)} already saved, {len(todo)} to fetch")
    if dry_run:
        for a, y, d0, d1 in todo[:5]:
            print(f"  would fetch {a} {d0}..{d1} from {OCCUPANCY_IDS[y]}")
        return
    logf = out / "download_log.csv"
    failures = 0
    for i, (area, year, d0, d1) in enumerate(todo, 1):
        path = out / "occupancy" / slug(area) / str(year) / f"{d0}.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            rows = get_all(s, OCCUPANCY_IDS[year], occupancy_query(area, d0, d1))
            df = pd.DataFrame(rows)
            if len(df):
                df["day"] = df["day"].str[:10]
                df.insert(0, "area", area)
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)  # write-then-rename: a crash never leaves a half file that looks finished
            secs = time.time() - t0
            log(logf, item=f"{area} {d0}", status="ok" if len(df) else "empty", rows=len(df),
                seconds=round(secs, 1), error="")
            print(f"[{i}/{len(todo)}] {area} {d0}: {len(df)} rows in {secs:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001 - log and continue; rerun picks it up
            failures += 1
            log(logf, item=f"{area} {d0}", status="failed", rows=0, seconds=round(time.time() - t0, 1), error=str(e)[:200])
            print(f"[{i}/{len(todo)}] {area} {d0}: FAILED ({e})", flush=True)
    print(f"Occupancy done. {failures} failures" + (" - rerun the script to retry them." if failures else "."))


def download_manual_counts(s, out, dry_run):
    path = out / "manual_counts" / "annual_parking_study_2014_2019.csv.gz"
    if path.exists():
        print("Manual counts: already saved")
        return
    print("Manual counts: fetching all rows (about 168k)")
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = get_all(s, MANUAL_COUNTS_ID, {"order": ":id"})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, compression="gzip")
    print(f"Manual counts: {len(df)} rows saved to {path}")


def read_week(f):
    """A week with no rows is saved as an empty file; return None for those."""
    try:
        df = pd.read_csv(f)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def combine(out):
    base = out / "occupancy"
    empty_weeks = []
    for area_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for year_dir in sorted(p for p in area_dir.iterdir() if p.is_dir()):
            files = sorted(year_dir.glob("*.csv.gz"))
            parts = []
            for f in files:
                df = read_week(f)
                if df is None:
                    empty_weeks.append((area_dir.name, f.name.replace(".csv.gz", "")))
                else:
                    parts.append(df)
            n_empty = len(files) - len(parts)
            if not parts:
                print(f"{area_dir.name} {year_dir.name}: all {len(files)} weeks empty, nothing written")
                continue
            df = pd.concat(parts, ignore_index=True)
            target = out / "combined" / f"occupancy_{area_dir.name}_{year_dir.name}.csv.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False, compression="gzip")
            print(f"{target.name}: {len(parts)} weeks, {len(df):,} block-hours"
                  + (f"  ({n_empty} empty weeks skipped)" if n_empty else ""))
    if empty_weeks:
        report = out / "combined" / "empty_weeks.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(empty_weeks, columns=["area", "week_start"]).to_csv(report, index=False)
        print(f"\n{len(empty_weeks)} empty weeks in total, listed in {report}")


def preflight(s, areas, years):
    """Check each area name exists in each year's file, using one weekday minute (fast)."""
    print("Checking area names in each year's dataset...")
    problems = []
    for y in years:
        # Sample weekday noons (Wednesdays in April); parking is free on Sundays, so a fixed date can come back empty
        first_wed = date(y, 4, 1) + timedelta(days=(2 - date(y, 4, 1).weekday()) % 7)
        found = set()
        for k in range(3):
            d = first_wed + timedelta(days=7 * k)
            rows = get(s, OCCUPANCY_IDS[y], {
                "select": "paidparkingarea", "group": "paidparkingarea", "limit": 1000,
                "where": f"occupancydatetime between '{d}T12:00:00' and '{d}T12:00:59'"})
            found |= {r.get("paidparkingarea") for r in rows}
            if all(a in found for a in areas):
                break
        missing = [a for a in areas if a not in found]
        print(f"  {y}: {len(found)} areas found" + (f"; MISSING {missing}" if missing else "; all study areas present"))
        if missing:
            problems.append((y, missing, sorted(x for x in found if x)))
    if problems:
        for y, missing, found in problems:
            print(f"\n{y} has no {missing}. Names in that file: {found}")
        sys.exit("\nFix the area names (or drop that year with --years) and rerun.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw", help="output folder (default data/raw)")
    ap.add_argument("--areas", nargs="+", default=STUDY_AREAS)
    ap.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS)
    ap.add_argument("--skip-manual", action="store_true", help="skip the manual counts")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--combine", action="store_true", help="only merge saved weeks into area-year files")
    ap.add_argument("--from", dest="date_from", type=date.fromisoformat,
                    help="only weeks ending on or after this date (YYYY-MM-DD)")
    ap.add_argument("--to", dest="date_to", type=date.fromisoformat,
                    help="only weeks starting on or before this date (YYYY-MM-DD)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.combine:
        combine(out)
        return
    bad = [y for y in a.years if y not in OCCUPANCY_IDS]
    if bad:
        sys.exit(f"No queryable occupancy dataset for {bad}. Available: {sorted(OCCUPANCY_IDS)}")
    s = session()
    if not a.dry_run:
        preflight(s, a.areas, a.years)
    if not a.skip_manual:
        download_manual_counts(s, out, a.dry_run)
    download_occupancy(s, out, a.areas, a.years, a.dry_run, a.date_from, a.date_to)


if __name__ == "__main__":
    main()
