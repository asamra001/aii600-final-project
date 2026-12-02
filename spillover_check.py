"""Quick check for spillover: when SDOT raises a zone's rate, do neighbouring paid zones fill up? (D54)

For every rate review c and time period p, and every study zone z (weekdays):
  change in log paid occupancy of z   = weeks 2-10 after c minus the 8 weeks before c
  own price change                    = change in log rate of z at c
  neighbour price change              = average change in log rate of z's neighbours (same period)
Regression with review x period fixed effects (citywide swings):
  d log occ = FE + b_own * d log rate_own + g_near * d log rate_neighbours
Spillover shows up as g_near > 0 (a neighbour's price rise pushes drivers here). Placebo: the same regression with
each zone paired to a FAKE neighbour in another neighbourhood; real spillover should beat the placebo clearly.
90% intervals: bootstrap over zones (each zone's events kept together; only 10 zones, so treat as rough).

Caveats: SDOT changes rates where occupancy just moved, so b_own carries some bounce-back; neighbours share
local demand swings, which can pull g_near either way. Free streets, garages and permit zones are not in the data,
so drivers who move there are invisible. This is a check, not an estimate the model uses.

Outputs: results/spillover/events.csv, results/spillover/summary.csv
Usage (repo root, after prepare_model_data.py):  python spillover_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/model/agg.csv")
OUT = Path("results/spillover")
B = 1999
rng = np.random.default_rng(54)

# Zones that share a boundary. Within-neighbourhood pairs are certain; add cross-neighbourhood pairs you know touch,
# e.g. ("Pike-Pine", "Capitol Hill South"), then rerun.
NEIGHBOURS = [
    ("Ballard Core", "Ballard Edge"),
    ("Capitol Hill North", "Capitol Hill South"),
    ("Commercial Core Financial", "Commercial Core Retail"),
    ("Commercial Core Retail", "Commercial Core Waterfront"),
    ("Commercial Core Financial", "Commercial Core Waterfront"),
]


def fake_pairs(zones):
    """Placebo: each zone gets ONE fake neighbour, the next zone (in name order, wrapping round) that lies in
    another neighbourhood (first word of the zone name differs)."""
    key = lambda z: z.split()[0]
    pairs = []
    for i, a in enumerate(zones):
        for k in range(1, len(zones)):
            b = zones[(i + k) % len(zones)]
            if key(b) != key(a):
                pairs.append((a, b))
                break
    return pairs


def neighbour_map(zones, pairs=None):
    nb = {z: set() for z in zones}
    for a, b in (NEIGHBOURS if pairs is None else pairs):
        if a in nb and b in nb:
            nb[a].add(b)
            if pairs is None:                    # real borders are mutual; a fake neighbour is one-way
                nb[b].add(a)
    return nb


def events(agg, pairs=None):
    """One row per zone x period x review: occupancy change and the price changes around it."""
    w = agg[(agg.get("dt", 0) == 0)].copy() if "dt" in agg else agg.copy()
    w["lp"] = np.log(w.paid_share.clip(lower=1e-4))
    zones = sorted(w.zone.unique())
    nb = neighbour_map(zones, pairs)
    rows = []
    for c in sorted(w.effective_date.dropna().unique()):
        c = pd.Timestamp(c)
        pre = w[(w.week >= c - pd.Timedelta(weeks=8)) & (w.week < c)]
        post = w[(w.week >= c + pd.Timedelta(weeks=2)) & (w.week < c + pd.Timedelta(weeks=10))
                 & (w.effective_date == c)]
        if pre.empty or post.empty:
            continue
        a = pre.groupby(["zone", "period"]).agg(lp_pre=("lp", "mean"), rate_pre=("rate_usd", "last"))
        b = post.groupby(["zone", "period"]).agg(lp_post=("lp", "mean"), rate_post=("rate_usd", "first"))
        j = a.join(b, how="inner").reset_index()
        j["d_occ"] = j.lp_post - j.lp_pre
        j["d_rate"] = np.log(j.rate_post / j.rate_pre)
        dr = j.set_index(["zone", "period"]).d_rate
        for r in j.itertuples(index=False):
            near = [dr.get((n, r.period)) for n in nb[r.zone]]
            near = [v for v in near if v is not None and np.isfinite(v)]
            if not near:
                continue
            rows.append(dict(cycle=c.date(), zone=r.zone, period=r.period, d_occ=r.d_occ, d_rate=r.d_rate,
                             d_rate_near=float(np.mean(near))))
    return pd.DataFrame(rows)


def fit(e):
    fe = pd.get_dummies(e.cycle.astype(str) + "|" + e.period, drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(e)), e.d_rate, e.d_rate_near, fe.to_numpy()])
    coef = np.linalg.lstsq(X, e.d_occ.to_numpy(), rcond=None)[0]
    return coef[1:3]


def boot(e):
    zones = e.zone.unique()
    by = {z: e[e.zone == z] for z in zones}
    out = []
    for _ in range(B):
        pick = rng.choice(zones, len(zones), replace=True)
        try:
            out.append(fit(pd.concat([by[z].assign(zone=f"{z}#{i}") for i, z in enumerate(pick)], ignore_index=True)))
        except np.linalg.LinAlgError:
            continue
    return np.array(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(DATA, parse_dates=["week", "effective_date"])
    e = events(agg)
    if e.empty:
        raise SystemExit("No rate-change events found (is data/model/agg.csv from prepare_model_data.py?)")
    e.to_csv(OUT / "events.csv", index=False)
    est, dr = fit(e), boot(e)
    lo, hi = np.percentile(dr, [5, 95], axis=0)
    zones_all = sorted(agg.zone.unique())
    ep = events(agg, fake_pairs(zones_all))
    pest, pdr = fit(ep), boot(ep)
    plo, phi = np.percentile(pdr, [5, 95], axis=0)
    s = pd.DataFrame([
        dict(effect="own price", estimate=est[0], lo90=lo[0], hi90=hi[0]),
        dict(effect="neighbours' price (spillover)", estimate=est[1], lo90=lo[1], hi90=hi[1]),
        dict(effect="fake neighbours' price (placebo)", estimate=pest[1], lo90=plo[1], hi90=phi[1])])
    s.round(3).to_csv(OUT / "summary.csv", index=False)
    print(f"{len(e)} zone x period x review events ({e.zone.nunique()} zones with a neighbour, {e.cycle.nunique()} "
          f"reviews, weekdays); {int((e.d_rate != 0).sum())} with an own price change, "
          f"{int((e.d_rate_near != 0).sum())} with a neighbour price change.")
    print("Neighbour pairs used: " + "; ".join(f"{a} - {b}" for a, b in NEIGHBOURS))
    print("\nChange in log paid occupancy per unit change in log rate (90% interval, bootstrap over zones):")
    for r in s.itertuples(index=False):
        print(f"  {r.effect:<34} {r.estimate:+.3f}  [{r.lo90:+.3f}, {r.hi90:+.3f}]")
    print(f"\nReading: a 10% rate rise next door changes this zone's paid occupancy by about "
          f"{100 * est[1] * 0.0953:+.1f}% (90%: {100 * lo[1] * 0.0953:+.1f}% to {100 * hi[1] * 0.0953:+.1f}%); "
          f"own 10% rise: {100 * est[0] * 0.0953:+.1f}%.")
    if lo[1] > 0 and est[1] > phi[1]:
        print("Spillover: neighbours fill up when a zone's rate rises, beyond what fake neighbours show.")
    elif hi[1] < 0.1:
        print("No sign of meaningful spillover to neighbouring paid zones (upper end under +1% per 10% rise next door).")
    else:
        print("Inconclusive: the data cannot rule out spillover of a meaningful size.")
    print(f"\nWrote {OUT / 'events.csv'} and {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
