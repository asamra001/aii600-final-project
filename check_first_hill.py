"""Trace where First Hill 2025 rows are lost in prepare_model_data.py. Run from the repo root."""
import pandas as pd

import make_raw_plots as mrp
import prepare_model_data as pm
from estimate_shift import zone_mapper, add_zone

f = mrp.COMBINED / "occupancy_first_hill_2025.csv.gz"
o = pd.read_csv(f, parse_dates=["day"])
print("file rows:", len(o), "| columns:", list(o.columns))
print("day dtype:", o["day"].dtype, "| days:", o["day"].min(), "to", o["day"].max())
print("area values:", o["area"].map(repr).unique()[:5])
o = o[o["space_count"] > 0]
print("rows with spaces > 0:", len(o))
o2 = o[o["day"].dt.day_of_week < 6].copy()
print("Mon-Sat rows:", len(o2))
o2["period"] = o2["hour"].map(mrp.period_of)
o2 = o2.dropna(subset=["period"])
print("rows in a period:", len(o2))
rates = pm.load_rates()
mapper = zone_mapper(rates[["zone", "area"]])
z = add_zone(o2, mapper)
print("rows with a zone:", len(z), "| zones:", z["zone"].unique() if len(z) else "none")
w = pm.weekly(o, mapper)
print("zone-period-weeks:", len(w))
out = pm.attach_rates(w, rates)
print("after rates and filters:", len(out))
print(out[["zone", "period", "week", "rate_usd", "days"]].head() if len(out) else w.head())
