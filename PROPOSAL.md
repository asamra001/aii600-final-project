# Proposal

## Hypothesis

A demand model that accounts for cars that park without paying and for demand hidden on full blocks sets Seattle's hourly parking rates that keep more blocks 70–85% full than SDOT's current rule, which moves each rate by $0.50 up or down depending on occupancy.

**Quantity forecast:** total occupancy, meaning all parked cars ÷ paid spaces, in percent. It is forecast as a weekly average for each rate zone × time of day (10 zones × morning/afternoon/evening = 30 cells, with weekdays and Saturdays separate), under each legal hourly rate ($1–$8 in $0.50 steps). The window is the 2025 rate cycles (March, August and November 2025). Policies are scored in **space-hours per week outside 70–85%**. A space-hour above 85% counts twice as much as one below 70%.

## Data

- **Source:**
  - SDOT's "Paid Parking Occupancy" datasets on the Seattle Open Data portal (data.seattle.gov), one dataset per year.
  - SDOT's Annual Parking Study hand counts, 2014–2019 (`7jzm-ucez`).
  - A rate history for February 2021–November 2025, transcribed from SDOT annual reports and blog posts and checked against a second SDOT source.
- **Unit of observation:**
  - Raw: one blockface × hour, averaged from 15-minute meter snapshots, 7 am–10 pm.
  - Modelled: one rate zone × time of day × day type × week.
- **Sample size:**
  - Six study areas: Commercial Core, Ballard, Pike-Pine, Capitol Hill, First Hill and Columbia City.
  - 2,226 area-weeks downloaded, which is hundreds of millions of raw rows.
  - About 1,400 blockfaces with hand counts (1,375 matched).
  - 22 law-driven price changes in March 2024, used as a natural experiment.
- **Time span:**
  - 2021–2024 for fitting; 2025 held out (cutoff 2025-01-01).
  - 2018–2019 matched to the hand counts.
  - 2020 excluded.
- **Collection:** occupancy is inferred from pay-station and app transactions. The hand counts are staff walking blocks and counting every parked car.
- **How the measure differs from what the decision needs:** meters only see cars that paid. The decision depends on all parked cars, including cars with disability placards, which park free, and drivers who don't pay. Paid occupancy also cannot exceed the number of spaces, so demand on full blocks is hidden. The model links paid cars to all cars using the 2018–2019 hand counts. There are no counts after 2019, so the share of cars that pay today is an assumption, and sensitivity checks vary it.
- **Republishing:** Seattle's open-data terms allow redistribution. The raw files stay off GitHub only because of their size. `data/README.md` gives the command that downloads them (`python download_data.py`). The aggregated extract and the rate history can ship as a release asset.

## Decision affected by the model

**Who acts:** SDOT's paid-parking program, which resets rates by zone and time of day about three times a year.

**What changes:** instead of a fixed ±$0.50 step, SDOT would set each rate from the forecast.
- Where the answer is clear whatever share of cars really pays, SDOT moves fully to the model's rate, often the legal $1 or $8.
- Where the answer depends on how many cars are really parked, SDOT moves partway and orders a car count. The count then decides whether the rate goes on to $1 or $8.

**Which mistake costs more:** pricing too low. Over-full blocks send drivers circling, which adds traffic, delay and emissions. Pricing too high only leaves some spaces empty and loses some revenue. The loss therefore counts over-full space-hours twice (r = 2), and sensitivity checks vary that ratio from 0.5 to 4.
