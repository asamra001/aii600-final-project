# Data

The files the notebook reads are not committed. Seattle's open-data terms allow redistribution, so they are assets on the public GitHub release tagged `data`.

## Get the files

From the project root, once per clone:

```
gh repo set-default asamra001/aii600-final-project
```

Download (a release stores files without folders, so the two model files go to `data/model/`):

```
gh release download data --dir data/model --pattern "agg.csv" --pattern "calib.csv" --repo asamra001/aii600-final-project
gh release download data --dir data --pattern "rate_history.csv" --repo asamra001/aii600-final-project
```

Needs the GitHub CLI (`gh`), signed in with `gh auth login`. No key or `.env`.

Create the release (done once, after the files are in place):

```
gh release create data data/model/agg.csv data/model/calib.csv data/rate_history.csv --repo asamra001/aii600-final-project --title "Data" --notes "See data/README.md"
```

When a file changes, replace it and update its hash below in the same commit:

```
gh release upload data data/model/agg.csv --repo asamra001/aii600-final-project --clobber
```

## Files and SHA-256

The notebook's Setup cell checks each file against these hashes and prints the correct line for any file that is missing or changed. On Windows, `certutil -hashfile data\model\agg.csv SHA256` gives the same hash.

| SHA-256 and file | Content |
| --- | --- |
| dbe8b159c8e44077acd884b7dbb3dcd4b3330148372c28d1d5afd5033428f84f  `model/agg.csv` | Modelled data: zone × period × day type × week, 2021–2025 (built by `prepare_model_data.py`) |
| 3d083a5efdc44bd9fdd06ea0ee4124e10858709c9efa172554a6067d87251129 `model/calib.csv` | 2018–19 hand counts matched to paid occupancy, by blockface × hour |
| 20ddde70ec826c32c850b30031c9f4222c419055255535979a114dc0a4dc82c5 `rate_history.csv` | Hourly rates by zone, period and rate cycle, February 2021–November 2025 |

## Source and terms

- **Paid occupancy:** SDOT's yearly "Paid Parking Occupancy" datasets on the Seattle Open Data portal (data.seattle.gov). They are built from pay-station and app transactions as 15-minute snapshots, 7 am–10 pm.
- **Hand counts:** SDOT Annual Parking Study, 2014–2019 (`7jzm-ucez`). SDOT staff walked each block and counted every parked car.
- **Rate history:** transcribed from SDOT annual reports and blog posts, with each cycle checked against a second SDOT source.
- **Terms:** Seattle's open-data policy allows redistribution, so the release is allowed. The raw files are left off the release only because of their size (hundreds of millions of rows a year).

## Unit, sample size and time span

- **Unit of observation:**
  - `agg.csv`: one rate zone × time of day (morning 8–11, afternoon 11–5, evening 5–8) × day type (Monday–Friday, Saturday) × week.
  - `calib.csv`: one blockface × hour with a hand count.
- **Sample:** six areas (Commercial Core, Ballard, Pike-Pine, Capitol Hill, First Hill, Columbia City), 10 rate zones × 3 periods × 2 day types. 1,375 of 1,422 hand-counted blockfaces matched. The notebook's summary table gives the row counts.
- **Time span:**
  - 2021–2024 for fitting, with 2025 held out (cutoff 2025-01-01).
  - 2018–2019 for the hand-count match.
  - 2020 is excluded.

## Rebuilding from the source (optional)

The release files can be rebuilt from the portal:

```
pip install requests pandas
python download_data.py            # about 2,226 requests; 6-12 hours, resumable
python download_data.py --combine  # merge the weekly files into one file per area-year
python prepare_model_data.py       # builds data/model/agg.csv and calib.csv
```

Optional: set `SOCRATA_APP_TOKEN` (a free app token from data.seattle.gov) to avoid throttling. `data/raw/download_log.csv` records every request.

| Year | Occupancy dataset ID |
| --- | --- |
| 2018 | `6yaw-2m8q` |
| 2019 | `qktt-2bsy` |
| 2021 | `jb6y-98nr` |
| 2022 | `bwk6-iycu` |
| 2023 | `3uar-q5py` |
| 2024 | `snbb-v8b9` |
| 2025 | `7c2e-uany` |

Occupancy for 2017 and earlier is published only as zip archives that the API can't query.
