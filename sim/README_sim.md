# Simulation check (checklist item 3)

Fits the parking model to simulated cities where the true parameters are known, and measures whether the model recovers them.

## Files

| File | What it does |
| --- | --- |
| `simcity.py` | Builds a fake city from the six study areas and the real rate history (`data/rate_history.csv`). Truth is generated block by block, then aggregated to zone × period × week, exactly like the real data (D36). |
| `model.py` | The parking model (zone-level, with the capacity limit and payment correction) and the naive comparison model, in NumPyro. The post-2019 payment shift is set by `SHIFT` (D37). |
| `sim_check.py` | Runs many cities, saves results after each one, and prints coverage and bias tables. |

## Run

```
pip install numpyro jax pandas
python sim_check.py --sims 50 --workers 4
python sim_check.py --summary
```

- `--workers`: cities fitted at once. Each worker uses about one CPU core and roughly 1 GB of memory; use about half your cores.
- One city takes about 10 minutes per worker on a typical laptop core: 50 cities with 4 workers is roughly 2 hours.
- Results go to `results/sim_check.csv` after every city. If the run stops, rerun the same command and it continues.
- `--assumed-shift 0.3` reruns the check with a different assumed post-2019 shift (D37 sensitivity).

## Reading the summary

- **Coverage of 90% intervals:** should be near 90% for the placard share and paid-to-true ratio. For elasticities it will be lower, because each city's true post-2019 shift differs from the assumed 0 and the intervals don't include that uncertainty (D37).
- **Elasticity by gap between true and assumed shift:** shows how quickly accuracy degrades as the assumption gets worse. Near-zero gaps should show coverage near 90%.
- **Mean error, full vs naive:** the naive model (no capacity limit, no payment correction) should be biased toward zero; the full model should be much closer.

First pilot city (true shift +0.21, assumed 0): full-model elasticity error about −0.06, naive about +0.23.

## Price-setting test (D42)

SDOT raises prices where parking is busy, so busy places have high prices. To test whether the model is fooled by this:

```
python sim_check.py --sims 3 --rate-rule sdot --cell-sd 0.3 --ar-sd 0.05 --true-shift-sd 0 --variant zone  --out results/endo_zone.csv
python sim_check.py --sims 3 --rate-rule sdot --cell-sd 0.3 --ar-sd 0.05 --true-shift-sd 0 --variant cells --out results/endo_cells.csv
```

- `--rate-rule sdot`: at each real cycle date, the rate moves by SDOT's rule from the simulated occupancy 8-4 weeks before.
- `--cell-sd`: zone x period demand levels; `--ar-sd`: slow weekly demand swings (AR(1), rho 0.95).
- `--variant zone`: the earlier model; `cells`: zone x period levels + Mundlak term (default from D42).

Results (3 cities, about 15 minutes each on 1 core):

| Model | Area ranges containing truth | Mean error | Wrong-signed areas |
| --- | --- | --- | --- |
| Earlier (zone levels) | 3 / 18 | +0.31 | 9 / 18 |
| New (zone x period + Mundlak) | 14 / 18 | -0.13 | 0 / 18 |

The remaining overshoot comes from demand swings that SDOT reacts to and that then fade on their own.
