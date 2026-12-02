# Decisions

This file is the history of the project. Append an entry when a choice changes the work: the quantity, the data, the split, the model, the loss, or the action. Leave old entries in place. A later entry can reverse an earlier one. If a result depends on a random draw, record the seed under Why. The split entry records the cutoff date, or the seed and the fraction. The pull request that merges the code names this entry.

Each title ends with its ID in the project's decision log (D1–D63). Entries about the proposal, the presentation and the log itself are left out.

## 2026-11-16: Dataset is Seattle paid parking (D1)

* Decision. Use SDOT's public paid-parking occupancy data (Seattle Open Data).
* Why. It is the only candidate where the action itself, the hourly price, is recorded alongside the outcome.
* Alternative. Citi Bike (overused in class), Chicago mosquito traps (too close to the course example), beach water quality, power outages, NYC EMS.
* Revisit. If the occupancy feed stopped being published or lost its paid-occupancy field.

## 2026-11-16: Question is the rate that keeps 1–2 spaces open (D2)

* Decision. Ask what hourly rate keeps 1–2 spaces open per block (70–85% full) in each zone and time of day, and whether a model-based rule beats SDOT's ±$0.50 step rule.
* Why. The data is built for this question, there are real price experiments, and the decision is concrete.
* Alternative. Enforcement, paid hours and driver guidance as the action; spillover and how often to change prices kept as possible extensions.
* Revisit. If SDOT changed its occupancy goal or stopped setting prices by occupancy.

## 2026-11-16: Target band and loss (D3)

* Decision. Target 70–85% occupancy. The loss is space-hours outside the band; pricing too low (over-full blocks) is treated as the costlier mistake; the cost ratio is swept in sensitivity checks.
* Why. 70–85% is SDOT's own policy goal. The relative cost of over-full versus under-full blocks is a value judgment, so it is varied rather than fixed silently.
* Alternative. A symmetric loss, or revenue as the objective.
* Revisit. If SDOT stated a different target or a cost per over-full space-hour.

## 2026-11-16: Simulation check before real data (D4)

* Decision. Fit the model to a synthetic city with known parameters before fitting the real data.
* Why. Checklist item 3; it also allows an exact comparison of pricing policies, which real data cannot give.
* Alternative. Fit the real data directly.
* Revisit. None planned; every model change since has been re-checked this way.

## 2026-11-16: Generative Bayesian model (D5)

* Decision. Negative-binomial demand with a log-price elasticity, capacity censoring on full blocks, a payment step from parked cars to paid cars, elasticities pooled across areas; fitted with NumPyro (NUTS).
* Why. It separates the price effect from unpaid parking and from demand hidden on full blocks, which a regression on paid occupancy cannot do.
* Alternative. A plain regression of paid occupancy on price.
* Revisit. If the simulation check failed to recover known parameters.

## 2026-11-16: Payment calibration from hand counts (D6)

* Decision. Calibrate the share of parked cars that pay on SDOT's Annual Parking Study hand counts, 2014–2019 (1,375 of 1,422 blocks match); placard share from 2014–2016; allow wider uncertainty after 2019.
* Why. The hand counts are the only public ground truth for how many cars are really parked; the placard field is incomplete after 2016.
* Alternative. Treat paid cars as all cars (the naive model, kept as a baseline).
* Revisit. If newer public hand counts or enforcement counts became available.

## 2026-11-16: Download pipeline (D7)

* Decision. Server-side SoQL queries, 15-minute snapshots, one area-week per request, cached per week (about 2,200 requests).
* Why. A month in one request timed out; one week of snapshots took about 9 seconds.
* Alternative. Bulk monthly downloads.
* Revisit. If the API's limits or the dataset's structure changed.

## 2026-11-16: Area names and single-zone areas (D8)

* Decision. A missing sub-area means a single-zone area; keep a timeline of area names (Chinatown/ID merged 2022, Uptown merged 2024, 15th Ave E added 2023).
* Why. Sub-areas were either 0% or 100% missing by area, except Uptown at 43%.
* Alternative. Drop rows with a missing sub-area.
* Revisit. If SDOT renamed or merged more areas.

## 2026-11-16: Rate history transcribed from SDOT reports (D9)

* Decision. Transcribe the rate history from SDOT annual reports (14 cycles, February 2021–November 2025), with exact dates from SDOT blog posts.
* Why. The occupancy file's rate column is empty after about 2015.
* Alternative. Infer rates from transactions (amount paid ÷ hours bought); planned here, made impossible later (see D31).
* Revisit. If SDOT published a machine-readable rate history.

## 2026-11-16: Exclude Uptown and Ballard Locks (D10)

* Decision. Leave Uptown and Ballard Locks out of the analysis.
* Why. Uptown has event pricing and a 2024 zone merge; Ballard Locks is priced by season, not demand.
* Alternative. Keep them with special handling.
* Revisit. If event days could be flagged reliably in the data.

## 2026-11-16: Sample years 2017–2019 and 2022–2025 (D11)

* Decision. Use 2017–2019 and 2022–2025, with a full rate history.
* Why. More years give more price changes.
* Alternative. A shorter, cleaner window.
* Revisit. Reversed by the next entry (D12): pre-2020 reports list planned, not confirmed, rate changes.

## 2026-11-16: Price response from 2021–2025 only (D12)

* Decision. Estimate the price response on 2021–2025; use 2017–2019 only to calibrate the payment share; exclude 2020. Replaces D11.
* Why. The rate history is reliable only from 2021, and COVID broke 2020 demand.
* Alternative. D11's wider window.
* Revisit. If confirmed pre-2020 rate changes were found.

## 2026-11-16: Candidate rates $0.50–$5.00 (D13)

* Decision. The decision rule chooses among $0.50–$5.00.
* Why. The legal limits before March 2024.
* Alternative. None at the time.
* Revisit. Reversed by the next entry (D14) when the legal limits changed.

## 2026-11-16: Candidate rates $1–$8 in $0.50 steps (D14)

* Decision. Candidate rates are $1–$8 in $0.50 steps from March 2024 ($0.50–$5 before). Replaces D13.
* Why. The 2024 city budget raised the legal minimum to $1 and the maximum to $8 (Seattle Municipal Code 11.16.121).
* Alternative. D13's old range.
* Revisit. If the legal limits change again.

## 2026-11-16: Regression discontinuity at SDOT's 85% trigger (D15)

* Decision. Use a regression discontinuity at the occupancy where SDOT raises prices as the main method.
* Why. Price changes just above and below the trigger would compare like with like.
* Alternative. The March 2024 natural experiment.
* Revisit. Reversed by the next entry (D16): SDOT's trigger occupancy is model-based and not public.

## 2026-11-16: March 2024 legal-minimum change as the price experiment (D16)

* Decision. Use the March 2024 legal-minimum change ($0.50 → $1.00) as the main independent price-response check, with an event study against same-cycle unchanged areas. Replaces D15.
* Why. Those increases were set by law, not by demand; normal changes track demand (65 increases vs 8 decreases in 2023).
* Alternative. Regression discontinuity (D15).
* Revisit. If another law-driven price change happened.

## 2026-11-16: Three ways to evaluate policies (D17)

* Decision. Evaluate policies directly where they agree with SDOT's choice, model-based where they differ, and exactly in a simulated city.
* Why. Only the rate SDOT actually set is ever observed, so occupancy at any other rate has to be modelled or simulated.
* Alternative. Model-based scoring only.
* Revisit. If SDOT ran randomized prices.

## 2026-11-16: Scoring units and baselines (D18)

* Decision. Score policies in space-hours outside 70–85%. Baselines: keep rates unchanged, SDOT's step rule, the model's point forecast, the naive model (paid cars = all cars), perfect foresight.
* Why. The baselines show what the uncertainty handling and the unpaid-parking correction are each worth.
* Alternative. A dollar score (a cost per space-hour would have to come from outside the data).
* Revisit. If a defensible cost per space-hour became available.

## 2026-11-16: Raw data stays off GitHub (D19)

* Decision. Raw files are not committed; data/README.md gives the download command; the aggregated extract and the rate CSV ship as a release asset.
* Why. The open-data policy allows redistribution, but the raw files are hundreds of millions of rows a year.
* Alternative. Commit the raw files.
* Revisit. If the course required the raw files in the repository.

## 2026-11-24: Six study areas (D22)

* Decision. Study Commercial Core, Ballard (Core + Edge), Pike-Pine, Capitol Hill (North + South), First Hill and Columbia City: 10 rate zones × 3 times of day.
* Why. They test both measurement problems (full blocks downtown, placard parking in First Hill), mix demand types, and include a built-in control (Capitol Hill North).
* Alternative. A downtown-only set (one demand type, little censoring) or a neighborhood-only set (noisier, no downtown).
* Revisit. If more areas were needed for precision.

## 2026-11-24: Cost ratio r = 2 (D23)

* Decision. Headline cost ratio r = 2: an over-full space-hour counts twice an under-full one. r = 1 reported alongside; sweep 0.5–4 and a break-even ratio per area.
* Why. Over-full blocks cause circling. r = 1 mirrors SDOT's symmetric ±$0.50 rule, so the comparison with the city can't be called tilted.
* Alternative. Compute r from outside cost estimates, or infer it from SDOT's past choices.
* Revisit. If SDOT stated its own trade-off.

## 2026-11-24: Stretch extension on how often to change prices (D24)

* Decision. Test 2, 3 or 4 price changes a year in the simulated city, started only once the main analysis works.
* Why. It reuses the model and simulated city and needs no new data.
* Alternative. A spillover extension (rejected then; manual counts end in 2019). A quick spillover check was later added instead (D54).
* Revisit. Not started; the main analysis took priority.

## 2026-11-24: Payment share split in two (D26)

* Decision. Model the paying share as placard share (from complete 2014–2016 counts) × the paying rate of other cars (2014–2019).
* Why. Placard data is complete only through 2016, and areas like First Hill differ mainly in placard parking.
* Alternative. One combined paying share.
* Revisit. If placard counts after 2016 became available.

## 2026-11-24: Post-2019 payment change through a prior (D27)

* Decision. Let the paying share drift after 2019 through a prior (0.3 on the logit scale), varied in sensitivity checks.
* Why. No counts after 2019, so the change cannot be measured directly.
* Alternative. Assume no change.
* Revisit. Reversed by D37: in simulation tests, estimating the change biased the elasticity.

## 2026-11-24: Held-out split (D28)

* Decision. Hold out the 2025 rate cycles (March, August, November); never use them for fitting or tuning. Cutoff date: **2025-01-01**. The fit uses 2021–2024; all of calendar 2025 is held out (applied in D41).
* Why. The decision is about a later time, so a later time is held out; the most recent cycles are the most relevant test and come after the March 2024 experiment.
* Alternative. A random fraction of weeks (would leak seasons and neighbouring weeks into the fit).
* Revisit. When 2026 data arrives: refit through 2025 and hold out 2026.

## 2026-11-24: Fallback for the March 2024 experiment (D29)

* Decision. If the six study areas have too few law-driven price changes, borrow other areas' changes for the experiment; the decision analysis stays on the six.
* Why. It keeps the main estimate precise without changing the study areas.
* Alternative. Keep the experiment on the six areas only.
* Revisit. Triggered in D32.

## 2026-11-24: The simulated city is only as realistic as the model (D30)

* Decision. State as a limitation that the main evidence comes from a simulated city, so it is only as realistic as the fitted model behind it.
* Why. It follows from making the simulated city the main evidence (D17).
* Alternative. Leave it for a reader to find.
* Revisit. If real randomized prices became available.

## 2026-11-24: Rate history checked against a second source (D31)

* Decision. Verify each cycle's rates against a second SDOT source (blog posts, rate-change pages, the June 2021 handout, the 2025 report), with a third source for conflicts; each row records its verification status. Replaces D9's transaction check.
* Why. The public transactions file holds only a rolling recent window, so the planned check is impossible. All study-area cells ended confirmed or resolved.
* Alternative. Trust a single source.
* Revisit. If an archived transactions file with amounts appeared.

## 2026-11-24: March 2024 experiment uses all 22 law-driven changes (D32)

* Decision. The D29 fallback is triggered: the experiment uses all 22 law-driven changes (7 in the study areas, 15 elsewhere; Uptown excluded per D10). Forecasting, decisions and evaluation stay on the six areas.
* Why. 7 changes are too few for a precise estimate. Nearly all are mornings, so busy periods still rely on the regular cycles.
* Alternative. The 7 study-area changes only.
* Revisit. None.

## 2026-11-24: Payment calibration window narrowed to 2018–2019 (D33)

* Decision. Estimate the non-placard paying rate from 2018–2019 hand counts matched to paid occupancy; placard share still from 2014–2016. Download covers the study areas for 2018–2019 and 2021–2025.
* Why. Occupancy for 2017 and earlier is published only as zip archives the API can't query. Narrows D26's window for the paying rate.
* Alternative. Parse the archives for 2014–2017.
* Revisit. If more calibration years were needed for precision.

## 2026-11-25: Missing weeks left missing (D34)

* Decision. Do not fill missing weeks. Real gaps: May 23–June 5, 2022 and April 3–16, 2023, in all six areas. January 1 entries are holiday or Sunday-only weeks, not gaps.
* Why. Download: 2,226 area-weeks, 0 failures, 39 empty (35 expected). The model works week by week, so absent weeks drop out; filling them would invent data.
* Alternative. Interpolate.
* Revisit. None.

## 2026-11-25: Negative-binomial payment step, ratio may exceed 1 (D35)

* Decision. Replace the Binomial step (paid ≤ parked) with a negative binomial whose mean is θ·N, θ = (1 − placard share) × paid-to-parked ratio, where the ratio may exceed 1; estimated per area.
* Why. In the cleaned 2018–2019 matches (8,948 rows), Ballard paid for 102% of non-placard cars and exceeded spaces in 12.6% of hours, so paid time outlasts cars. First Hill: 43% placards and only 36% of the rest paid.
* Alternative. Keep the Binomial, which cannot fit paid > parked.
* Revisit. If a cause for First Hill's low paying share were found.

## 2026-11-25: Zone-level model with a typical-block capacity (D36)

* Decision. Fit per rate zone × time of day × week, with the capacity limit computed for a typical block (expected filled share of a censored negative binomial); capacity factor κ fixed at 1.25 from the counts.
* Why. The block-hour model took 25+ minutes on a small test city without converging; the zone version fits in about 7 minutes and recovered all 6 true elasticities.
* Alternative. The block-hour model in Plan v2.
* Revisit. If block-level decisions were needed.

## 2026-11-25: Post-2019 payment change is an assumption (D37)

* Decision. Treat the post-2019 change in the paying share as an assumption, not an estimate: headline no change; sensitivity runs at −0.3 and +0.3 (log scale). Replaces D27.
* Why. Simulation tests: estimating the change roughly doubled the elasticity, because the data cannot separate a payment change from price sensitivity. Assuming 0 when the truth was +0.2 gave only a small bias.
* Alternative. Estimate it (D27).
* Revisit. Headline value updated by D40 after checking against SDOT's published occupancy.

## 2026-11-25: Add a −0.5 payment scenario (D38)

* Decision. Add a −0.5 scenario (about 40% fewer cars pay than in 2018–19) to the sensitivity runs: 0, +0.3, −0.3, −0.5.
* Why. Pilot simulation: the model fails mainly when fewer cars pay than assumed (true −0.50: 1 of 6 covered; true −0.69: 0 of 6).
* Alternative. Stop at −0.3.
* Revisit. None.

## 2026-11-25: Check the payment change against SDOT's published occupancy (D39)

* Decision. Compare paid occupancy with SDOT's published occupancy (June 2021; March, July, October 2024), 10 zones × 3 periods. Rule fixed before seeing the result: if the pooled change is within ±0.1 with its interval within ±0.3, keep 0; otherwise use the estimate (rounded to 0.05) as the headline, with ±0.3 sensitivity and a 0 comparison; if 2021 and 2024 differ by more than 0.2, also fit a split.
* Why. SDOT's numbers come from its own model corrected with counts it keeps, so they are an anchor, not an independent count. Synthetic test recovered a planted −0.20 exactly. Bootstrap seed 600 (estimate_shift.py).
* Alternative. Keep 0 without checking.
* Revisit. Applied in D40.

## 2026-11-28: Headline payment change −0.15 (D40)

* Decision. Headline −0.15 (about 14% fewer cars pay than in 2018–19). Scenarios: 0, +0.15, −0.45, −0.5, a split (−0.01 for 2021–22, −0.22 for 2023–25), and per-area values.
* Why. Pooled change −0.17 (120 cells), steady across all window and weekday checks (−0.15 to −0.18); 2021 −0.01, 2024 −0.22. Zones disagree a lot (cell sd 0.4; Commercial Core +0.23, Ballard −0.49, Columbia City −0.52), so a zone-level interval is roughly [−0.35, 0].
* Alternative. Keep 0 as the headline (D37).
* Revisit. A hand count of who pays in the count-first zones would replace the assumption.

## 2026-11-28: Model table rules (D41)

* Decision. Monday–Saturday; morning 8–11, afternoon 11–5, evening 5–8; paid share = paid cars ÷ paid spaces per zone × period × week; rate in force on the week's Monday; drop the 2 weeks after each rate change and weeks with under 3 days of data. The fit uses 2021–2024; calendar 2025 is the held-out year (applies D28, cutoff 2025-01-01). Calibration uses every cleaned 2018–19 match.
* Why. Same definitions as the simulation check, so its results carry over. Sunday parking is free.
* Alternative. Split the 2025 rate cycles across the fit and the test.
* Revisit. None.

## 2026-11-28: Reverse causation (D42)

* Decision. Give each zone × period its own demand level plus a Mundlak term (its average log rate), so the elasticity comes from rate changes within each zone-period over time; let the simulator set prices with SDOT's ±$0.50 rule from simulated occupancy.
* Why. SDOT raises prices where it is busy, which the old model read as weak or even positive elasticity. Three rule-driven test cities: old model 3 of 18 ranges contained the truth, 9 of 18 with the wrong sign; new model 14 of 18, no wrong signs.
* Alternative. Pooled levels across zones.
* Revisit. None.

## 2026-11-29: March 2024 check design (D43)

* Decision. 22 law-driven $0.50 → $1.00 zone-periods vs the 22 unchanged at that cycle; outcome log paid occupancy, 13 weeks before and 12 after (2 adjustment weeks skipped). Three comparisons: all unchanged; unchanged mornings only; same zone's unchanged periods. Zone bootstrap 90% intervals, weekly event study for pre-trends.
* Why. Prices set by law, not busyness, give an independent check on the model's elasticity. Synthetic test recovered a planted −0.104. Bootstrap seed 2024 (march2024_experiment.py).
* Alternative. The model's own estimate only.
* Revisit. None.

## 2026-11-29: March 2024 result (D44)

* Decision. Comparison A (vs all unchanged) is the main result, B (unchanged mornings only) the stricter check; the within-zone comparison C is dropped.
* Why. A: −7.1% paid cars when the rate doubled (elasticity −0.11, 90% −0.26 to +0.01); B: −0.18. C gave +0.03 because 20 of 22 treated cells are mornings, so a period × week effect absorbs the price effect. Pre-change weeks: 2 of 12 outside 90% bands.
* Alternative. Report all three.
* Revisit. None.

## 2026-11-29: 2025 forecast test (D45)

* Decision. Each fit forecasts every 2025 zone × period × week (2025 level = 2024 level + a random step), scored by average miss and 90% coverage by week and by rate period, against the naive model, "last 8 weeks of 2024" and "same week of 2024"; plus the price response at the 2025 rate changes.
* Why. Rate-period averages are what a pricing decision uses. Synthetic test: 90% coverage by week, 85% by rate period. Seed 2025 (evaluate_2025.py).
* Alternative. Score single weeks only.
* Revisit. None.

## 2026-11-29: Yearly seasons per area (D46)

* Decision. Add 2 sine/cosine pairs over the week of year per area (prior sd 0.15); rerun all fits.
* Why. Without seasons the model only tied simple forecasts, and in a rule-driven seasonal test city the elasticity was far too strong (mean error −0.41) because SDOT raises prices after busy seasons; with the term, error +0.03.
* Alternative. No seasons.
* Revisit. None.

## 2026-11-29: Decision rule on the 2025 cycles (D47)

* Decision. Apply the rule to the 2025 cycles per zone × period from the 2021–2024 fit; occupancy draws include each week's swing; loss weighted by paid space-hours; partial value of information for the price response and the paying share by binning draws into 10 groups. Real-data policy comparisons are model-based and supporting; the simulated city is the main evidence.
* Why. Without weekly swings, predicted loss understated realized loss about 2.6× in a test city; with them they agree. Scoring with the model that chose the rates favours that rule by construction. 400 posterior draws; draw subsample seed 47, weekly-swing seed 0 (decide_2025.py).
* Alternative. Plug in the posterior mean (the point-forecast baseline).
* Revisit. None.

## 2026-11-29: Price reaction by time of day, Saturdays split (D48)

* Decision. β by area + citywide period offset + a smaller area × period deviation, plus a Saturday factor; Saturdays split from weekdays (levels, weekly noise by day type). Still one rate per zone × period for Monday–Saturday.
* Why. Rates are set separately for each time of day, and commuters, shoppers and diners may react differently. Test city: 15 of 18 values inside 90% ranges, mean error +0.01.
* Alternative. One reaction per area.
* Revisit. None.

## 2026-11-29: Price reaction can only be negative (D49)

* Decision. β = −exp(log size), with the size pooled on the log scale; Saturdays multiply it. Fits are refitted automatically when model.py changes.
* Why. D48 gave two mornings slightly positive values, and the rule then priced half-empty mornings at $8; March 2024 shows mornings do react. Test city: 14 of 18 inside 90% ranges.
* Alternative. Allow positive values.
* Revisit. None.

## 2026-11-29: Capped rule as a policy (D50)

* Decision. Add a version of the rule that moves at most $1 up or down per cycle, following its own path from the rate in force before 2025.
* Why. With a weak price response the uncapped rule sends most choices to $1 or $8, which SDOT would not do in one step. Test city: capped −8% vs SDOT, uncapped −11%.
* Alternative. Uncapped only.
* Revisit. None.

## 2026-11-30: Split recommendation, safe vs count first (D51)

* Decision. "Safe" where no scenario points the opposite way from the current rate; "count first" where some raise and others lower. For count-first slots, report a cautious rate that minimizes the worst-case extra loss across scenarios (minimax regret).
* Why. The per-area payment run reversed about half the latest recommendations. Knowing the price response exactly is worth 0.1%; payment uncertainty is worth up to about 20%.
* Alternative. One recommendation from the headline fit.
* Revisit. Action updated in D63.

## 2026-11-30: Simulated-city policy test (D52)

* Decision. Six cities where SDOT's ±$0.50 rule sets 2021–2025 rates from simulated occupancy (zone levels, weekly swings, seasons, time-of-day reactions); fit on 2021–2024; every policy chooses 2025 rates; each scored on the true demand (r = 2).
* Why. Rule −19% vs SDOT's rule (better in 6 of 6), capped −13%, point forecast −14%, naive model +91%, perfect information −39%. City seeds 101–106; each city's fits use its own seed (policy_sim.py).
* Alternative. Real-data model-based scoring only.
* Revisit. Rerun with the carry-over model (D58) if time allows.

## 2026-11-30: Price-driven non-payment scenarios (D53)

* Decision. Two decision scenarios where the paying share falls with price (elasticity −0.025 and −0.05); occupancy at the rate charged stays as fitted; included in the safe/count-first split.
* Why. Paid data cannot separate drivers leaving from drivers not paying. Result: 16–17% of rates change, extra loss 0.07–0.15% (14–18% and 0.03–0.1% after D58).
* Alternative. Estimate it from SFpark or older counts.
* Revisit. If the effect in a city with transaction and sensor data were large.

## 2026-11-30: Spillover check (D54)

* Decision. Regress a zone's change in weekday log paid occupancy on its own and its neighbours' log rate change, with review × period effects and a zone bootstrap; placebo with a fake neighbour.
* Why. Tests whether price rises push drivers next door without a refit. Result: own −0.16 (−0.36 to −0.06), neighbour +0.10 (−0.04 to +0.33), placebo −0.05; inconclusive. Bootstrap seed 54 (spillover_check.py).
* Alternative. Add neighbour prices to the model now.
* Revisit. A clear neighbour effect would justify adding neighbour prices to the model.

## 2026-11-30: Four extra checks (D55)

* Decision. Short vs long run, week-to-week carry-over of the residuals, 2025 meter revenue, and price rises vs cuts.
* Why. Results: about the same effect at 2–10, 10–18 and 18–26 weeks; residual correlation +0.63; revenue −22% at the rule's rates; rises −0.17 vs cuts −0.03 (35 cuts). Bootstrap seed 55 (extra_checks.py).
* Alternative. None.
* Revisit. Led to D56 and D57.

## 2026-11-30: Weaker-cuts scenarios (D56)

* Decision. A price below the rate in force moves occupancy 0.5× or 0.25× as much as fitted; rises keep the full reaction; included in the safe/count-first split.
* Why. Rises −0.17 vs cuts −0.03 (D55), from only 35 cuts. Result: gain over SDOT 7–18% instead of 18% (7–16% after D58); recommendations barely change.
* Alternative. Fit separate up/down slopes (35 cuts are too few).
* Revisit. When more price cuts are observed.

## 2026-11-30: One refit with week-to-week carry-over (D57)

* Decision. Refit the headline model once with AR(1) errors within each zone × period × day type; if the citywide elasticity moves by less than 0.02, keep the old fits and widen the intervals; otherwise refit all scenarios.
* Why. Residual correlation +0.63 (D55) means intervals about 2× too narrow and a possible pull toward zero. MCMC seed 0.
* Alternative. Refit everything at once, or only widen the intervals.
* Revisit. Applied in D58.

## 2026-11-30: Carry-over is the default error model (D58)

* Decision. AR(1) carry-over in the errors of the full and naive models (model.py CARRY = True); refit every scenario; 2025 forecasts draw carried-over weekly errors.
* Why. Carry-over 0.68 (0.67 to 0.69); citywide elasticity −0.12 → −0.15 (−0.18 to −0.13), intervals 2.1× wider; mornings and First Hill no longer look unresponsive; closer to the March 2024 check. MCMC seed 0 (fit_model.py --seed 0), 2 chains × 500 warm-up + 500 kept draws per fit.
* Alternative. Keep the old fits and report −0.15 as a correction.
* Revisit. If carry-over clearly differed by area or period.

## 2026-12-01: Staged plans scored as policies (D60)

* Decision. Score "safe + SDOT" (model's rate where safe, SDOT's elsewhere until counted) and "safe + cautious" (cautious rate on count-first slots) on 2025 and in every scenario.
* Why. Counting is feasible, but the plan should not depend on it. Result: safe + cautious −12% vs SDOT, worst case +3.4%; safe + SDOT −9%, +3.2%; every rate −16%, +8.5%.
* Alternative. The capped rule everywhere, or the best-guess rate everywhere.
* Revisit. Led to D63.

## 2026-12-01: Paying-share thresholds for count-first blocks (D62)

* Decision. For each count-first zone-period of the latest review, sweep the share of parked cars that pay from 10% to 100% and report the shares at which the best rate reaches $8, rises, falls, or reaches $1.
* Why. It turns "count first" into a rule SDOT can apply to a count. At the assumed share the sweep reproduces the headline rate. Uses the decision's draws (seeds as in D47).
* Alternative. Refit at each share (far slower, little gain).
* Revisit. If counted shares fall near a threshold, refit with the counted share.

## 2026-12-01: The action (D63)

* Decision. Use the model's rate where every scenario agrees; move the count-first blocks partway now, to the cautious rate; then count who pays and settle those with the thresholds (D62). Replaces waiting with SDOT's rate on those blocks (D60).
* Why. The cautious plan gains about a third more than waiting (−12% vs −9% on 2025) with almost the same worst case (+3.4% vs +3.2%). All plans are slightly worse than SDOT if far fewer drivers pay.
* Alternative. Wait for a count (safe + SDOT), or move every rate fully now (−16%, worst case +8.5%).
* Revisit. A count of who pays in the count-first zones, or new hand counts showing a different paying share.
