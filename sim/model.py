"""The parking model (Plan v2, section 3, as revised in D36) and a naive comparison model, in NumPyro.

Unit: rate zone x period x week (D7). For a typical block in the zone (S spaces, capacity C = round(kappa S)):
  demand per space   lambda = exp(alpha_a + u_(zone,p) + m * mean_lograte_(zone,p) + gamma_p + delta_(a,y) + beta_a log(rate))
                     zone x period levels u plus the Mundlak term m (D42); CELL_EFFECTS = False gives the old u_zone
                     + area yearly pattern sum_k s_(a,k) f_k(week of year), 2 sine/cosine pairs (D46; SEASONS)
                     beta_(a,p) by time of day + a Saturday offset; cells and weekly noise split by day type (D48)
                     beta_(a,p) = -exp(log size), Saturday size x sat_factor (D49: never positive)
  block demand       D ~ NegBin(S lambda, phi_D)
  occupancy share    f = E[min(D, C)] / S          computed exactly on a grid: censoring on full blocks
  paid share         y ~ Normal(theta_post_a f, sigma_a)
  theta_post = (1 - rho_a) psi_a exp(shift_year), shift fixed from SDOT's published occupancy (D26, D35, D37, D39, D40; psi may exceed 1)
Manual counts (block level, 2018-19): paid Y ~ NegBin(4 (1 - rho_a) psi_a N, phi_Y), placards ~ Binomial(N, rho_a).
Elasticities are pooled: beta_a = beta0 + tau z_a.

Naive model: y ~ Normal(lambda, sigma_a): paid share taken as true occupancy, no capacity limit.

Errors carry over from week to week (D58; CARRY): within each zone x period x day-type cell, in week order,
  e_t | e_prev ~ Normal(rho_c^k e_prev, sigma sqrt(1 - rho_c^(2k)))   k = weeks since the cell's previous row,
so sigma is still the typical size of one week's error. Both models use it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import gammaln
from numpyro.infer import MCMC, NUTS, init_to_median

SHIFT = -0.15      # D40 (D39 outcome): post-2019 shift in the paid-to-true ratio (log scale); 0 = unchanged.
                   #   Fixed, not estimated inside the model: paid data alone cannot separate it from elasticity.
                   #   A float applies everywhere; {year: shift} varies by year; {area: shift} varies by area.
# D37, D38, D40: scenarios the real fit is rerun under. Negative = fewer drivers pay than in 2018-19.
SHIFT_SCENARIOS = {
    "headline": -0.15,                                   # pooled SDOT check, rounded (D40)
    "no_change": 0.0,                                    # D37 assumption, kept as a comparison run
    "more_pay": 0.15, "fewer_pay": -0.45,                # headline +/- 0.3 (D39)
    "much_fewer_pay": -0.5,                              # D38
    "split_periods": {2021: -0.01, 2022: -0.01, 2023: -0.22, 2024: -0.22, 2025: -0.22},  # D39 note: 2021 vs 2024
    # "per_area": filled by fit_model.py from figures/5_shift_summary.csv (optional; run with --scenarios per_area)
}
KAPPA = 1.25       # capacity per marked space; fixed from the manual counts (D36)
NEGATIVE_BETAS = True  # D49: price can only lower demand; sizes pooled on the log scale
PERIOD_BETAS = True  # D48: price reaction differs by morning / afternoon / evening (and a Saturday offset)
SEASONS = True       # D46: each area gets a smooth yearly pattern (2 sine/cosine pairs over the week of year)
CARRY = True         # D58: week-to-week carry-over in the errors (AR(1) within each cell); False = independent weeks
CELL_EFFECTS = True  # D42: each zone x period gets its own demand level, plus the Mundlak term (its average log rate),
                     # so the elasticity comes from rate changes over time within the same zone-period.
                     # False = the earlier version (one level per zone), kept for comparison.


def nb_logpmf(k, mean, conc):
    mean = jnp.maximum(mean, 1e-12)
    return (gammaln(k + conc) - gammaln(conc) - gammaln(k + 1)
            + conc * jnp.log(conc / (conc + mean)) + k * jnp.log(mean / (conc + mean)))


def expected_censored(mean, conc, cap, n_grid):
    """E[min(D, cap)] for D ~ NegBin(mean, conc), one row per observation."""
    pmf = jnp.exp(nb_logpmf(n_grid[None, :], mean[:, None], conc))
    below = n_grid[None, :] < cap[:, None]
    return (pmf * n_grid[None, :] * below).sum(1) + cap * (1 - (pmf * below).sum(1))


def demand(d, A, Z, Y, C=0):
    if PERIOD_BETAS and NEGATIVE_BETAS:
        # D49: price reaction is -exp(size); sizes pooled on the log scale (toward the typical size, not toward 0).
        # log size = citywide + area + time of day (sum to 0) + smaller area x period deviation; Saturdays multiply it.
        mu = numpyro.sample("log_size", dist.Normal(np.log(0.2), 0.7))
        tau = numpyro.sample("tau", dist.HalfNormal(0.5))
        z = numpyro.sample("z", dist.Normal(0, 1).expand([A]))
        lp_raw = numpyro.sample("lp_raw", dist.Normal(0, 0.5).expand([3]))
        lp = lp_raw - lp_raw.mean()
        tau_ap = numpyro.sample("tau_ap", dist.HalfNormal(0.3))
        z_ap = numpyro.sample("z_ap", dist.Normal(0, 1).expand([A, 3]))
        log_ap = mu + (tau * z)[:, None] + lp[None, :] + tau_ap * z_ap
        beta_ap = numpyro.deterministic("beta_ap", -jnp.exp(log_ap))
        beta0 = numpyro.deterministic("beta0", beta_ap.mean())                  # citywide average (reporting)
        numpyro.deterministic("beta", beta_ap.mean(1))                          # area average over periods
        numpyro.deterministic("beta_period", beta_ap.mean(0) - beta0)           # citywide shift by period
        log_sat = numpyro.sample("log_sat", dist.Normal(0, 0.3))
        numpyro.deterministic("sat_factor", jnp.exp(log_sat))                  # Saturday size / weekday size
        b_row = -jnp.exp(log_ap[d["a"], d["p"]] + log_sat * d["dt"])
    elif PERIOD_BETAS:
        # D48 version: additive time-of-day offsets around a normal area value (can turn positive).
        beta0 = numpyro.sample("beta0", dist.Normal(-0.3, 0.5))
        tau = numpyro.sample("tau", dist.HalfNormal(0.3))
        z = numpyro.sample("z", dist.Normal(0, 1).expand([A]))
        bp_raw = numpyro.sample("bp_raw", dist.Normal(0, 0.2).expand([3]))
        bp = numpyro.deterministic("beta_period", bp_raw - bp_raw.mean())
        tau_ap = numpyro.sample("tau_ap", dist.HalfNormal(0.1))
        z_ap = numpyro.sample("z_ap", dist.Normal(0, 1).expand([A, 3]))
        beta_ap = numpyro.deterministic("beta_ap", (beta0 + tau * z)[:, None] + bp[None, :] + tau_ap * z_ap)
        numpyro.deterministic("beta", beta_ap.mean(1))
        b_sat = numpyro.sample("beta_sat", dist.Normal(0, 0.2))
        b_row = beta_ap[d["a"], d["p"]] + b_sat * d["dt"]
    else:
        beta0 = numpyro.sample("beta0", dist.Normal(-0.3, 0.5))
        tau = numpyro.sample("tau", dist.HalfNormal(0.3))
        z = numpyro.sample("z", dist.Normal(0, 1).expand([A]))
        beta = numpyro.deterministic("beta", beta0 + tau * z)
        b_row = beta[d["a"]]
    alpha = numpyro.sample("alpha", dist.Normal(-0.5, 1.0).expand([A]))
    g = numpyro.sample("g", dist.Normal(0, 1).expand([2]))
    gamma = jnp.concatenate([jnp.zeros(1), g])
    dlt = numpyro.sample("dlt", dist.Normal(0, 0.5).expand([A, Y - 1]))
    delta = jnp.concatenate([jnp.zeros((A, 1)), dlt], axis=1)
    base = alpha[d["a"]] + gamma[d["p"]] + delta[d["a"], d["y_i"]] + b_row * d["log_rate"]
    if SEASONS:
        # area x 4 coefficients on sin/cos of 1 and 2 cycles a year; prior allows about +/-30% swings (D46)
        seas = numpyro.sample("seas", dist.Normal(0, 0.15).expand([A, 4]))
        base = base + (seas[d["a"]] * d["season"]).sum(-1)
    if CELL_EFFECTS:
        # zone x period level, centred on what its average rate predicts (Mundlak): the level soaks up why
        # SDOT priced that zone-period high or low, leaving beta to within-cell changes over time (D42)
        sc = numpyro.sample("sigma_cell", dist.HalfNormal(0.5))
        uc = numpyro.sample("uc", dist.Normal(0, 1).expand([C]))
        mund = numpyro.sample("mundlak", dist.Normal(0, 1))
        return jnp.exp(base + sc * uc[d["cell"]] + mund * d["cell_mean_lr"])
    sz = numpyro.sample("sigma_zone", dist.HalfNormal(0.5))
    uz = numpyro.sample("uz", dist.Normal(0, 1).expand([Z]))
    return jnp.exp(base + sz * uz[d["zone"]])


def calibration(d, A):
    phi_y = numpyro.sample("phi_y", dist.Gamma(2.0, 0.1))
    rho = numpyro.sample("rho", dist.Beta(2.0, 4.0).expand([A]))
    log_psi = numpyro.sample("log_psi", dist.Normal(np.log(0.7), 0.7).expand([A]))
    psi = numpyro.deterministic("psi_pre", jnp.exp(log_psi))
    c = d["calib"]
    numpyro.sample("y_cal", dist.NegativeBinomial2(4 * (1 - rho[c["a"]]) * psi[c["a"]] * c["N"] + 1e-6, phi_y),
                   obs=c["Y"])
    with numpyro.handlers.mask(mask=c["dp_ok"]):
        numpyro.sample("dp", dist.Binomial(c["N"], rho[c["a"]]), obs=c["dp"])
    return rho, psi


def likelihood(d, mean, A):
    """Paid share around its mean: independent weeks, or with carry-over from the cell's previous week (D58)."""
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.2).expand([A, 2]))   # weekly noise: weekdays, Saturdays (D48)
    s = sigma[d["a"], d["dt"]]
    if not CARRY:
        numpyro.sample("y", dist.Normal(mean, s), obs=d["paid_share"])
        return
    rho_c = numpyro.sample("rho_carry", dist.Uniform(0.0, 0.98))
    resid = d["paid_share"] - mean
    has = d["prev"] >= 0
    rk = rho_c ** d["gap"]
    cond_mean = jnp.where(has, rk * resid[jnp.maximum(d["prev"], 0)], 0.0)
    cond_sd = jnp.where(has, s * jnp.sqrt(1 - rk ** 2), s)
    numpyro.sample("y", dist.Normal(mean + cond_mean, cond_sd), obs=d["paid_share"])


def carry_arrays(agg):
    """D58: for each row, the index of the same cell's previous row (-1 if none) and the gap in weeks."""
    dt = agg.dt.values.astype(int) if "dt" in agg else np.zeros(len(agg), dtype=int)
    key = (agg.zone.astype(str) + "|" + agg.p.astype(str) + "|" + pd.Series(dt, index=agg.index).astype(str)).values
    order = np.lexsort((agg.week.values, key))
    prev = np.full(len(agg), -1)
    gap = np.ones(len(agg))
    k, w = key[order], agg.week.values[order]
    same = k[1:] == k[:-1]
    prev[order[1:][same]] = order[:-1][same]
    weeks = (w[1:] - w[:-1]).astype("timedelta64[D]").astype(float) / 7
    gap[order[1:][same]] = np.maximum(weeks[same], 1)
    return prev, gap


def full_model(d, A, Z, Y, cap_max, C=0):
    lam = demand(d, A, Z, Y, C)
    rho, psi = calibration(d, A)
    base = (1 - rho) * psi
    numpyro.deterministic("theta_post", base * jnp.exp(d["shift_mean"]))
    phi_d = numpyro.sample("phi_d", dist.Gamma(2.0, 0.2))
    S = d["mean_spaces"]
    occ_share = expected_censored(S * lam, phi_d, d["cap"], jnp.arange(cap_max + 1)) / S
    likelihood(d, base[d["a"]] * jnp.exp(d["shift"]) * occ_share, A)


def naive_model(d, A, Z, Y, cap_max, C=0):
    lam = demand(d, A, Z, Y, C)
    likelihood(d, lam, A)


def shift_rows(agg, years, areas):
    """SHIFT for every row, and its mean (for theta_post). SHIFT may be a float, {year: v} or {area: v}."""
    if isinstance(SHIFT, dict) and all(isinstance(k, str) for k in SHIFT):
        vals = np.array([float(SHIFT[a]) for a in areas])
        return vals[agg.a.values], float(vals.mean())
    if isinstance(SHIFT, dict):
        vals = np.array([float(SHIFT[int(y)]) for y in years])
        return vals[agg.y_i.values], float(vals.mean())
    return np.full(len(agg), float(SHIFT)), float(SHIFT)


def season_basis(week):
    """sin/cos of 1 and 2 cycles a year at the middle of each week (D46). Columns: s1, c1, s2, c2."""
    w = pd.to_datetime(pd.Series(week))
    t = 2 * np.pi * ((w + pd.Timedelta(days=3)).dt.day_of_year.to_numpy() - 1) / 365.25
    return np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)])


def to_arrays(agg, calib, areas, years):
    zones = {z: i for i, z in enumerate(sorted(agg.zone.unique()))}
    cap = np.maximum(1, np.round(KAPPA * agg.mean_spaces.values)).astype(int)
    d = {"a": jnp.asarray(agg.a.values), "zone": jnp.asarray(agg.zone.map(zones).values),
         "p": jnp.asarray(agg.p.values), "y_i": jnp.asarray(agg.y_i.values),
         "log_rate": jnp.asarray(np.log(agg.rate_usd.values)), "mean_spaces": jnp.asarray(agg.mean_spaces.values),
         "cap": jnp.asarray(cap), "paid_share": jnp.asarray(agg.paid_share.values)}
    d["calib"] = {"a": jnp.asarray(calib.a.values), "N": jnp.asarray(calib.N.values, dtype=jnp.float32),
                  "Y": jnp.asarray(calib.Y.values, dtype=jnp.float32),
                  "dp": jnp.asarray(np.nan_to_num(calib.dp.values)), "dp_ok": jnp.asarray(~np.isnan(calib.dp.values))}
    d["season"] = jnp.asarray(season_basis(agg.week))
    rows, mean = shift_rows(agg, years, areas)
    d["shift"] = jnp.asarray(rows)
    d["shift_mean"] = mean
    dt = agg.dt.values.astype(int) if "dt" in agg else np.zeros(len(agg), dtype=int)   # 0 weekday, 1 Saturday
    d["dt"] = jnp.asarray(dt)
    cell_keys = list(zip(agg.zone, agg.p, dt))
    cells = {c: i for i, c in enumerate(sorted(set(cell_keys)))}
    cell = np.array([cells[c] for c in cell_keys])
    lr = np.log(agg.rate_usd.values)
    cell_mean = pd.Series(lr).groupby(cell).transform("mean").to_numpy()
    d["cell"] = jnp.asarray(cell)
    d["cell_mean_lr"] = jnp.asarray(cell_mean - lr.mean())
    prev, gap = carry_arrays(agg.reset_index(drop=True))
    d["prev"], d["gap"] = jnp.asarray(prev), jnp.asarray(gap)
    dims = dict(A=len(areas), Z=len(zones), Y=len(years), cap_max=int(cap.max()), C=len(cells))
    return d, dims


def fit(model, agg, calib, areas, years, seed=0, warmup=500, samples=500, chains=2):
    d, dims = to_arrays(agg, calib, areas, years)
    kernel = NUTS(model, init_strategy=init_to_median, target_accept_prob=0.9, max_tree_depth=9)
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method="parallel" if jax.local_device_count() >= chains else "sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), d, **dims, extra_fields=("diverging",))
    return mcmc
