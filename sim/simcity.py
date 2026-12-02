"""Simulated city: generate parking data from known parameters (Plan v2, section 3; D4, D35).

Unit of observation: block x period x week. For each, a "typical hour" of the period:
  demand   D ~ NegBin(mu, phi_D),  log mu = alpha_b + gamma_period + delta_(area,year) + beta_area * log(rate)
  occupied N = min(D, C_b),        C_b = round(kappa * spaces_b)           (censoring on full blocks)
  paid     Y ~ NegBin(4 * theta * N, phi_Y)  in quarter-car units (sum of the hour's four 15-minute snapshots)
           theta = (1 - rho_area) * psi_area * exp(eps_area for 2021+)     (D26, D27, D35)
Optional (D42): log mu also gets a zone x period level c_(zone,p) and a weekly AR(1) swing e_(zone,p,t), and with
rate_rule="sdot" the rate is set by SDOT's rule from the simulated occupancy instead of taken from the real history:
  at each real cycle date, occupancy over 8-4 weeks before: >100% +$1, >85% +$0.50, <70% -$0.50, else no change;
  limits $0.50-$5 before 2024-03-18, $1-$8 after. Paid/unpaid periods and cycle dates follow the real history.
Calibration rows (2018-2019 manual counts): N observed directly, with Y and placard count dp ~ Binomial(N, rho).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PERIODS = ["morning", "afternoon", "evening"]
START, END = "2021-02-17", "2025-12-31"


@dataclass
class Truth:
    beta0: float
    tau: float
    beta: np.ndarray          # per area
    alpha: np.ndarray         # per block
    gamma: np.ndarray         # per period (morning fixed at 0)
    delta: np.ndarray         # area x year demand level (first year 0)
    phi_d: float
    rho: np.ndarray           # placard share per area
    psi_pre: np.ndarray       # paid-to-true ratio among non-placard cars, 2018-19
    eps: np.ndarray           # log shift in psi after 2019
    phi_y: float
    kappa: float
    cell: dict = field(default_factory=dict)   # (zone, period) -> demand level (D42); empty = none
    ar_sd: float = 0.0                         # weekly AR(1) innovation sd (D42)
    ar_rho: float = 0.9
    season: np.ndarray = None                  # area x 4 yearly-pattern coefficients (D46); None = none
    beta_p: np.ndarray = field(default_factory=lambda: np.zeros(3))  # D48: period offsets to beta (sum to 0)

    def as_dict(self, areas):
        d = {"beta0": self.beta0, "tau": self.tau, "phi_d": self.phi_d, "phi_y": self.phi_y}
        for i, a in enumerate(areas):
            d[f"beta[{a}]"] = self.beta[i]
            d[f"rho[{a}]"] = self.rho[i]
            d[f"psi_pre[{a}]"] = self.psi_pre[i]
            d[f"theta_post[{a}]"] = (1 - self.rho[i]) * self.psi_pre[i] * np.exp(self.eps[i])
        return d


@dataclass
class SimData:
    obs: pd.DataFrame         # block x period x week: rate, Y (paid, quarter-car units), plus hidden D, N for checking
    calib: pd.DataFrame       # manual-count rows: N, Y, dp (NaN where placards weren't recorded)
    layout: pd.DataFrame      # block, area, zone, spaces, capacity
    areas: list
    years: list
    truth: Truth = field(repr=False)


def synthetic_layout(rates, areas, blocks_per_area=10, rng=None):
    """Fake blocks for testing: random space counts, spread across each area's real rate zones."""
    rng = rng or np.random.default_rng()
    rows = []
    for a in areas:
        zones = sorted(rates.loc[(rates.occupancy_area == a) & (rates.effective_date >= START), "rate_zone"].unique())
        for k in range(blocks_per_area):
            rows.append({"area": a, "block": f"{a[:3]}{k}", "zone": zones[k % len(zones)],
                         "spaces": int(rng.integers(4, 16))})
    return pd.DataFrame(rows)


def weekly_rates(rates, layout):
    """Rate in force for each block x period x week (Mondays), from the rate history; NaN where unpaid."""
    weeks = pd.date_range(pd.Timestamp(START) - pd.Timedelta(days=pd.Timestamp(START).dayofweek), END, freq="W-MON")
    r = rates[rates.paid & rates.rate_zone.isin(layout.zone.unique())][["rate_zone", "period", "effective_date", "rate_usd"]]
    r = r.sort_values("effective_date")
    grid = pd.MultiIndex.from_product([layout.zone.unique(), PERIODS, weeks], names=["rate_zone", "period", "week"]).to_frame(index=False)
    grid = grid.sort_values("week")
    out = pd.merge_asof(grid, r, left_on="week", right_on="effective_date", by=["rate_zone", "period"])
    # weeks starting before a zone's first cycle get no rate; weeks right after a change are dropped (assumption 1)
    out["weeks_since_change"] = (out.week - out.effective_date).dt.days // 7
    return out.dropna(subset=["rate_usd"])


def draw_truth(areas, layout, years, rng, kappa=1.25, eps_sd=0.3, area_eps_sd=0.0):
    A = len(areas)
    beta0 = rng.uniform(-0.5, -0.15)
    tau = 0.1
    # area demand levels set so typical occupancy is 50-100% of capacity at ~$2-3/hour
    area_level = {a: rng.normal(np.log(0.6), 0.25) for a in areas}
    alpha = np.array([area_level[a] + np.log(s) + rng.normal(0, 0.3) - beta0 * np.log(2.5)
                      for a, s in zip(layout.area, layout.spaces)])
    trend = np.linspace(-0.15, 0.1, len(years))  # demand recovering over 2021-2025, as in the real data
    delta = trend[None, :] + rng.normal(0, 0.08, (A, len(years)))
    delta[:, 0] = 0.0
    return Truth(beta0=beta0, tau=tau, beta=rng.normal(beta0, tau, A), alpha=alpha,
                 gamma=np.array([0.0, 0.25, 0.1]), delta=delta, phi_d=rng.uniform(6, 15),
                 rho=rng.uniform(0.1, 0.45, A), psi_pre=rng.uniform(0.4, 1.05, A),
                 eps=(np.full(A, rng.normal(0, eps_sd)) + rng.normal(0, area_eps_sd, A)) if eps_sd > 0 else np.zeros(A), phi_y=rng.uniform(10, 30), kappa=kappa)


def nb(mean, conc, rng):
    """Negative binomial draw parameterised by mean and concentration (variance = mean + mean^2/conc)."""
    mean = np.maximum(mean, 1e-9)
    return rng.poisson(rng.gamma(conc, mean / conc))


def demand_extras(obs, truth, layout, seed, cell_sd, ar_sd, ar_rho):
    """Zone x period levels and weekly AR(1) swings (D42), drawn from their own generator so that with both
    at 0 the city is identical to the original simulation check."""
    if cell_sd <= 0 and ar_sd <= 0:
        return np.zeros(len(obs))
    g = np.random.default_rng(seed + 10_000)
    cells = sorted({(z, p) for z in layout.zone.unique() for p in PERIODS})
    truth.cell = {c: float(g.normal(0, cell_sd)) if cell_sd > 0 else 0.0 for c in cells}
    truth.ar_sd, truth.ar_rho = ar_sd, ar_rho
    weeks = np.sort(obs.week.unique())
    w_idx = {w: i for i, w in enumerate(weeks)}
    swing = {}
    for c in cells:
        e = np.zeros(len(weeks))
        if ar_sd > 0:
            z = g.normal(0, ar_sd, len(weeks))
            e[0] = z[0] / np.sqrt(1 - ar_rho ** 2)
            for t in range(1, len(weeks)):
                e[t] = ar_rho * e[t - 1] + z[t]
        swing[c] = e
    lvl = np.array([truth.cell[(z, p)] for z, p in zip(obs.zone, obs.period)])
    sw = np.array([swing[(z, p)][w_idx[w]] for z, p, w in zip(obs.zone, obs.period, obs.week)])
    return lvl + sw


def seasonal(obs, truth, n_areas, seed, season_sd):
    """Area yearly pattern on the same sin/cos basis as the model (D46), from its own generator."""
    if season_sd <= 0:
        return np.zeros(len(obs))
    g = np.random.default_rng(seed + 20_000)
    truth.season = g.normal(0, season_sd, (n_areas, 4))
    w = pd.to_datetime(obs.week)
    t = 2 * np.pi * ((w + pd.Timedelta(days=3)).dt.day_of_year.to_numpy() - 1) / 365.25
    basis = np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)])
    return (truth.season[obs.a.to_numpy()] * basis).sum(1)


LAW_DATE = pd.Timestamp("2024-03-18")


def sdot_rule(rate, occ, date):
    """SDOT's rate rule (Plan v2, section 1): one step per cycle, within the legal limits."""
    step = 1.0 if occ > 1.0 else 0.5 if occ > 0.85 else -0.5 if occ < 0.70 else 0.0
    lo, hi = (1.0, 8.0) if date >= LAW_DATE else (0.5, 5.0)
    return float(np.clip(rate + step, lo, hi))


def sdot_rule_city(obs, truth, extra, rng):
    """Step through each zone-period's real cycle dates: set the rate from the simulated occupancy 8-4 weeks
    before the cycle (true cars / spaces, as SDOT's corrected counts aim to measure), then draw that cycle's demand."""
    obs = obs.reset_index(drop=True).copy()
    obs["extra"] = extra
    obs["real_rate"] = obs.rate_usd
    obs["D"], obs["N"] = 0, 0
    for (zone, period), idx in obs.groupby(["zone", "period"]).groups.items():
        cell = obs.loc[idx]
        rate = None
        for c in np.sort(cell.effective_date.unique()):
            rows = cell.index[cell.effective_date == c]
            if rate is None:
                rate = float(cell.loc[rows, "real_rate"].iloc[0])       # first cycle: the real starting rate
            else:
                prev = obs.loc[cell.index]
                win = prev[(prev.week >= c - pd.Timedelta(weeks=8)) & (prev.week < c - pd.Timedelta(weeks=4))
                           & (prev.effective_date < c)]
                if len(win):
                    rate = sdot_rule(rate, win.N.sum() / win.spaces.sum(), pd.Timestamp(c))
                else:
                    lo = 1.0 if pd.Timestamp(c) >= LAW_DATE else 0.5
                    rate = max(rate, lo)
            r = obs.loc[rows]
            log_mu = (truth.alpha[r.b] + truth.gamma[r.p] + truth.delta[r.a, r.y_i]
                      + (truth.beta[r.a] + truth.beta_p[r.p]) * np.log(rate) + r.extra)
            D = nb(np.exp(log_mu.to_numpy()), truth.phi_d, rng)
            obs.loc[rows, "rate_usd"] = rate
            obs.loc[rows, "D"] = D
            obs.loc[rows, "N"] = np.minimum(D, r.capacity.to_numpy())
    return obs


def simulate(rates, areas, layout=None, blocks_per_area=10, seed=0, calib_rows_per_area=300, dp_recorded=0.5,
             truth=None, eps_sd=0.3, area_eps_sd=0.0, rate_rule=None, cell_sd=0.0, ar_sd=0.0, ar_rho=0.9,
             season_sd=0.0, beta_period_sd=0.0):
    rng = np.random.default_rng(seed)
    if layout is None:
        layout = synthetic_layout(rates, areas, blocks_per_area, rng)
    layout = layout.reset_index(drop=True).copy()
    years = list(range(2021, 2026))
    truth = truth or draw_truth(areas, layout, years, rng, eps_sd=eps_sd, area_eps_sd=area_eps_sd)
    layout["capacity"] = np.maximum(1, np.round(truth.kappa * layout.spaces)).astype(int)
    layout["b"] = np.arange(len(layout))
    a_idx = {a: i for i, a in enumerate(areas)}
    layout["a"] = layout.area.map(a_idx)

    wr = weekly_rates(rates, layout)
    obs = layout.merge(wr, left_on="zone", right_on="rate_zone")
    obs["p"] = obs.period.map({p: i for i, p in enumerate(PERIODS)})
    obs["y_i"] = obs.week.dt.year - years[0]
    if beta_period_sd > 0:                                                     # D48: price reaction by period
        bp = np.random.default_rng(seed + 30_000).normal(0, beta_period_sd, 3)
        truth.beta_p = bp - bp.mean()
    extra = demand_extras(obs, truth, layout, seed, cell_sd, ar_sd, ar_rho)   # zeros unless D42 options are on
    extra = extra + seasonal(obs, truth, len(areas), seed, season_sd)          # zeros unless season_sd > 0 (D46)
    if rate_rule == "sdot":
        obs = sdot_rule_city(obs, truth, extra, rng)                           # rates follow simulated occupancy
        obs = obs[obs.weeks_since_change >= 2].copy()
    else:
        keep_rows = (obs.weeks_since_change >= 2).to_numpy()
        obs, extra = obs[keep_rows].copy(), extra[keep_rows]                     # drop two adjustment weeks
        log_mu = (truth.alpha[obs.b] + truth.gamma[obs.p] + truth.delta[obs.a, obs.y_i]
                  + (truth.beta[obs.a] + truth.beta_p[obs.p]) * np.log(obs.rate_usd) + extra)
        obs["D"] = nb(np.exp(log_mu), truth.phi_d, rng)
        obs["N"] = np.minimum(obs.D, obs.capacity)
        obs["extra"] = extra
    theta_post = (1 - truth.rho) * truth.psi_pre * np.exp(truth.eps)
    obs["Y"] = nb(4 * theta_post[obs.a] * obs.N, truth.phi_y, rng)

    # manual counts: occupancy observed directly, at varied fill levels, under the pre-2020 payment ratio
    cal = []
    for a in areas:
        bl = layout[layout.area == a]
        pick = bl.sample(calib_rows_per_area, replace=True, random_state=int(rng.integers(1e9)))
        n = rng.binomial(pick.capacity.values, rng.uniform(0.2, 1.0, len(pick)))
        i = a_idx[a]
        y = nb(4 * (1 - truth.rho[i]) * truth.psi_pre[i] * n, truth.phi_y, rng)
        dp = rng.binomial(n, truth.rho[i]).astype(float)
        dp[rng.random(len(dp)) > dp_recorded] = np.nan
        cal.append(pd.DataFrame({"area": a, "a": i, "block": pick.block.values, "N": n, "Y": y, "dp": dp}))
    calib = pd.concat(cal, ignore_index=True)
    keep = ["area", "a", "block", "b", "zone", "spaces", "capacity", "period", "p", "week", "y_i", "rate_usd", "Y", "D", "N",
            "effective_date", "extra"]          # last two: rate cycle and hidden demand terms, for policy scoring
    return SimData(obs=obs[keep].reset_index(drop=True), calib=calib, layout=layout, areas=areas, years=years,
                   truth=truth)


def aggregate(obs):
    """Zone x period x week rows, as the real pipeline produces (D7): paid share = paid cars / paid spaces."""
    g = obs.groupby(["area", "a", "zone", "period", "p", "week", "y_i", "rate_usd"], as_index=False).agg(
        paid=("Y", "sum"), occupied=("N", "sum"), spaces=("spaces", "sum"), blocks=("block", "nunique"))
    g["paid_share"] = g.paid / 4 / g.spaces
    g["true_share"] = g.occupied / g.spaces
    g["mean_spaces"] = g.spaces / g.blocks
    return g
