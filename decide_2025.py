"""Pricing decision for the 2025 rate cycles (checklist item 6; Plan v2 sections 6-7; D3, D14, D18, D23, D47).

For each 2025 rate cycle and each zone x period, choose the rate on the legal grid $1.00-$8.00 (step $0.50)
that minimises expected loss over the posterior draws (fit on 2021-2024 only):

  loss per space-hour = r * (occupancy - 0.85)+  +  (0.70 - occupancy)+          r = 2 headline, r = 1 comparison

One rate per zone x period x cycle covers weekdays and Saturdays (SDOT charges the same rate Monday-Saturday);
both day types' weeks count, weighted by their space-hours (D48).
occupancy = true occupied share of paid spaces (all cars, capacity-capped), from the full model at that rate, for
each week of the cycle (the 2025 demand step and seasonal pattern as in evaluate_2025.py), plus that week's swing
(the model's weekly noise), so the rule allows for weeks that land outside the band by chance. Loss is weighted by
the week's paid space-hours, so it is in space-hours outside the 70-85% band per week.

Policies compared (all scored with the headline model's draws):
  ours (r)          the rule above
  ours capped       the rule above, but at most $1.00 up or down per cycle, starting from the rate in force before
                    2025 and then following its own choices from cycle to cycle (D50)
  point forecast    same model, but picks the rate whose average-draw occupancy has the lowest loss
  naive model       picks by the naive model (paid cars = all cars, no capacity limit)
  SDOT actual       the rate SDOT set
  no change         the rate in force before the cycle
  perfect info      best rate for each draw separately (the floor no rule can beat; total EVPI)
Value of information: partial EVPI for price sensitivity (beta) and for the payment ratio (theta), each by
grouping draws into 10 bins of that parameter and choosing the best rate within each bin.
Price-driven non-payment (D53): two scenarios where the paying share falls as price rises (elasticity -0.025 and
-0.05), so the true driver reaction is the fitted one minus that; scored and used in the safe/count-first split
like the payment scenarios.
Sensitivity: r from 0.5 to 4 (break-even r where the r = 2 choice changes) and each saved payment scenario.
Real-data check (tier 2): where our r = 2 rate equals SDOT's, the 2025 loss estimated from observed paid
occupancy divided by the headline payment ratio.

Robustness (D51): for each zone x period x cycle, 'count first' if some payment scenarios' best rates go up and
others down from the rate in force before; otherwise 'safe' (all agree, or a mix of keep and one direction). The cautious rate minimises the
worst-case extra loss across scenarios.
Outputs: results/decision/{recommendations.csv, policy_loss.csv, value_of_information.csv, r_sweep.csv,
         scenarios.csv, realized_agree.csv, robust.csv}, figures/8_decision.png, figures/9_robust_recommendations.png
Usage (after fit_model.py):  python decide_2025.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_raw_plots as mrp
import evaluate_2025 as ev

GRID = np.arange(1.0, 8.01, 0.5)
LOW, HIGH = 0.70, 0.85
R_HEAD, R_COMP = 2.0, 1.0
R_SWEEP = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
EVASION = [-0.025, -0.05]   # D53: each 10% price rise makes 0.25% / 0.5% more drivers skip paying
CUT_FACTORS = [0.5, 0.25]   # D56: a price cut has this share of the fitted effect (extra check 4: rises -0.17, cuts -0.03)
CAP = 1.0            # D50: capped rule moves at most $1.00 per cycle from the rate in force before it
BINS = 10
OUT = Path("results/decision")
rng = np.random.default_rng(47)


# ---------------------------------------------------------------- occupancy at any rate
def eta_without_rate(draws, rows, d25):
    """Log demand per space for each draw x row, leaving out beta * log(rate)."""
    a, p = rows.a.to_numpy(), rows.p.to_numpy()
    S_ = len(draws["beta0"])
    gamma = np.concatenate([np.zeros((S_, 1)), draws["g"]], axis=1)
    eta = draws["alpha"][:, a] + gamma[:, p] + d25[:, a]
    if "uc" in draws:
        eta = eta + draws["sigma_cell"][:, None] * draws["uc"][:, rows.cell.to_numpy()] \
                  + draws["mundlak"][:, None] * rows.cmlr.to_numpy()[None, :]
    if "seas" in draws:
        eta = eta + (draws["seas"][:, a, :] * ev.season_basis(rows.week)[None, :, :]).sum(-1)
    return eta


def demand_2025(draws):
    """Area demand level for 2025: 2024 level + a random step of typical year-to-year size (as evaluate_2025)."""
    dlt = draws["dlt"]
    delta = np.concatenate([np.zeros(dlt.shape[:2] + (1,)), dlt], axis=2)
    step_sd = np.diff(delta, axis=2).reshape(len(dlt), -1).std(axis=1)
    return delta[:, :, -1] + ev.rng.normal(0, 1, delta.shape[:2]) * step_sd[:, None]


def occupancy_grid(draws, rows, d25, naive=False, seed=0, evasion=0.0, cut_factor=1.0, ref_before=None, level=0.0):
    """Occupancy (S, R, G) for every draw, row and grid rate: the expected (capacity-capped) share plus that week's
    swing. The swing is the model's weekly noise on paid share divided by the payment ratio, drawn once per draw
    and week and reused at every rate (so rates are compared on the same weeks).
    evasion (D53, < 0): elasticity of the paying share with respect to price. Paid data only see the sum of the
    drivers' reaction and this, so the true reaction is beta - evasion (never above 0). Occupancy at the rate
    actually charged stays as fitted; only the slope away from it changes.
    cut_factor (D56, < 1): prices below the rate in force before the cycle (ref_before) move occupancy only
    cut_factor times as much as the fitted reaction; rises keep the full reaction. Occupancy at the rate actually
    charged stays as fitted.
    level (D62): added to log demand, e.g. log(assumed paying share / counted share) when a count finds a different
    share of parked cars paying (fewer paying = more cars really parked for the same meter data)."""
    eta0 = eta_without_rate(draws, rows, d25) + level
    a = rows.a.to_numpy()
    sig = ev.sigma_rows(draws, rows)
    z = np.random.default_rng(seed).normal(0, 1, eta0.shape)
    beta = ev.beta_rows(draws, rows)
    S = rows.mean_spaces.to_numpy()
    cap = np.maximum(1, np.round(ev.KAPPA * S)).astype(int)
    out = np.empty(eta0.shape + (len(GRID),))
    beta_true = np.minimum(beta - evasion, 0.0)
    log_ref = np.log(rows.rate_usd.to_numpy())[None, :]
    if cut_factor != 1.0:
        log_b = np.log(ref_before)[None, :]
        kink = lambda lp: np.where(lp > log_b, lp - log_b, cut_factor * (lp - log_b))
        bend = lambda price: beta_true * (kink(np.log(price)) - kink(log_ref))
    else:
        bend = lambda price: beta_true * (np.log(price) - log_ref)
    for g, price in enumerate(GRID):
        lam = np.exp(eta0 + beta * log_ref + bend(price))
        if naive:
            out[:, :, g] = lam + z * sig
            continue
        for i in range(0, lam.shape[1], 200):
            sl = slice(i, i + 200)
            out[:, sl, g] = ev.expected_censored(S[sl][None, :] * lam[:, sl], draws["phi_d"][:, None], cap[sl]) / S[sl]
    if not naive:
        ratio = (1 - draws["rho"]) * draws["psi_pre"] * np.exp(ev.shift_2025(draws.get("_meta", {})))
        out += (z * sig / ratio[:, a])[:, :, None]
    return np.clip(out, 0, None)


def loss(occ, r):
    return r * np.clip(occ - HIGH, 0, None) + np.clip(LOW - occ, 0, None)


# ---------------------------------------------------------------- one decision unit = zone x period x cycle
def units(hold):
    return hold.groupby(["area", "zone", "period", "effective_date"]).indices


def unit_loss(occ, rows, idx, r):
    """Expected space-hour loss per week for one unit: (S draws, G rates). Weighted by each week's space-hours."""
    w = rows.spaces.to_numpy()[idx]
    return (loss(occ[:, idx, :], r) * w[None, :, None]).sum(1) / len(idx)


SHARES = np.round(np.arange(0.10, 1.0001, 0.01), 2)   # D62: paying shares a count could find


def payment_thresholds(draws, hold, rob):
    """D62: for each count-first zone-period of the latest review, the best rate if a count found that a share s of
    parked cars pay (headline draws, demand scaled by assumed/s), and the shares where the best rate moves away
    from the rate in force and reaches $1 or $8. Holds the price response at the headline fit's."""
    last = rob[(rob.cycle == rob.cycle.max()) & ~rob.verdict.str.startswith("safe")]
    if last.empty:
        return pd.DataFrame()
    d25 = DECIDE_STATE.get("d25")
    if d25 is None:
        d25 = demand_2025(draws)
    theta = (1 - draws["rho"]) * draws["psi_pre"] * np.exp(ev.shift_2025(draws.get("_meta", {})))
    groups = units(hold)
    out = []
    for r in last.itertuples():
        key = next(k for k in groups if k[1] == r.zone and k[2] == r.period and pd.Timestamp(k[3]).date() == r.cycle)
        rows = hold.iloc[groups[key]]
        assumed = float(theta[:, int(rows.a.iloc[0])].mean())
        best = np.array([GRID[int(np.argmin(unit_loss(occupancy_grid(draws, rows, d25, level=np.log(assumed / sh)),
                                                       rows, np.arange(len(rows)), R_HEAD).mean(0)))]
                         for sh in SHARES])

        def above(cond):   # smallest share from which cond holds for every larger share
            ok = np.flip(np.logical_and.accumulate(np.flip(cond)))
            return float(SHARES[ok][0]) if ok.any() else np.nan

        def below(cond):   # largest share up to which cond holds for every smaller share
            ok = np.logical_and.accumulate(cond)
            return float(SHARES[ok][-1]) if ok.any() else np.nan

        out.append(dict(zone=r.zone, period=r.period, cycle=r.cycle, rate_now=r.rate_now,
                        assumed_paying_pct=100 * assumed,
                        best_at_assumed=float(best[np.argmin(np.abs(SHARES - assumed))]),
                        to_8_if_paying_at_most_pct=100 * below(best >= GRID[-1]),
                        raise_if_paying_below_pct=100 * below(best > r.rate_now),
                        lower_if_paying_above_pct=100 * above(best < r.rate_now),
                        to_1_if_paying_at_least_pct=100 * above(best <= GRID[0])))
    return pd.DataFrame(out)


def rate_index(price):
    return int(np.argmin(np.abs(GRID - price)))


def prior_rate(fit, hold, zone, period, start):
    allw = pd.concat([fit, hold])
    prev = allw[(allw.zone == zone) & (allw.period == period) & (allw.week < start)].sort_values("week")
    return float(prev.rate_usd.iloc[-1]) if len(prev) else np.nan


def binned_choice(L, key):
    """Partial EVPI helper: best rate within each of BINS quantile bins of `key` (S,), scored per draw."""
    q = np.quantile(key, np.linspace(0, 1, BINS + 1))
    b = np.clip(np.searchsorted(q, key, side="right") - 1, 0, BINS - 1)
    chosen = np.empty(len(key), dtype=int)
    for k in range(BINS):
        s = b == k
        if s.any():
            chosen[s] = np.argmin(L[s].mean(0))
    return L[np.arange(len(key)), chosen].mean()


DECIDE_STATE = {}


def decide(fit, hold, draws, naive_draws, scen_draws):
    d25 = demand_2025(draws)
    DECIDE_STATE["d25"] = d25          # D62: the thresholds reuse the same 2025 demand draws
    occ = occupancy_grid(draws, hold, d25)
    occ_naive = occupancy_grid(naive_draws, hold, demand_2025(naive_draws), naive=True) if naive_draws else None
    a = hold.a.to_numpy()
    theta = ((1 - draws["rho"]) * draws["psi_pre"])                       # (S, A); shift is fixed within a fit
    scen_occ = {n: occupancy_grid(d, hold, demand_2025(d)) for n, d in scen_draws.items()}
    for e in EVASION:                      # D53: higher prices make some drivers skip paying (headline draws)
        scen_occ[f"evasion {e:+.3f}"] = occupancy_grid(draws, hold, d25, evasion=e)
    ref_before = before_rates(fit, hold)
    for k in CUT_FACTORS:                  # D56: cuts work less than rises (headline draws)
        scen_occ[f"weaker cuts x{k:g}"] = occupancy_grid(draws, hold, d25, cut_factor=k, ref_before=ref_before)

    recs, pol, voi, sweep, scen_rows, agree, robust = [], [], [], [], [], [], []
    capped_path = {}                         # D50: the capped rule follows its own rates from cycle to cycle
    for (area, zone, period, start), idx in sorted(units(hold).items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3])):
        start = pd.Timestamp(start)
        L2, L1 = unit_loss(occ, hold, idx, R_HEAD), unit_loss(occ, hold, idx, R_COMP)
        w = hold.spaces.to_numpy()[idx]
        point_L = (loss(occ[:, idx, :].mean(0), R_HEAD) * w[:, None]).sum(0) / len(idx)   # average-draw occupancy
        sdot = float(hold.rate_usd.to_numpy()[idx[0]])
        before = prior_rate(fit, hold, zone, period, start)
        prev = capped_path.get((zone, period), before if np.isfinite(before) else sdot)
        allowed = np.abs(GRID - prev) <= CAP + 1e-9
        if not allowed.any():                                    # e.g. $0.50 before the $1 legal minimum
            allowed = GRID == GRID[np.argmin(np.abs(GRID - prev))]
        capped = np.where(allowed, L2.mean(0), np.inf)
        choice = {
            "ours r=2": int(np.argmin(L2.mean(0))),
            "ours capped": int(np.argmin(capped)),
            "ours r=1": int(np.argmin(L1.mean(0))),
            "point forecast": int(np.argmin(point_L)),
            "SDOT actual": rate_index(sdot),
            "no change": rate_index(before if np.isfinite(before) else sdot),
        }
        if occ_naive is not None:
            choice["naive model"] = int(np.argmin(unit_loss(occ_naive, hold, idx, R_HEAD).mean(0)))
        capped_path[(zone, period)] = float(GRID[choice["ours capped"]])
        o_star = occ[:, idx, choice["ours r=2"]].mean()
        p_band = ((occ[:, idx, choice["ours r=2"]].mean(1) >= LOW) & (occ[:, idx, choice["ours r=2"]].mean(1) <= HIGH)).mean()
        recs.append(dict(area=area, zone=zone, period=period, cycle=start.date(), rate_before=before, sdot_rate=sdot,
                         capped_before=prev,
                         **{f"rate {k}": GRID[v] for k, v in choice.items()},
                         occ_at_ours=o_star, occ_at_sdot=occ[:, idx, choice["SDOT actual"]].mean(),
                         prob_in_band_at_ours=p_band, at_limit=GRID[choice["ours r=2"]] in (GRID[0], GRID[-1])))
        # D60: scenario curves first, so the two staged plans (safe half now; the rest at SDOT's or the cautious
        # rate) can be scored like every other policy.
        Ls_by = {n: unit_loss(so, hold, idx, R_HEAD) for n, so in scen_occ.items()}
        curves = {"headline": L2.mean(0), **{n: Ls.mean(0) for n, Ls in Ls_by.items()}}
        rr = robust_row(area, zone, period, start, before, sdot, curves)
        safe = rr["verdict"].startswith("safe")
        choice["safe + SDOT"] = choice["ours r=2"] if safe else choice["SDOT actual"]
        choice["safe + cautious"] = choice["ours r=2"] if safe else rate_index(rr["cautious_rate"])
        for k, v in choice.items():
            pol.append(dict(zone=zone, period=period, cycle=start.date(), policy=k, loss=L2[:, v].mean()))
        pol.append(dict(zone=zone, period=period, cycle=start.date(), policy="perfect info", loss=L2.min(1).mean()))
        P = {"morning": 0, "afternoon": 1, "evening": 2}
        bt = draws["beta_ap"][:, AREA_IDX[area], P[period]] if "beta_ap" in draws else draws["beta"][:, AREA_IDX[area]]
        th = theta[:, AREA_IDX[area]]
        voi.append(dict(zone=zone, period=period, cycle=start.date(), now=L2[:, choice["ours r=2"]].mean(),
                        beta_known=binned_choice(L2, bt), theta_known=binned_choice(L2, th),
                        all_known=L2.min(1).mean()))
        for r in R_SWEEP:
            Lr = unit_loss(occ, hold, idx, r)
            sweep.append(dict(zone=zone, period=period, cycle=start.date(), r=r, rate=GRID[int(np.argmin(Lr.mean(0)))]))
        for n, Ls in Ls_by.items():
            best = int(np.argmin(Ls.mean(0)))
            scen_rows.append(dict(zone=zone, period=period, cycle=start.date(), scenario=n, rate=GRID[best],
                                  loss_own=Ls[:, best].mean(), loss_headline_choice=Ls[:, choice["ours r=2"]].mean(),
                                  loss_capped=Ls[:, choice["ours capped"]].mean(),
                                  loss_sdot=Ls[:, choice["SDOT actual"]].mean(),
                                  loss_no_change=Ls[:, choice["no change"]].mean(),
                                  loss_safe_sdot=Ls[:, choice["safe + SDOT"]].mean(),
                                  loss_safe_cautious=Ls[:, choice["safe + cautious"]].mean()))
        robust.append(rr)
        if choice["ours r=2"] == choice["SDOT actual"]:
            ratio = theta[:, AREA_IDX[area]].mean() * np.exp(ev.shift_2025(HEAD_META))
            est = hold.paid_share.to_numpy()[idx] / ratio
            agree.append(dict(zone=zone, period=period, cycle=start.date(), rate=sdot,
                              est_occupancy=float(np.average(est, weights=w)),
                              realized_loss=float((loss(est, R_HEAD) * w).sum() / len(idx)),
                              predicted_loss=L2[:, choice["ours r=2"]].mean()))
    return (pd.DataFrame(recs), pd.DataFrame(pol), pd.DataFrame(voi), pd.DataFrame(sweep),
            pd.DataFrame(scen_rows), pd.DataFrame(agree), pd.DataFrame(robust))


AREA_IDX = {a: i for i, a in enumerate(ev.AREAS)}
HEAD_META = {}


def before_rates(fit, hold):
    """D56: per row, the rate in force before that row's cycle (the charged rate if none is known)."""
    out = hold.rate_usd.to_numpy().astype(float).copy()
    for (zone, period, start), idx in hold.groupby(["zone", "period", "effective_date"]).indices.items():
        b = prior_rate(fit, hold, zone, period, pd.Timestamp(start))
        if np.isfinite(b) and b > 0:
            out[idx] = b
    return out


def robust_row(area, zone, period, start, before, sdot, curves):
    """D51: do the payment scenarios agree on the direction (raise / keep / lower) vs the rate in force before
    the cycle? 'count first' when some raise while others lower; otherwise 'safe' (e.g. 'safe: lower or keep'). Also the cautious rate: the smallest worst-case extra loss
    (regret) across scenarios, and how much that worst case is."""
    now = before if np.isfinite(before) else sdot
    best = {n: GRID[int(np.argmin(c))] for n, c in curves.items()}
    sign = {n: int(np.sign(round(r - now, 2))) for n, r in best.items()}
    regret = np.vstack([c - c.min() for c in curves.values()])          # scenarios x grid
    worst = regret.max(0)
    k = int(np.argmin(worst))
    scale = np.mean([c.min() for c in curves.values()]) or 1.0
    dirs = {1: "raise", 0: "keep", -1: "lower"}
    signs = set(sign.values())
    conflict = 1 in signs and -1 in signs                                   # some raise while others lower
    return dict(area=area, zone=zone, period=period, cycle=start.date(), rate_now=now, sdot_rate=sdot,
                rate_headline=best["headline"], rate_min=min(best.values()), rate_max=max(best.values()),
                directions="/".join(sorted({dirs[v] for v in sign.values()})),
                verdict=("count first" if conflict else
                         "safe: " + " or ".join(dirs[v] for v in sorted(signs, key=lambda v: -abs(v)))),
                cautious_rate=GRID[k], cautious_worst_regret_pct=100 * worst[k] / scale,
                headline_worst_regret_pct=100 * worst[GRID.tolist().index(best["headline"])] / scale,
                **{f"rate {n}": r for n, r in best.items()})


def plot_robust(rob):
    last = rob[rob.cycle == rob.cycle.max()].copy()
    last["label"] = last.zone + " | " + last.period
    last["safe"] = last.verdict.str.startswith("safe")
    last = last.sort_values(["safe", "zone", "period"], ascending=[False, True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(last) + 1.6))
    y = np.arange(len(last))[::-1]
    for yy, (_, r) in zip(y, last.iterrows()):
        col = mrp.BLUE if r.safe else mrp.ORANGE
        ax.hlines(yy, r.rate_min, r.rate_max, color=col, lw=6, alpha=0.35)
        ax.scatter(r.rate_headline, yy, color=col, s=28, zorder=3)
        ax.scatter(r.rate_now, yy, marker="|", color=mrp.INK, s=120, zorder=4)
    ax.set_yticks(y, last.label, fontsize=7)
    ax.set_xlim(0.5, 8.5)
    ax.set_xlabel("Recommended hourly rate (\\$), legal range \\$1-\\$8")
    n_safe = int(last.safe.sum())
    ax.set_title(f"Cycle starting {last.cycle.iloc[0]}: {n_safe} of {len(last)} zone-periods safe to act on, "
                 f"{len(last) - n_safe} need car counts first", loc="left", fontsize=10, color=mrp.INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=mrp.BLUE, lw=6, alpha=0.35, label="safe: no scenario points the opposite way"),
                       Line2D([], [], color=mrp.ORANGE, lw=6, alpha=0.35, label="count first: some scenarios raise, others lower"),
                       Line2D([], [], color=mrp.INK2, marker="o", lw=0, label="headline recommendation"),
                       Line2D([], [], color=mrp.INK, marker="|", lw=0, markersize=12, label="rate in force before")],
              frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    fig.tight_layout()
    fig.savefig(mrp.FIG / "9_robust_recommendations.png", bbox_inches="tight")
    plt.close(fig)


def break_even(sweep):
    """For each unit: the smallest and largest r in the sweep that give the same rate as r = 2."""
    out = []
    for (z, p, c), g in sweep.groupby(["zone", "period", "cycle"]):
        base = float(g.loc[g.r == R_HEAD, "rate"].iloc[0])
        same = g[g.rate == base].r
        out.append(dict(zone=z, period=p, cycle=c, rate_r2=base, same_from=same.min(), same_to=same.max(),
                        changes_within_1_to_3=bool((g[(g.r >= 1) & (g.r <= 3)].rate != base).any())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figure
def plot(recs, pol):
    order = ["perfect info", "ours r=2", "ours capped", "point forecast", "ours r=1", "naive model", "SDOT actual",
             "no change"]
    tot = pol.groupby("policy").loss.sum().reindex([o for o in order if o in pol.policy.unique()])
    n_cycles = recs.cycle.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    col = [mrp.BLUE if k.startswith("ours") else "#b4b4b4" if k != "SDOT actual" else mrp.ORANGE for k in tot.index]
    ax.barh(tot.index[::-1], (tot / n_cycles).values[::-1], color=col[::-1], height=0.6)
    for y, v in enumerate((tot / n_cycles).values[::-1]):
        ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8, color=mrp.INK)
    ax.set_xlabel("Expected space-hours outside 70-85% per week\n(all study zone-periods, r = 2, average 2025 cycle)")
    ax.set_title("Expected loss by pricing policy, lower is better", loc="left", fontsize=10, color=mrp.INK)
    ax = axes[1]
    last = recs[recs.cycle == recs.cycle.max()].copy()
    last["label"] = last.zone + " | " + last.period
    last = last.sort_values(["rate ours r=2", "sdot_rate"])
    y = np.arange(len(last))
    ax.hlines(y, last.sdot_rate, last["rate ours r=2"], color="#cfcfcf", lw=1.5)
    ax.scatter(last.sdot_rate, y, color=mrp.ORANGE, s=30, zorder=3, label="SDOT actual")
    ax.scatter(last["rate ours r=2"], y, color=mrp.BLUE, s=30, zorder=3, label="ours (r = 2)")
    ax.set_yticks(y, last.label, fontsize=7)
    ax.set_xlim(0.5, 8.5)
    ax.set_xlabel("Hourly rate (\\$), legal range \\$1-\\$8")
    ax.set_title(f"Recommended vs actual rate, cycle starting {last.cycle.iloc[0]}", loc="left", fontsize=10,
                 color=mrp.INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    mrp.FIG.mkdir(exist_ok=True)
    fig.savefig(mrp.FIG / "8_decision.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="headline", help="saved fit used to decide and score (default headline)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fit, hold = ev.load()
    draws, meta = ev.load_draws(ev.FITS / f"{a.model}.npz")
    draws["_meta"] = meta
    HEAD_META.update(meta)
    naive = ev.FITS / "naive.npz"
    naive_draws = ev.load_draws(naive)[0] if naive.exists() else None
    scen = {}
    for p in sorted(ev.FITS.glob("*.npz")):
        if p.stem not in (a.model, "naive"):
            d_, m_ = ev.load_draws(p)
            d_["_meta"] = m_
            scen[p.stem] = d_
    print(f"Deciding {hold.groupby(['zone', 'period', 'effective_date']).ngroups} zone-period-cycles in 2025 "
          f"with {a.model} ({len(draws['beta0'])} draws); other scenarios: {', '.join(scen) or 'none'}")
    recs, pol, voi, sweep, scen_df, agree, rob = decide(fit, hold, draws, naive_draws, scen)

    rd = lambda df: df.round({c: 4 for c in df.select_dtypes("number").columns})
    rd(recs).to_csv(OUT / "recommendations.csv", index=False)
    rd(pol).to_csv(OUT / "policy_loss.csv", index=False)
    rd(voi).to_csv(OUT / "value_of_information.csv", index=False)
    be = break_even(sweep)
    rd(sweep).to_csv(OUT / "r_sweep.csv", index=False)
    rd(be).to_csv(OUT / "break_even.csv", index=False)
    rd(scen_df).to_csv(OUT / "scenarios.csv", index=False)
    rd(agree).to_csv(OUT / "realized_agree.csv", index=False)

    n = recs.cycle.nunique()
    tot = pol.groupby("policy").loss.sum() / n
    base = tot.get("SDOT actual", np.nan)
    print("\nExpected loss per week, all study zone-periods (space-hours outside 70-85%, r = 2, average cycle):")
    for k in ["perfect info", "ours r=2", "ours capped", "point forecast", "ours r=1", "safe + SDOT",
              "safe + cautious", "naive model", "SDOT actual", "no change"]:
        if k in tot:
            print(f"  {k:<15} {tot[k]:>9,.0f}   {100 * (tot[k] / base - 1):+5.0f}% vs SDOT actual")
    cap_lim = recs["rate ours capped"].isin([GRID[0], GRID[-1]]).mean()
    print(f"\nCapped rule: {cap_lim:.0%} at the $1 or $8 limit; moves "
          f"{(recs['rate ours capped'] - recs.capped_before).abs().mean():.2f} $/cycle on average "
          f"(uncapped: {(recs['rate ours r=2'] - recs.rate_before).abs().mean():.2f}, SDOT: "
          f"{(recs.sdot_rate - recs.rate_before).abs().mean():.2f}).")
    print(f"Recommended rates (r = 2): {recs.at_limit.mean():.0%} of zone-period-cycles at the $1 or $8 limit; "
          f"{(recs['rate ours r=2'] > recs.sdot_rate).mean():.0%} above SDOT's rate, "
          f"{(recs['rate ours r=2'] < recs.sdot_rate).mean():.0%} below, "
          f"{(recs['rate ours r=2'] == recs.sdot_rate).mean():.0%} equal.")
    last = recs[recs.cycle == recs.cycle.max()]
    show = last[["zone", "period", "rate_before", "sdot_rate", "rate ours r=2", "rate ours capped", "occ_at_sdot",
                 "occ_at_ours", "prob_in_band_at_ours"]].copy()
    for c in ["occ_at_sdot", "occ_at_ours", "prob_in_band_at_ours"]:
        show[c] = show[c].map(lambda v: f"{v:.0%}")
    print(f"\nLatest cycle ({last.cycle.iloc[0]}): rates and expected true occupancy")
    print(show.sort_values(["zone", "period"]).to_string(index=False))
    v = voi[["now", "beta_known", "theta_known", "all_known"]].sum() / n
    print(f"\nValue of information (space-hours per week, average cycle): knowing price sensitivity exactly saves "
          f"{v.now - v.beta_known:,.0f} ({100 * (1 - v.beta_known / v.now):.1f}%), the payment ratio "
          f"{v.now - v.theta_known:,.0f} ({100 * (1 - v.theta_known / v.now):.1f}%), everything "
          f"{v.now - v.all_known:,.0f} ({100 * (1 - v.all_known / v.now):.1f}%).")
    print(f"\nCost-ratio sensitivity: the r = 2 rate changes somewhere between r = 1 and r = 3 for "
          f"{be.changes_within_1_to_3.mean():.0%} of zone-period-cycles.")
    if len(scen_df):
        s = scen_df.groupby("scenario").agg(rate_differs=("rate", "size")).reset_index()
        m = scen_df.merge(recs[["zone", "period", "cycle", "rate ours r=2"]], on=["zone", "period", "cycle"])
        s = m.groupby("scenario").apply(lambda g: pd.Series(dict(
            rate_differs=(g.rate != g["rate ours r=2"]).mean(),
            regret_pct=100 * (g.loss_headline_choice.sum() / g.loss_own.sum() - 1))), include_groups=False)
        print("\nScenarios (payment change since 2019; 'evasion': higher prices make some drivers skip paying; 'weaker cuts': "
              "price cuts work less than rises): "
              "share of rates that would differ, and extra loss from using the headline choice if that scenario were true:")
        print(s.round(2).to_string())
        cuts = scen_df[scen_df.scenario.str.startswith("weaker cuts")]
        if len(cuts):
            c = cuts.groupby("scenario")[["loss_own", "loss_headline_choice", "loss_capped", "loss_sdot",
                                          "loss_no_change"]].sum()
            t = pd.DataFrame({k: 100 * (c[col] / c.loss_sdot - 1) for k, col in
                              [("best for scenario", "loss_own"), ("ours r=2", "loss_headline_choice"),
                               ("ours capped", "loss_capped"), ("no change", "loss_no_change")]})
            print("\nIf price cuts work less than rises (D56): expected loss vs SDOT actual, % (negative = better):")
            print(t.round(1).to_string())
            cut_mask = recs["rate ours r=2"] < recs.rate_before
            print(f"   Our r=2 rate is a cut from the rate in force for {cut_mask.mean():.0%} of zone-period-cycles.")
    if len(scen_df) and "loss_safe_cautious" in scen_df:
        sc = scen_df.groupby("scenario")[["loss_safe_sdot", "loss_safe_cautious", "loss_headline_choice", "loss_sdot"]].sum()
        h = pol[pol.policy.isin(["safe + SDOT", "safe + cautious", "ours r=2", "SDOT actual"])].groupby("policy").loss.sum()
        sc.loc["headline"] = [h["safe + SDOT"], h["safe + cautious"], h["ours r=2"], h["SDOT actual"]]
        t = pd.DataFrame({k: 100 * (sc[c] / sc.loss_sdot - 1) for k, c in
                          [("safe + SDOT", "loss_safe_sdot"), ("safe + cautious (no count)", "loss_safe_cautious"),
                           ("ours everywhere", "loss_headline_choice")]})
        print("\nStaged plans (D60), loss vs SDOT actual in each case, % (negative = better):")
        print(t.round(1).to_string())
        print("   Worst case: " + ", ".join(f"{k} {v:+.1f}%" for k, v in t.max().items()))
    if len(agree):
        print(f"\nWhere ours (r = 2) matched SDOT ({len(agree)} zone-period-cycles): estimated realized loss "
              f"{agree.realized_loss.sum() / n:,.0f} vs predicted {agree.predicted_loss.sum() / n:,.0f} per week.")
    if len(scen) or EVASION or CUT_FACTORS:
        rd(rob).to_csv(OUT / "robust.csv", index=False)
        last = rob[rob.cycle == rob.cycle.max()]
        n_scen = len(scen) + 1 + len(EVASION) + len(CUT_FACTORS)
        print(f"\nSafe to act on vs count first (all {n_scen} scenarios incl. headline, price-driven non-payment "
              f"and weaker cuts, "
              f"rate in force before as "
              f"the reference): {rob.verdict.str.startswith('safe').mean():.0%} of zone-period-cycles are safe.")
        show = last[["zone", "period", "rate_now", "rate_headline", "rate_min", "rate_max", "verdict",
                     "cautious_rate", "cautious_worst_regret_pct", "headline_worst_regret_pct"]].copy()
        show = show.rename(columns={"cautious_worst_regret_pct": "cautious_worst_%",
                                    "headline_worst_regret_pct": "headline_worst_%"})
        for c in ["cautious_worst_%", "headline_worst_%"]:
            show[c] = show[c].map(lambda v: f"{v:.0f}%")
        print(f"Latest cycle ({last.cycle.iloc[0]}); worst_% = extra loss in the least favourable scenario:")
        print(show.sort_values(["verdict", "zone", "period"], ascending=[False, True, True]).to_string(index=False))
        plot_robust(rob)
        thr = payment_thresholds(draws, hold, rob)
        if len(thr):
            rd(thr).to_csv(OUT / "payment_thresholds.csv", index=False)
            show = thr[["zone", "period", "rate_now", "assumed_paying_pct", "to_8_if_paying_at_most_pct",
                        "raise_if_paying_below_pct", "lower_if_paying_above_pct", "to_1_if_paying_at_least_pct"]]
            show = show.rename(columns={"assumed_paying_pct": "model assumes", "to_8_if_paying_at_most_pct": "$8 if <=",
                                        "raise_if_paying_below_pct": "raise if <=",
                                        "lower_if_paying_above_pct": "lower if >=",
                                        "to_1_if_paying_at_least_pct": "$1 if >="})
            fmt = lambda v: "never" if pd.isna(v) else f"{v:.0f}%"
            for c in ["model assumes", "$8 if <=", "raise if <=", "lower if >=", "$1 if >="]:
                show[c] = show[c].map(fmt)
            show.loc[thr.rate_now <= GRID[0], "lower if >="] = "already $1"
            show.loc[thr.rate_now >= GRID[-1], "raise if <="] = "already $8"
            print("\nCount-first thresholds (D62): what a count of the paying share (paid cars / all parked cars) "
                  "would mean for the price; 'never' = not within 10-100%:")
            print(show.to_string(index=False))
    plot(recs, pol)
    print(f"\nWrote {mrp.FIG / '8_decision.png'}, {mrp.FIG / '9_robust_recommendations.png'} and {OUT}/")


if __name__ == "__main__":
    main()
