"""Numbers and figures for presentation.qmd and analysis.ipynb, read from the pipeline's results/ files.

Both the slides and the notebook call numbers(), so the reason slide and the held-out score in the notebook
agree by construction. Nothing here fits a model; run the pipeline first (see analysis.ipynb, Setup).

Units of the decision: space-hours outside the 70-85% occupancy band per week, over-full hours counted twice (r = 2),
summed over the study zones and time periods and averaged over the 2025 rate cycles (held out from the fit).

The action (D63): use the model's rate where every scenario agrees on the direction ("safe" in robust.csv) and the
cautious rate everywhere else (the rate whose worst case across scenarios is smallest), then count who pays to
settle those (results/decision/payment_thresholds.csv). "Hold" = the D59 plan: SDOT's own rate there until counted.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PAYMENT = ["no_change", "more_pay", "fewer_pay", "much_fewer_pay", "split_periods", "per_area"]
LABEL = {"headline": "Best guess: 15% fewer pay than in 2019", "no_change": "Same share pays as in 2019",
         "more_pay": "More drivers pay (+16%)", "fewer_pay": "Far fewer pay (−36%)",
         "much_fewer_pay": "Far fewer pay (−39%)", "split_periods": "Payment dropped only from 2023",
         "per_area": "Each neighborhood differs",
         "evasion -0.025": "Higher prices: a few more skip paying",
         "evasion -0.050": "Higher prices: more skip paying",
         "weaker cuts x0.5": "Price cuts work half as well", "weaker cuts x0.25": "Price cuts work a quarter as well"}
KEY = ["zone", "period", "cycle"]


def _read(root, rel):
    p = Path(root) / rel
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run the pipeline step that writes it (analysis.ipynb, Setup).")
    return pd.read_csv(p)


def per_slot(root="."):
    """One row per zone-period-cycle and scenario: loss of the action, of the model's rate everywhere ("full"),
    of SDOT's actual rate, and of the best rate for that scenario. Headline rows come from policy_loss.csv."""
    pol = _read(root, "results/decision/policy_loss.csv")
    rob = _read(root, "results/decision/robust.csv")[KEY + ["verdict"]]
    w = pol.pivot_table(index=KEY, columns="policy", values="loss").reset_index()
    if "safe + cautious" not in w:
        raise RuntimeError("results/decision/ predates the no-count fallback (D60): rerun decide_2025.py.")
    head = pd.DataFrame({**{k: w[k] for k in KEY}, "scenario": "headline", "full": w["ours r=2"],
                         "sdot": w["SDOT actual"], "best": w["ours r=2"], "cautious": w["safe + cautious"]})
    sc = _read(root, "results/decision/scenarios.csv")
    sc = sc.rename(columns={"loss_headline_choice": "full", "loss_sdot": "sdot", "loss_own": "best",
                            "loss_safe_cautious": "cautious"})
    df = pd.concat([head, sc[KEY + ["scenario", "full", "sdot", "best", "cautious"]]], ignore_index=True)
    df = df.merge(rob, on=KEY, how="left")
    df["safe"] = df.verdict.fillna("").str.startswith("safe")
    df["hold"] = np.where(df.safe, df.full, df.sdot)     # D59: SDOT's rate on count-first slots until counted
    df["action"] = df.cautious                          # D63: cautious rate on count-first slots now
    return df


def numbers(root="."):
    """Every number the slides show, as a dict (values already in the units of the decision)."""
    pol = _read(root, "results/decision/policy_loss.csv")
    n = pol.cycle.nunique()
    tot = pol.groupby("policy").loss.sum() / n
    sd = per_slot(root)
    by = sd.groupby("scenario")[["action", "hold", "full", "sdot", "best", "cautious"]].sum() / n
    h = by.loc["headline"]
    out = dict(cycles=n, slots=int(len(sd[sd.scenario == "headline"])))

    # Reason: held-out 2025 score in decision units
    out["sdot_loss"] = tot["SDOT actual"]
    out["full_loss"] = tot["ours r=2"]
    out["action_loss"] = h.action
    out["full_pct"] = 100 * (tot["ours r=2"] / tot["SDOT actual"] - 1)
    out["action_pct"] = 100 * (h.action / h.sdot - 1)
    out["action_saved"] = h.sdot - h.action
    out["no_change_pct"] = 100 * (tot["no change"] / tot["SDOT actual"] - 1)
    out["naive_pct"] = 100 * (tot["naive model"] / tot["SDOT actual"] - 1)
    out["perfect_pct"] = 100 * (tot["perfect info"] / tot["SDOT actual"] - 1)
    rob = _read(root, "results/decision/robust.csv")
    out["safe_share"] = 100 * rob.verdict.str.startswith("safe").mean()
    sim = Path(root) / "results/policy_sim/summary.csv"
    if sim.exists():
        s = pd.read_csv(sim, index_col=0)
        out["sim_pct"] = float(s.loc["ours r=2", "vs SDOT rule, mean %"])
        out["sim_wins"] = str(s.loc["ours r=2", "cities better than SDOT"])
        out["sim_capped_pct"] = float(s.loc["ours capped", "vs SDOT rule, mean %"])

    # Risk of the action: how it does against SDOT, and against the best choice, in every scenario
    out["cautious_loss"] = h.cautious
    out["cautious_pct"] = 100 * (h.cautious / h.sdot - 1)
    out["hold_pct"] = 100 * (h.hold / h.sdot - 1)
    risk = by.assign(action_vs_sdot_pct=100 * (by.action / by.sdot - 1),
                     hold_vs_sdot_pct=100 * (by.hold / by.sdot - 1),
                     cautious_vs_sdot_pct=100 * (by.cautious / by.sdot - 1),
                     full_vs_sdot_pct=100 * (by.full / by.sdot - 1),
                     action_regret=by.action - by.best, full_regret=by.full - by.best)
    out["risk_table"] = risk
    out["n_scen"] = len(risk)
    out["action_wins"] = int((risk.action < risk.sdot).sum())
    worst = risk.action_vs_sdot_pct.idxmax()
    out["worst_scen"], out["worst_action_pct"] = worst, risk.loc[worst, "action_vs_sdot_pct"]
    wc = risk.cautious_vs_sdot_pct.idxmax()
    out["worst_cautious_scen"], out["worst_cautious_pct"] = wc, risk.loc[wc, "cautious_vs_sdot_pct"]
    out["cautious_wins"] = int((risk.cautious < risk.sdot).sum())
    wh = risk.hold_vs_sdot_pct.idxmax()
    out["worst_hold_scen"], out["worst_hold_pct"] = wh, risk.loc[wh, "hold_vs_sdot_pct"]
    wf = risk.full_vs_sdot_pct.idxmax()
    out["worst_full_scen"], out["worst_full_pct"] = wf, risk.loc[wf, "full_vs_sdot_pct"]
    pay = risk.loc[[s for s in PAYMENT if s in risk.index]]
    out["full_regret_max"] = pay.full_regret.max()
    out["full_regret_max_pct"] = 100 * (pay.full / pay.best - 1).max()
    out["action_regret_max"] = pay.action_regret.max()

    # How drivers react to price (headline fit) and the March 2024 check
    fs = _read(root, "results/fit/fit_summary.csv")
    fs = fs[fs.scenario == "headline"]
    b0 = fs[fs.param == "beta0"].iloc[0]
    out["elasticity"], out["elasticity_lo"], out["elasticity_hi"] = b0["mean"], b0["lo90"], b0["hi90"]
    by_area = fs[fs.param == "beta_ap"].groupby("area")["mean"].mean().sort_values()
    out["most_area"], out["most_e"] = by_area.index[0], by_area.iloc[0]
    out["least_area"], out["least_e"] = by_area.index[-1], by_area.iloc[-1]
    did = Path(root) / "results/march2024/did.csv"
    pred = Path(root) / "results/march2024/model_prediction.csv"
    if did.exists() and pred.exists():
        d = pd.read_csv(did)
        out["march_obs_pct"] = float(d.loc[d.spec.str.startswith("A"), "pct_change"].iloc[0])
        mp = pd.read_csv(pred)
        out["march_model_pct"] = float(mp.loc[mp.scenario == "headline", "pct_change"].iloc[0])

    # Value of being less wrong
    voi = _read(root, "results/decision/value_of_information.csv")
    v = voi[["now", "beta_known", "theta_known", "all_known"]].sum() / n
    out["voi_beta"], out["voi_theta"], out["voi_all"] = v.now - v.beta_known, v.now - v.theta_known, v.now - v.all_known
    out["voi_all_pct"] = 100 * (1 - v.all_known / v.now)
    # Counting who pays: if a count told us which payment scenario is true, the action could use that scenario's
    # best rate everywhere. Its worth = the action's extra loss over that best, averaged over the payment scenarios
    # (equal weights) and in the least favourable one.
    out["count_worth_mean"] = pay.action_regret.mean()
    out["count_worth_max"] = pay.action_regret.max()
    out["count_worth_pct"] = 100 * (pay.action_regret / pay.action).mean()
    rev = Path(root) / "results/extra_checks/revenue.csv"
    if rev.exists():
        r = pd.read_csv(rev).set_index("policy")
        out["rev_sdot"] = r.loc["SDOT actual", "revenue_per_week"]
        out["rev_full_pct"] = r.loc["ours r=2", "vs_sdot_pct"]
        out["rev_capped_pct"] = r.loc["ours capped", "vs_sdot_pct"]
    return out


def latest_actions(root="."):
    """The latest 2025 cycle's rates (D63): safe ones move to the model's rate ("act now"); count-first ones move
    partway to the cautious rate now, with the paying shares at which a count would send them to $8 or $1."""
    rob = _read(root, "results/decision/robust.csv")
    last = rob[rob.cycle == rob.cycle.max()].copy()
    last["act"] = np.where(last.verdict.str.startswith("safe"), "act now", "count first")
    last["new_rate"] = np.where(last.act == "act now", last.rate_headline, last.cautious_rate)
    cols = ["zone", "period", "rate_now", "new_rate", "rate_min", "rate_max", "act"]
    thr = Path(root) / "results/decision/payment_thresholds.csv"
    if thr.exists():
        t = pd.read_csv(thr)[["zone", "period", "assumed_paying_pct", "to_8_if_paying_at_most_pct",
                              "to_1_if_paying_at_least_pct", "raise_if_paying_below_pct", "lower_if_paying_above_pct"]]
        last = last.merge(t, on=["zone", "period"], how="left")
        cols += list(t.columns[2:])
    return last[cols].sort_values(["act", "zone", "period"])


def make_figures(root=".", fig_dir="figures"):
    """Plain-language slide figures from the same numbers as the slides: 11_risk.png, 12_value.png, 13_reason.png.
    Returns the risk and value paths (the notebook shows those two)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = numbers(root)
    fig_dir = Path(root) / fig_dir
    fig_dir.mkdir(exist_ok=True)
    ink, body, grey, blue, light, orange = "#14213D", "#4A5568", "#B9B6AC", "#2F6FDE", "#9DBBF0", "#E0782D"
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": body, "xtick.color": body, "ytick.color": ink})

    def label_bars(ax, ys, vals, fmt):
        span = max(abs(v) for v in vals) or 1
        for yi, v in zip(ys, vals):
            ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), yi, fmt(v), va="center",
                    ha="left" if v >= 0 else "right", color=ink, fontsize=12)

    # Reason: our plan and the alternatives, vs SDOT's rule, on 2025
    items = [("Recommended: clear blocks fully,\nthe rest partway", out["action_pct"], blue),
             ("Wait: SDOT's price on the\nuncertain blocks until counted", out["hold_pct"], light),
             ("Model's prices on every block", out["full_pct"], light),
             ("Keep every price unchanged", out["no_change_pct"], grey),
             ("Same model, ignoring drivers\nwho don't pay", out["naive_pct"], orange)]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    y = np.arange(len(items))[::-1]
    vals = [v for _, v, _ in items]
    ax.barh(y, vals, color=[c for _, _, c in items], height=0.6)
    ax.axvline(0, color=ink, lw=1.5)
    label_bars(ax, y, vals, lambda v: "0%" if round(v) == 0 else f"{v:+.0f}%".replace("-", "−"))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%".replace("-", "−")))
    ax.set_yticks(y, [k for k, _, _ in items])
    lo, hi = min(vals + [0]), max(vals + [0])
    ax.set_xlim(lo - 0.25 * (hi - lo) - 1, hi + 0.25 * (hi - lo) + 1)
    ax.set_xlabel("Time blocks spend too full or too empty, vs SDOT's rule (2025)")
    ax.text(0, len(items) - 0.35, " SDOT's rule = 0", color=body, fontsize=11, va="bottom")
    fig.tight_layout()
    fig.savefig(fig_dir / "13_reason.png", bbox_inches="tight")
    plt.close(fig)

    # Risk: our plan vs changing every price, in every "what if" case
    r = out["risk_table"].sort_values("action_vs_sdot_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=150)
    y = np.arange(len(r)) * 1.1
    ax.barh(y + 0.28, r.action_vs_sdot_pct, height=0.27, color=blue, label="Recommended: clear blocks fully, the rest partway")
    ax.barh(y, r.hold_vs_sdot_pct, height=0.27, color=light, label="Wait: SDOT's price on uncertain blocks until counted")
    ax.barh(y - 0.28, r.full_vs_sdot_pct, height=0.27, color=grey, label="Change every price fully now")
    ax.axvline(0, color=ink, lw=1.5)
    ax.set_yticks(y, [LABEL.get(s, s) for s in r.index])
    ax.set_xlabel("Time blocks spend too full or too empty, vs SDOT's rule\n(left of 0 = better than SDOT)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.6, 1.0), ncol=1, frameon=False, fontsize=11)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%".replace("-", "−")))
    fig.tight_layout()
    fig.savefig(fig_dir / "11_risk.png", bbox_inches="tight")
    plt.close(fig)

    # Value: what learning each thing is worth
    items = [("Count how many cars are really parked", out["count_worth_mean"], orange),
             ("Know everything in the model exactly", out["voi_all"], grey),
             ("Know drivers' price sensitivity exactly", out["voi_beta"], grey)]
    fig, ax = plt.subplots(figsize=(8.2, 3.4), dpi=150)
    y = np.arange(len(items))[::-1]
    vals = [v for _, v, _ in items]
    ax.barh(y, vals, color=[c for _, _, c in items], height=0.6)
    label_bars(ax, y, vals, lambda v: f"{v:,.0f}")
    ax.set_yticks(y, [k for k, _, _ in items])
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("Space-hours a week brought back into the 70–85% target")
    fig.tight_layout()
    fig.savefig(fig_dir / "12_value.png", bbox_inches="tight")
    plt.close(fig)
    return fig_dir / "11_risk.png", fig_dir / "12_value.png"


if __name__ == "__main__":
    o = numbers()
    for k, v in o.items():
        if k != "risk_table":
            print(f"{k:>22}: {v:,.1f}" if isinstance(v, float) else f"{k:>22}: {v}")
    print(o["risk_table"].round(1).to_string())
    print(latest_actions().to_string(index=False))
    print(make_figures())
