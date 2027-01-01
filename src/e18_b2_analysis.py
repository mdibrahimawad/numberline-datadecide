"""E18 Stage B2: final analysis of the 9 data arms x 2 seeds (plus the pilot's code and control runs).

Default replay uses the historical E18 report and its four differing seed-zero sidecars.
Other sidecars were unchanged at consolidation. Pass the later report explicitly
to analyse(report) to use current-path sidecars for a separate sensitivity check.

    python -m src.e18_b2_analysis            # -> results/e18/b2_final.json + results/e18/figures/fig_b2_*.png

What it computes (rules from experiments/E18_code_causes/PREREG_B.md and PREREG_C3_D1_B10.md):
- E = beta_eq(arm, seed s) - beta_eq(control, seed s) at the end of training, for each arm and seed;
- the verdict: reproduces if E >= 0.5 * E_code in both seeds (and > 0), removes if E <= 0.25 * E_code in both,
  partial otherwise (E_code = mean code effect over the two seeds);
- the alpha test: Spearman rho between the arms' mean E and their mean change in mixture alpha (OLS and MLE);
  pre-registered "alpha explains it" needs rho >= 0.6 AND text_codemix reproducing;
- a seed bootstrap of each arm's mean E (resampling the two seeds of arm and control), for an interval;
- the same for prose beta (descriptive).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "e18"
FIG = RES / "figures"

ARMS = ["code", "code_resample", "code_nospecial", "text_shuffle", "code_names", "text_eq", "synth_count",
        "math", "synth_ops", "text_codemix"]
LABEL = {"code": "Code (pilot)", "code_resample": "Code, numbers randomised",
         "code_nospecial": "Code, no powers of 2", "text_shuffle": "Text, numbers shuffled",
         "code_names": "Code, numbers removed", "text_eq": "Text, numbers as name=n",
         "synth_count": "Counting sentences", "math": "Math web text", "synth_ops": "Arithmetic sentences",
         "text_codemix": "Text with code's numbers"}
CODE_LAYOUT = {"code", "code_resample", "code_nospecial", "code_names"}
SEEDS = (0, 1)
TAGS = ("t000", "t033", "t066", "t100")
BLUE, GREY, INK, INK2, GRID = "#257de0", "#a3a3a3", "#191919", "#666666", "#e6e6e6"


def verdict(effects: list[float], e_code: float) -> str:
    """Pre-registered rule, both seeds."""
    if all(e >= 0.5 * e_code and e > 0 for e in effects):
        return "reproduces"
    if all(e <= 0.25 * e_code for e in effects):
        return "removes"
    return "partial"


def _final(run: dict, fmt: str) -> float:
    v = run["evals"]["t100"].get(fmt, float("nan"))
    return float(v) if v is not None else float("nan")


def analyse(report: dict | None = None) -> dict:
    from scipy.stats import spearmanr

    historical = report is None
    archive = ROOT / "archive/branch-variants/E18/results/e18"
    if historical:
        import hashlib
        raw = (archive / "b_report.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "eaf247ba726816c521601643b9653c1adf00be62f0f713c6f815a8f8197e7e16":
            raise ValueError("Historical E18 B2 report changed")
        report = json.loads(raw)

    def mixture(arm, seed):
        changed = seed == 0 and arm in {"control", "code", "code_resample", "text_shuffle"}
        folder = archive if historical and changed else RES
        return json.loads((folder / "b" / f"data_{arm}_s{seed}.json").read_text())["alpha_mix"]

    runs = report["runs"]
    ctrl = {s: runs[f"control_s{s}"] for s in SEEDS}
    alpha = {s: mixture("control", s) for s in SEEDS}
    rows = {}
    for arm in ARMS:
        e_eq = [_final(runs[f"{arm}_s{s}"], "eq") - _final(ctrl[s], "eq") for s in SEEDS]
        e_pr = [_final(runs[f"{arm}_s{s}"], "prose") - _final(ctrl[s], "prose") for s in SEEDS]
        d_ols, d_mle = [], []
        for s in SEEDS:
            a = mixture(arm, s)
            d_ols.append(a["alpha_ols"] - alpha[s]["alpha_ols"])
            d_mle.append(a["alpha_mle"] - alpha[s]["alpha_mle"])
        traj = {f"s{s}": {t: runs[f"{arm}_s{s}"]["evals"][t]["eq"] for t in TAGS} for s in SEEDS}
        rows[arm] = {"label": LABEL[arm], "code_layout": arm in CODE_LAYOUT, "e_eq": e_eq,
                     "e_eq_mean": float(np.mean(e_eq)), "e_prose": e_pr,
                     "e_prose_mean": float(np.nanmean(e_pr)) if np.isfinite(e_pr).any() else None,
                     "d_alpha_ols": float(np.mean(d_ols)), "d_alpha_mle": float(np.mean(d_mle)),
                     "beta_eq_trajectory": traj}
    e_code = rows["code"]["e_eq_mean"]
    for r in rows.values():
        r["verdict"] = verdict(r["e_eq"], e_code)
        r["ratio_to_code"] = r["e_eq_mean"] / e_code
    # seed bootstrap of the mean effect: draw arm seed and control seed independently, twice
    rng = np.random.default_rng(0)
    for arm, r in rows.items():
        arm_b = np.array([_final(runs[f"{arm}_s{s}"], "eq") for s in SEEDS])
        ctl_b = np.array([_final(ctrl[s], "eq") for s in SEEDS])
        boot = [np.mean(rng.choice(arm_b, 2)) - np.mean(rng.choice(ctl_b, 2)) for _ in range(4000)]
        r["e_eq_boot_range"] = [float(np.min(boot)), float(np.max(boot))]
    means = [rows[a]["e_eq_mean"] for a in ARMS]
    rho_ols = spearmanr(means, [rows[a]["d_alpha_ols"] for a in ARMS])
    rho_mle = spearmanr(means, [rows[a]["d_alpha_mle"] for a in ARMS])
    alpha_test = {"rho_ols": float(rho_ols.statistic), "p_ols": float(rho_ols.pvalue),
                  "rho_mle": float(rho_mle.statistic), "p_mle": float(rho_mle.pvalue),
                  "text_codemix_reproduces": rows["text_codemix"]["verdict"] == "reproduces"}
    alpha_test["alpha_explains"] = bool(max(alpha_test["rho_ols"], alpha_test["rho_mle"]) >= 0.6
                                        and alpha_test["text_codemix_reproduces"])
    seed_noise = float(abs(_final(ctrl[0], "eq") - _final(ctrl[1], "eq")))
    trajectories = {f"s{s}": [ctrl[s]["evals"][t]["eq"] for t in TAGS] for s in SEEDS}
    return {"control_trajectory": trajectories, "e_code": e_code, "bars": {"reproduces": 0.5 * e_code, "removes": 0.25 * e_code},
            "control_beta_eq": [_final(ctrl[s], "eq") for s in SEEDS],
            "control_seed_difference": seed_noise, "arms": rows, "alpha_test": alpha_test}


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

# label offsets (points) per figure, so names do not collide: arm -> (dx, dy, ha)
OFFSETS = {
    "d_alpha_ols": {"code": (5, -11, "left"), "code_nospecial": (5, 4, "left"), "math": (-6, 4, "right"),
                    "synth_ops": (-6, -11, "right"), "text_eq": (6, 5, "left"), "text_shuffle": (-6, 4, "right")},
    "d_alpha_mle": {"code": (-6, -11, "right"), "code_nospecial": (6, 4, "left"), "synth_ops": (-6, -11, "right"),
                    "text_shuffle": (-6, 4, "right"), "code_names": (-6, -4, "right"), "text_eq": (-6, 4, "right")},
    "prose": {"math": (-6, 4, "right"), "synth_count": (6, 7, "left"), "text_eq": (6, -11, "left"),
              "code": (-6, -11, "right"), "code_nospecial": (6, 4, "left"), "code_names": (-6, 5, "right")},
}


def _label(ax, fig_key, arm, xy):
    dx, dy, ha = OFFSETS.get(fig_key, {}).get(arm, (5, 3, "left"))
    ax.annotate(LABEL[arm], xy, xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK2, ha=ha)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(res: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    order = sorted(ARMS, key=lambda a: res["arms"][a]["e_eq_mean"])
    rep = res["bars"]["reproduces"]

    # 1. effect per arm: bar = mean of 2 seeds, dots = seeds
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, a in enumerate(order):
        r = res["arms"][a]
        ax.barh(i, r["e_eq_mean"], height=0.55, color=BLUE if r["code_layout"] else GREY, zorder=2)
        ax.scatter(r["e_eq"], [i, i], s=22, facecolor="white", edgecolor=INK, lw=1.2, zorder=3)
        ax.text(0.52, i, f"{r['e_eq_mean']:+.3f}  {r['verdict']}", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.axvline(rep, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.text(rep + 0.004, -0.9, f"pre-registered bar +{rep:.3f}", fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), [LABEL[a] for a in order], fontsize=9, color=INK)
    ax.set_xlim(-0.1, 0.78)
    ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylim(-1.2, len(order) - 0.5)
    ax.set_xlabel("change in β (eq prompt) vs control, end of training", fontsize=9, color=INK2)
    ax.set_title("Unpredictable numbers raise β: random numbers in code, shuffled numbers in text\n"
                 "bar = mean of 2 seeds, dots = seeds; blue = code layout, grey = no code layout",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    p = FIG / "fig_b2_effects.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)

    # 2. beta_eq over training, small multiples, control in grey
    x = [0, 1 / 3, 2 / 3, 1]
    arms = sorted(ARMS, key=lambda a: -res["arms"][a]["e_eq_mean"])
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, arms):
        for s in SEEDS:
            c = res["control_trajectory"][f"s{s}"]
            ax.plot(x, c, color=GREY, lw=1.5, ls="-" if s == 0 else "--")
            y = [res["arms"][a]["beta_eq_trajectory"][f"s{s}"][t] for t in TAGS]
            ax.plot(x, y, color=BLUE, lw=2, ls="-" if s == 0 else "--", marker="o", ms=3)
        ax.set_title(f"{LABEL[a]}\n{res['arms'][a]['verdict']}", fontsize=8.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    for ax in axes[1]:
        ax.set_xticks(x, ["0", "1/3", "2/3", "all"])
        ax.set_xlabel("share of 300M tokens", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("β (eq prompt)", fontsize=8, color=INK2)
    fig.suptitle("β over continued pretraining: arm (blue) vs control (grey); solid = seed 0, dashed = seed 1",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    p = FIG / "fig_b2_trajectories.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)

    # 3. alpha change vs effect, two panels (OLS, MLE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    at = res["alpha_test"]
    for ax, key, name, rho in ((axes[0], "d_alpha_ols", "α OLS", at["rho_ols"]),
                               (axes[1], "d_alpha_mle", "α MLE", at["rho_mle"])):
        for a in ARMS:
            r = res["arms"][a]
            ax.scatter(r[key], r["e_eq_mean"], s=40, color=BLUE if r["code_layout"] else GREY,
                       edgecolor="white", lw=1.5, zorder=3)
            _label(ax, key, a, (r[key], r["e_eq_mean"]))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_xlabel(f"change in mixture {name} vs control", fontsize=9, color=INK2)
        ax.set_title(f"{name}: Spearman ρ = {rho:.2f}", fontsize=10, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_ylabel("change in β (eq), mean of 2 seeds", fontsize=9, color=INK2)
    fig.suptitle("Changing α does not move β (pre-registered bar: ρ ≥ 0.6)", fontsize=10.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    p = FIG / "fig_b2_alpha_vs_effect.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)

    # 4. eq effect vs prose effect
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for a in ARMS:
        r = res["arms"][a]
        if r["e_prose_mean"] is None or not np.isfinite(r["e_prose_mean"]):
            continue
        ax.scatter(r["e_eq_mean"], r["e_prose_mean"], s=40, color=BLUE if r["code_layout"] else GREY,
                   edgecolor="white", lw=1.5, zorder=3)
        _label(ax, "prose", a, (r["e_eq_mean"], r["e_prose_mean"]))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("change in β, eq prompt (x=n lists)", fontsize=9, color=INK2)
    ax.set_ylabel("change in β, plain-English prompt", fontsize=9, color=INK2)
    ax.set_title("Code acts on the packed format only; shuffled text acts on both\n"
                 "(arithmetic sentences left out: the model stops copying in prose)",
                 fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    p = FIG / "fig_b2_eq_vs_prose.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    return out


def main() -> int:
    res = analyse()
    (RES / "b2_final.json").write_text(json.dumps(res, indent=1))
    for p in figures(res):
        print(f"[e18-b2] wrote {p.relative_to(ROOT)}")
    for a in sorted(ARMS, key=lambda a: -res["arms"][a]["e_eq_mean"]):
        r = res["arms"][a]
        print(f"{r['label']:28s} E {r['e_eq'][0]:+.3f} {r['e_eq'][1]:+.3f} mean {r['e_eq_mean']:+.3f} "
              f"{r['verdict']:10s} dα_OLS {r['d_alpha_ols']:+.3f} dα_MLE {r['d_alpha_mle']:+.3f}")
    print("alpha test:", res["alpha_test"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
