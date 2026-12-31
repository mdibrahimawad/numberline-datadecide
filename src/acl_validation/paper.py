"""Build ACL tables and figures from the audited records. Run from repository root."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

ROOT = Path("results/acl_validation")
OUT = Path("paper/acl/validated")
SIZES = ("300M", "1B")
COLORS = ("#135e83", "#b44921")
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#718394",
        "axes.labelcolor": "#172b40",
    }
)


def rows(path, **where):
    with (ROOT / path).open() as f:
        return [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())
        ]


def one(path, **where):
    (r,) = rows(path, **where)
    return r


def save(fig, name):
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=200)
    plt.close(fig)


def associations():
    recipes = rows("evidence/recipes.csv")
    assert len(recipes) == 25
    x = np.array([float(r["alpha_ols"]) for r in recipes])
    share = np.array([float(r["starcoder"]) for r in recipes])
    assert all(
        bool(int(r["stackexchange_paths"])) == bool(int(r["starcoder_paths"]))
        for r in recipes
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), sharey=True)
    table = []
    for ax, fmt in zip(axes, ["spaced", "joined", "prose"]):
        y = np.array([float(r[fmt]) for r in recipes])
        z = np.column_stack((np.ones_like(x), share))
        targets = np.column_stack((x, y))
        residual = targets - z @ np.linalg.lstsq(z, targets, rcond=None)[0]
        estimates = [
            np.corrcoef(x, y)[0, 1],
            np.corrcoef(share, y)[0, 1],
            np.corrcoef(residual.T)[0, 1],
        ]
        r = one("evidence/associations.csv", format=fmt, subset="all")
        np.testing.assert_allclose(
            estimates,
            [float(r[k]) for k in ["alpha_r", "share_r", "partial_alpha"]],
            atol=1e-8,
        )
        table.append([fmt.title(), *estimates])
        for i, mask in enumerate((share == 0, share > 0)):
            ax.scatter(
                x[mask],
                y[mask],
                s=22,
                c=COLORS[i],
                marker="oD"[i],
                edgecolors="white",
                linewidth=0.45,
            )
        ax.set_title(fmt.title(), weight="bold")
        ax.set_xlabel("Frequency slope α")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Compression β")
    save(fig, "recipes")
    return table


def interval(v):
    a = np.asarray(v, dtype=float)
    h = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return np.array([a.mean(), a.mean() - h, a.mean() + h])


def forest(ax, entries, title, label):
    ax.axvline(0, lw=0.9, color="#64798a", ls="--")
    ax.set_yticks(range(len(entries)), [r[0] for r in entries])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(entries) - 0.55, -0.45)
    ax.set_title(title, weight="bold", loc="left", fontsize=10)
    ax.set_xlabel(label)
    for i, (_, size, v) in enumerate(entries):
        m, lo, hi = interval(v)
        color = COLORS[SIZES.index(size)]
        ax.plot([lo, hi], [i, i], color=color, lw=1.6)
        ax.scatter(m, i, color=color, s=27, zorder=3)
        ax.scatter(
            v,
            np.full(len(v), i + 0.21),
            s=12,
            facecolor="none",
            edgecolor=color,
            linewidth=0.8,
        )


def training():
    data = []
    panels = [[], []]
    for size, contrast, name in [
        ("300M", "joined-spaced", "Spaced"),
        ("300M", "joined-semi", "Semicolon"),
        ("1B", "joined-spaced", "Spaced"),
    ]:
        where = dict(size=size, label=contrast, fmt="eq")
        records = rows("training/pairs.csv", **where)
        assert (
            len(set(r["seed"] for r in records))
            == len(records)
            == (5 if size == "300M" else 3)
        )
        row = [size, name, len(records)]
        for panel, key in zip(panels, ["beta", "p3"]):
            v = [float(r[key]) for r in records]
            r = one("training/summary.csv", metric=key, **where)
            np.testing.assert_allclose(
                interval(v), [float(r[k]) for k in ["mean", "lo", "hi"]]
            )
            panel.append((size + " / " + name, size, v))
            row.extend(interval(v))
        data.append(row)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.15))
    for ax, entries, title, label in zip(
        axs,
        panels,
        ["A   Compression", "B   Three-digit position"],
        ["Change in β", "Change in P3"],
    ):
        forest(ax, entries, title, label)
    save(fig, "training")
    return data


def diagnostic():
    data = []
    panels = [[], []]
    for i, (folder, stem, conditions) in enumerate(
        [
            ("frozen", "full", ["matched", "ordinary"]),
            ("review_controls", "public", ["equal", "split"]),
        ]
    ):
        for size in SIZES:
            report = json.loads(
                (ROOT / "runpod" / folder / f"{stem}_{size}.json").read_text()
            )
            for condition in conditions:
                r = (
                    report[condition]
                    if i
                    else report["contrasts"][condition]["B_difference"]
                )
                v = r["seeds"]
                assert len(v) == 5
                np.testing.assert_allclose(
                    interval(v), [r["mean"], *r["ci95"]], atol=1e-9
                )
                panels[i].append((size + " / " + condition, size, v))
                data.append(["BT"[i], size, condition, *interval(v)])
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.55))
    forest(axs[0], panels[0], "A   Boundary contrast", "Difference in B")
    forest(axs[1], panels[1], "B   Token-count control", "Difference in J(3), called T")
    save(fig, "boundary")
    return data


def semantic():
    from src.acl_validation.verify_semantic import verify

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), sharey=True)
    checks = ["plain", "delimited", "joined_single", "joined_pair", "stable_single", "stable_pair"]
    lines = []
    for i, (key, model) in enumerate(verify().items()):
        size, arm = key.split("_", 1)
        name = size + (" reduced" if arm == "no_code" else " full")
        both = []
        for ax, panel in zip(axes, ("main", "replication")):
            r = model["panels"][panel]
            both.append(100 * r["switch_both_correct"])
            ax.scatter([100*r["checks"][k] for k in checks], np.arange(6)+(i-1.5)*.17,
                       marker="o" if i < 2 else "D", color=COLORS[i % 2], s=16, label=name)
        numbers = [100 * model["mean_answer_mass"], *both]
        lines.append(" & ".join([name] + [f"{x:.1f}" for x in numbers] +
                                [f"{x*1000:.3f}" for x in model["adjusted_ci"]]) + r" \\")
    for ax, title in zip(axes, ("Main", "Replication")):
        ax.set(title=title, xlim=(46, 62), xticks=[50, 55, 60], xlabel="Accuracy (%)")
        ax.axvline(50, color="#bbc6cd", zorder=0)
        ax.axvline(60, color="#172b40", ls="--", lw=1)
    axes[0].set_yticks(range(6), ["Plain", "Delimited", "Joined single", "Joined pair", "Stable single", "Stable pair"])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(OUT / "semantic.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "semantic.png", dpi=200)
    plt.close(fig)
    (OUT / "semantic_rows.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    semantic()
    for name, table in [
        ("associations", associations()),
        ("training", training()),
        ("boundary", diagnostic()),
    ]:
        lines = [
            " & ".join(f"${x:.3f}$" if isinstance(x, float) else str(x) for x in row)
            + r" \\"
            for row in table
        ]
        (OUT / (name + "_rows.tex")).write_text("\n".join(lines) + "\n")
    cross = one(
        "geometry/corpus_summary.csv", subset="included", metric="beta", dropped=""
    )
    counts = [
        one(
            "geometry/paired_summary.csv",
            mode="filtered",
            metric=k,
            threshold="1",
            rule="own",
        )
        for k in ["beta", "p3"]
    ]
    values = dict(
        CorpusR=f"{float(cross['pearson']):.3f}",
        CorpusN=cross["n"],
        HigherBeta=counts[0]["positive"],
        LowerPosition=counts[1]["negative"],
        CompletePairs=counts[0]["valid"],
    )
    assert counts[0]["valid"] == counts[1]["valid"]
    (OUT / "values.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in values.items())
    )


if __name__ == "__main__":
    main()
