"""Figure 2: layer selection, selected-layer geometry, and PC1 number line."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.aaai_figure_style import apply_aaai_style  # noqa: E402

PAYLOAD = (
    ROOT
    / "results/manifold_geometry/falcon_rw_1b_six_seed_pca123_direct"
    / "manifold_geometry_payloads.json"
)
STEM = "figure2_numberline_representation_pipeline"
COLORS = ["#542788", "#9E3D86", "#D6606D", "#F1B44C"]


def style() -> None:
    apply_aaai_style()
    mpl.rcParams.update(
        {
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def main() -> None:
    payload = json.loads(PAYLOAD.read_text())[0]
    best = int(payload["best_layer"])
    viz = payload["visualization"]
    coords = np.asarray(viz["coords"], dtype=float)
    answers = np.asarray(viz["answers"], dtype=float)
    groups = np.asarray(viz["groups"], dtype=int)
    order = list(map(int, viz["group_order"]))

    orientation = np.sign(spearmanr(answers, coords[:, 0]).statistic) or 1.0
    coords[:, 0] *= orientation
    means = np.stack([coords[groups == group].mean(axis=0) for group in order])
    pc1_means = means[:, 0]
    assert np.all(np.diff(pc1_means) > 0), "PC1 must increase with magnitude"

    style()
    fig = plt.figure(figsize=(7.0, 5.7))
    grid = fig.add_gridspec(
        2, 6, height_ratios=[1.58, 0.70], hspace=0.18, wspace=0.10
    )

    projection_idx = np.linspace(0, len(coords) - 1, 24, dtype=int)
    limits = [
        (coords[:, dim].min() - 0.7, coords[:, dim].max() + 0.7)
        for dim in range(3)
    ]
    top_axes = []

    def geometry_view(column: int, title: str, elev: float, azim: float) -> None:
        ax = fig.add_subplot(grid[0, column : column + 2], projection="3d")
        top_axes.append(ax)
        plane_x, plane_y = np.meshgrid(
            np.linspace(*limits[0], 2), np.linspace(*limits[1], 2)
        )
        ax.plot_surface(
            plane_x,
            plane_y,
            np.zeros_like(plane_x),
            color="#B9A3CE",
            alpha=0.18,
            shade=False,
            linewidth=0,
        )
        for idx in projection_idx:
            x, y, z = coords[idx]
            ax.plot([x, x], [y, y], [z, 0], color="#666666", lw=0.35, alpha=0.18)
        for group, color in zip(order, COLORS):
            mask = groups == group
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                coords[mask, 2],
                s=18,
                color=color,
                alpha=0.72,
                edgecolor="none",
                depthshade=False,
            )
        for mean, color in zip(means, COLORS):
            ax.scatter(
                [mean[0]],
                [0],
                [0],
                s=48,
                color=color,
                edgecolor="#171717",
                linewidth=0.5,
                depthshade=False,
                zorder=12,
            )
        ax.set(
            xlim=limits[0],
            ylim=limits[1],
            zlim=limits[2],
        )
        ax.set_title(title, y=1.01, pad=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1.22, 0.92, 0.82), zoom=1.03 if column == 2 else 1.0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.98, 0.98, 0.98, 1))
            axis.pane.set_edgecolor((0.88, 0.88, 0.88, 1))
            axis._axinfo["grid"].update(
                color=(0.84, 0.84, 0.84, 0.55), linewidth=0.5
            )
        ax.set_xticks([-8, 0, 6])
        ax.set_yticks([-6, 0, 4])
        ax.set_zticks([-8, 0, 6])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(labelsize=9, pad=0)
        label_positions = {
            0: ((0.22, 0.12), (0.84, 0.11), (0.90, 0.46)),
            2: ((0.62, 0.11), (0.16, 0.15), (0.005, 0.46)),
            4: ((0.84, 0.15), (0.31, 0.06), (0.005, 0.46)),
        }
        for text, (x, y) in zip(
            (r"$\mathrm{PC}_1$", r"$\mathrm{PC}_2$", r"$\mathrm{PC}_3$"),
            label_positions[column],
        ):
            ax.text2D(
                x,
                y,
                text,
                transform=ax.transAxes,
                ha="center",
                va="center",
                rotation=90 if text == r"$\mathrm{PC}_3$" else 0,
                fontsize=9,
                clip_on=False,
                zorder=20,
            )

    projection_title = r"$\Pi_{1:3}$"
    geometry_view(0, rf"(a) {projection_title} (oblique)", 23, -57)
    geometry_view(2, rf"(b) {projection_title} (side)", 15, -112)
    geometry_view(4, rf"(c) {projection_title} (rotated)", 28, 38)

    # (d) Compact projection of the same points onto the PC1 axis.
    ax1 = fig.add_subplot(grid[1, 1:5])
    rng = np.random.default_rng(4)
    for i, (group, color) in enumerate(zip(order, COLORS), start=1):
        mask = groups == group
        ax1.scatter(
            coords[mask, 0],
            rng.normal(0, 0.016, mask.sum()),
            s=19,
            color=color,
            alpha=0.62,
            edgecolor="none",
        )
        ax1.text(
            pc1_means[i - 1],
            0.86,
            rf"$G_{i}$",
            color=color,
            ha="center",
            va="bottom",
            fontsize=9,
            transform=ax1.get_xaxis_transform(),
        )
    ax1.axhline(0, color="#333333", lw=0.8)
    for x_mean, color in zip(pc1_means, COLORS):
        ax1.scatter(
            [x_mean],
            [0],
            marker="D",
            s=62,
            color=color,
            edgecolor="#171717",
            linewidth=0.5,
            zorder=6,
        )
    for i, (left, right) in enumerate(zip(pc1_means[:-1], pc1_means[1:]), start=1):
        y = 0.48
        pad = 0.035 * (right - left)
        ax1.annotate(
            "",
            xy=(right - pad, y),
            xytext=(left + pad, y),
            arrowprops={"arrowstyle": "<->", "color": "#444444", "lw": 0.55},
            xycoords=ax1.get_xaxis_transform(),
        )
        ax1.text(
            (left + right) / 2,
            0.41,
            rf"$\Delta_{i}$",
            ha="center",
            va="top",
            fontsize=9,
            transform=ax1.get_xaxis_transform(),
        )

    ax1.set(
        xlim=(coords[:, 0].min() - 0.5, coords[:, 0].max() + 0.5),
        ylim=(-0.205, 0.085),
    )
    ax1.axis("off")
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.04, top=0.96)
    box = ax1.get_position()
    ax1.set_position([box.x0, box.y0 + 0.11, box.width, box.height - 0.11])
    fig.canvas.draw()

    top_bottom = min(axis.get_position().y0 for axis in top_axes)
    bottom_top = ax1.get_position().y1
    rail_y = bottom_top + 0.58 * (top_bottom - bottom_top)
    center_x = 0.5
    source_xs = []
    for axis in top_axes:
        box = axis.get_position()
        source_x = (box.x0 + box.x1) / 2
        source_xs.append(source_x)
        fig.add_artist(
            FancyArrowPatch(
                (source_x, top_bottom - 0.004),
                (source_x, rail_y),
                transform=fig.transFigure,
                arrowstyle="-",
                color="#777777",
                lw=0.5,
                shrinkA=0,
                shrinkB=0,
                clip_on=False,
            )
        )
    fig.add_artist(
        FancyArrowPatch(
            (source_xs[0], rail_y),
            (source_xs[-1], rail_y),
            transform=fig.transFigure,
            arrowstyle="-",
            color="#777777",
            lw=0.5,
            shrinkA=0,
            shrinkB=0,
            clip_on=False,
        )
    )
    fig.add_artist(
        FancyArrowPatch(
            (center_x, rail_y),
            (center_x, bottom_top + 0.055),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=6,
            color="#555555",
            lw=0.65,
            shrinkA=0,
            shrinkB=0,
            clip_on=False,
        )
    )
    fig.text(
        center_x,
        bottom_top + 0.018,
        r"(d) 1-D projection  $\Pi_1:\;T(x)=v_1^\top h_{\ell^\star}(x)$",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#222222",
    )

    out_pdf = ROOT / "results_aaai/figures/pdf/architecture" / f"{STEM}.pdf"
    out_png = ROOT / "results_aaai/figures/png/architecture" / f"{STEM}.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0)
    fig.savefig(out_png, dpi=900, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    for source, destination in (
        (out_pdf, ROOT / "results_aaai/figures/pdf/all" / out_pdf.name),
        (out_png, ROOT / "results_aaai/figures/png/all" / out_png.name),
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    assert out_pdf.stat().st_size > 10_000 and out_png.stat().st_size > 100_000
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
