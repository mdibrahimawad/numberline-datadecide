from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.aaai_figure_style import apply_aaai_style


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "appendix_results" / "control_conditions_examples"


def box(ax, x, y, w, h, face, edge="#444444", radius=0.012, lw=0.8):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    return patch


def section(ax, x, y, w, h, title, header_color, body_color):
    box(ax, x, y, w, h, body_color, lw=1.0)
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.065),
            w,
            0.065,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=header_color,
            edgecolor="none",
            transform=ax.transAxes,
        )
    )
    ax.text(
        x + 0.018,
        y + h - 0.032,
        title,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )


def entry(ax, x, top, title, prompt, control, *, width, separator=True):
    ax.text(
        x,
        top,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.text(
        x,
        top - 0.041,
        prompt,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontfamily="monospace",
        linespacing=1.18,
    )
    ax.text(
        x,
        top - 0.145,
        control,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        style="italic",
        linespacing=1.15,
    )
    if separator:
        ax.plot(
            [x, x + width],
            [top - 0.205, top - 0.205],
            transform=ax.transAxes,
            color="#B7B7B7",
            linewidth=0.55,
        )


def main():
    apply_aaai_style()
    fig = plt.figure(figsize=(7.0, 5.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    box(ax, 0.012, 0.012, 0.976, 0.976, "#F7F7F7", lw=1.2, radius=0.015)

    section(
        ax,
        0.035,
        0.04,
        0.45,
        0.92,
        "Numeral Probes",
        "#F2C38B",
        "#FFF9F2",
    )
    section(
        ax,
        0.515,
        0.04,
        0.45,
        0.92,
        "Token-Matched Nonnumeric Controls",
        "#A8D7E7",
        "#F4FBFD",
    )

    entry(
        ax,
        0.055,
        0.865,
        "Independent contexts",
        "5155=5155, 7374=7374,\n8622=8622, 18=",
        "Baseline numerical geometry under identically\n"
        "distributed random contexts.",
        width=0.41,
    )
    entry(
        ax,
        0.055,
        0.53,
        "Paired contexts",
        "Shared: 4454=4454, 6843=6843,\n"
        "        7995=7995,\n"
        "Targets: 21= | 82= | 996= | 10002=",
        "Controls demonstrations by sharing the same\n"
        "context at matched slots across all groups.",
        width=0.41,
        separator=False,
    )

    entry(
        ax,
        0.535,
        0.865,
        "Random letters, independent",
        "b=b, bz=bz, h=h, qu=",
        "Matches numeral token counts without\nnumerical meaning.",
        width=0.41,
    )
    entry(
        ax,
        0.535,
        0.595,
        "Random letters, paired",
        "Shared: quz=quz, rh=rh, ad=ad,\n"
        "Targets: iw= | to= | luz= | ziz=",
        "Controls both target token count and\nbetween-group context.",
        width=0.41,
    )
    entry(
        ax,
        0.535,
        0.325,
        "Related words",
        "blue=blue, yellow=yellow,\n"
        "yellow red=yellow red, black=",
        "Uses semantically related nonnumeric tokens\n"
        "while matching target token count.",
        width=0.41,
        separator=False,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=400)
    plt.close(fig)
    assert OUTPUT.with_suffix(".pdf").is_file()


if __name__ == "__main__":
    main()
