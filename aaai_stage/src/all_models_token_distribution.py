"""Plot standalone-numeral token lengths for the 23 geometry models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from src.all_models_layer_ci_figures import MODELS, ROOT
from utils.prompts import default_interval


OUT = ROOT / "results/geometry/tokenization_controls/all_23_models"
COLORS = ("#2A9DCC", "#E3A51A", "#31A878", "#7353A6")


def _config(relative: str) -> dict:
    payload = json.loads((ROOT / "results/geometry" / relative).read_text())
    return payload.get("config", {}) or payload["runs"][0]["config"]


def _tokenizer(config: dict):
    model = config["model_name"]
    if model == "cerebras/btlm-3b-8k-base":
        model = "gpt2"  # Saved BTLM diagnostics exactly match GPT-2 token IDs.
    kwargs = {
        "revision": config.get("model_revision"),
        "trust_remote_code": config.get("trust_remote_code", False),
        "use_fast": config.get("tokenizer_use_fast", True),
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    try:
        return AutoTokenizer.from_pretrained(model, **kwargs)
    except ImportError:
        path = hf_hub_download(
            model,
            "tokenizer.json",
            revision=config.get("model_revision"),
        )
        return PreTrainedTokenizerFast(tokenizer_file=path)


def main() -> None:
    rows = []
    for label, relative, _panel in MODELS:
        tokenizer = _tokenizer(_config(relative))
        print(f"[tokenization] {label}: {type(tokenizer).__name__}")
        for group in range(1, 5):
            for number in default_interval(group):
                rows.append(
                    {
                        "model": label,
                        "group": group,
                        "number": number,
                        "tokens": len(
                            tokenizer(
                                str(number), add_special_tokens=False
                            ).input_ids
                        ),
                    }
                )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "target_token_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for label, _relative, _panel in MODELS:
        for group in range(1, 5):
            values = np.array(
                [
                    row["tokens"]
                    for row in rows
                    if row["model"] == label and row["group"] == group
                ],
                dtype=float,
            )
            summary.append(
                {
                    "model": label,
                    "group": group,
                    "mean": values.mean(),
                    "sd": values.std(),
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    with (OUT / "target_token_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(8, 3, figsize=(10.4, 19.2), sharex=True, sharey=True)
    rng = np.random.default_rng(42)
    y_max = max(row["tokens"] for row in rows) + 1
    ranges = ("1--40", "80--119", "980--1019", "9980--10019")

    for ax, (label, _relative, _panel) in zip(axes.flat, MODELS):
        for group, color in zip(range(1, 5), COLORS):
            values = np.array(
                [
                    row["tokens"]
                    for row in rows
                    if row["model"] == label and row["group"] == group
                ],
                dtype=float,
            )
            ax.scatter(
                group + rng.uniform(-0.10, 0.10, len(values)),
                values,
                s=12,
                color=color,
                alpha=0.48,
                linewidths=0,
            )
            mean, sd = values.mean(), values.std()
            ax.errorbar(
                group,
                mean,
                yerr=sd,
                fmt="D",
                ms=4.5,
                mfc="white",
                mec="black",
                color="black",
                capsize=3,
                lw=0.9,
                zorder=5,
                label="mean $\\pm$ SD" if label == MODELS[0][0] and group == 1 else None,
            )
            ax.text(
                group,
                min(mean + sd + 0.16, y_max - 0.25),
                rf"$\mu={mean:.2f}$",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_title(label, pad=4)
        ax.set_ylim(0.65, y_max)
        ax.grid(axis="y", color="#D9D9D9", lw=0.45)
        ax.set_xticks(
            range(1, 5),
            [rf"$G_{group}$" + f"\n{span}" for group, span in enumerate(ranges, 1)],
        )
        ax.tick_params(labelbottom=True)
        if label == MODELS[0][0]:
            ax.legend(frameon=False, loc="upper left")
    for ax in axes.flat[len(MODELS) :]:
        ax.remove()

    fig.supylabel("tokens per target numeral", x=0.008)
    fig.supxlabel("magnitude group and target range", y=0.015)
    fig.suptitle(
        "Target-token distributions across numerical magnitude groups",
        y=0.997,
        fontsize=13,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.99,
        top=0.975,
        bottom=0.045,
        hspace=0.38,
        wspace=0.10,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(
            OUT / f"target_token_distributions_23_models.{suffix}",
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
