from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


OUT = Path(__file__).resolve().parents[1]
BETAS = [(0.5, "compressed"), (1.0, "logarithmic"), (2.0, "expanded")]
COLORSCALE = [
    [0.00, "#4B168C"],
    [0.34, "#963B82"],
    [0.67, "#D26A72"],
    [1.00, "#F0B94B"],
]


def curve(t):
    t = np.asarray(t)[:, None]
    p0 = np.array([-2.1, 0.15, -0.35])
    p1 = np.array([-1.0, 0.85, 1.45])
    p2 = np.array([1.15, -0.85, -1.25])
    p3 = np.array([2.15, 0.25, 1.05])
    return (
        (1 - t) ** 3 * p0
        + 3 * (1 - t) ** 2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )


def positions(beta):
    gaps = beta ** np.arange(3)
    return np.r_[0.0, np.cumsum(gaps) / gaps.sum()]


def representation_position(log_n, beta):
    gaps = beta ** np.arange(3)
    interval = np.minimum(np.floor(log_n - 1).astype(int), 2)
    fraction = log_n - (interval + 1)
    cumulative = np.r_[0.0, np.cumsum(gaps)]
    return (cumulative[interval] + fraction * gaps[interval]) / gaps.sum()


def main():
    assert np.allclose(positions(1.0), [0.0, 1 / 3, 2 / 3, 1.0])
    assert np.allclose(representation_position(np.arange(1.0, 5.0), 0.5), positions(0.5))
    rng = np.random.default_rng(7)
    log_n = np.linspace(1.0, 4.0, 180)
    noise = rng.normal(scale=(0.055, 0.050, 0.055), size=(len(log_n), 3))
    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "scene"}] * 3],
        subplot_titles=[f"<b>β = {beta:g}</b> · {name}" for beta, name in BETAS],
        horizontal_spacing=0.015,
    )

    for col, (beta, _) in enumerate(BETAS, start=1):
        means = curve(representation_position(log_n, beta))
        points = means + noise
        floor = float(points[:, 2].min() - 0.35)
        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=np.full(len(points), floor),
            mode="markers",
            marker={"size": 3.2, "color": "#8A8A8A", "opacity": 0.13},
            hoverinfo="skip",
            showlegend=False,
        ), row=1, col=col)
        fig.add_trace(go.Scatter3d(
            x=means[:, 0], y=means[:, 1], z=means[:, 2],
            mode="lines",
            line={
                "width": 8,
                "color": log_n,
                "colorscale": COLORSCALE,
                "cmin": 1,
                "cmax": 4,
            },
            hoverinfo="skip",
            showlegend=False,
        ), row=1, col=col)
        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2],
            mode="markers",
            marker={
                "size": 3.6,
                "color": log_n,
                "colorscale": COLORSCALE,
                "cmin": 1,
                "cmax": 4,
                "opacity": 0.82,
                "showscale": col == 3,
                "colorbar": {
                    "title": {"text": "log₁₀(N)", "side": "right"},
                    "tickvals": [1, 2, 3, 4],
                    "len": 0.58,
                    "thickness": 15,
                    "x": 1.005,
                },
            },
            text=[f"log₁₀(N)={value:.2f}" for value in log_n],
            hovertemplate="%{text}<br>PC1=%{x:.2f}<br>PC2=%{y:.2f}<br>PC3=%{z:.2f}<extra></extra>",
            showlegend=False,
        ), row=1, col=col)

    camera = {"eye": {"x": 1.45, "y": -1.55, "z": 0.88}}
    axis = {
        "showbackground": True,
        "backgroundcolor": "#FAFAFA",
        "gridcolor": "#E8E8E8",
        "zeroline": False,
        "showticklabels": False,
        "ticks": "",
    }
    for i in range(1, 4):
        fig.update_layout(**{
            f"scene{i}": {
                "xaxis": {**axis, "title": {"text": "PCA axis 1", "font": {"size": 11}}},
                "yaxis": {**axis, "title": {"text": "PCA axis 2", "font": {"size": 11}}},
                "zaxis": {**axis, "title": {"text": "PCA axis 3", "font": {"size": 11}}},
                "camera": camera,
                "aspectmode": "manual",
                "aspectratio": {"x": 1.2, "y": 0.82, "z": 1.0},
            }
        })

    fig.update_layout(
        template="simple_white",
        width=1600,
        height=640,
        margin={"l": 8, "r": 8, "t": 72, "b": 25},
        font={"family": "Times New Roman, Times, serif", "size": 16, "color": "#111111"},
        showlegend=False,
        paper_bgcolor="white",
    )

    html = OUT / "html" / "architecture" / "pca_3d_beta_geometry.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html, include_plotlyjs=True, config={"displayModeBar": False, "responsive": True})
    print(html)


if __name__ == "__main__":
    main()
