"""Plotly chart helpers for Mars Shot X – NeuroLens."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import COLORS


CLASS_PALETTE = [COLORS["purple"], COLORS["cyan"], "#6C78FF", "#B87AFF"]


def distribution_chart(counts: dict[str, int]):
    """Return a horizontal class distribution chart."""
    frame = pd.DataFrame(
        {"Class": list(counts.keys()), "Images": list(counts.values())}
    )
    figure = go.Figure(
        go.Bar(
            x=frame["Images"],
            y=frame["Class"],
            orientation="h",
            marker=dict(
                color=CLASS_PALETTE[: len(frame)],
                line=dict(width=0),
            ),
            text=[f"{v:,}" for v in frame["Images"]],
            textposition="outside",
            textfont=dict(color=COLORS["text"]),
            hovertemplate="<b>%{y}</b><br>%{x:,} images<extra></extra>",
        )
    )
    max_val = max(counts.values()) if counts else 1
    figure.update_layout(
        height=330,
        margin=dict(l=10, r=50, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, max_val * 1.18],
            gridcolor="#292B3B",
            tickfont=dict(color=COLORS["muted"]),
        ),
        yaxis=dict(tickfont=dict(color=COLORS["text"]), autorange="reversed"),
        showlegend=False,
    )
    return figure


def donut_distribution_chart(counts: dict[str, int]):
    """Return a donut chart illustrating dataset class share."""
    figure = go.Figure(
        go.Pie(
            labels=list(counts.keys()),
            values=list(counts.values()),
            hole=0.62,
            marker=dict(
                colors=CLASS_PALETTE[: len(counts)],
                line=dict(color=COLORS["background"], width=2),
            ),
            textinfo="percent",
            textfont=dict(color=COLORS["text"], size=12),
            hovertemplate="<b>%{label}</b><br>%{value:,} images (%{percent})<extra></extra>",
        )
    )
    total = sum(counts.values())
    figure.update_layout(
        height=330,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.12,
            xanchor="center",
            x=0.5,
            font=dict(color=COLORS["muted"]),
        ),
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br>images",
                x=0.5,
                y=0.5,
                font=dict(size=16, color=COLORS["text"]),
                showarrow=False,
            )
        ],
    )
    return figure


def split_distribution_chart(split_counts: dict[str, dict[str, int]]):
    """Return a grouped bar chart showing Train / Validation / Test counts."""
    figure = go.Figure()
    split_colors = [COLORS["purple"], COLORS["cyan"], "#6C78FF"]
    for idx, (split_name, class_map) in enumerate(split_counts.items()):
        figure.add_trace(
            go.Bar(
                name=split_name,
                x=list(class_map.keys()),
                y=list(class_map.values()),
                marker=dict(color=split_colors[idx % len(split_colors)]),
                text=[f"{v:,}" for v in class_map.values()],
                textposition="outside",
                textfont=dict(color=COLORS["muted"], size=11),
                hovertemplate=f"<b>{split_name}</b> · %{{x}}: %{{y:,}}<extra></extra>",
            )
        )
    figure.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(color=COLORS["text"])),
        yaxis=dict(gridcolor="#292B3B", tickfont=dict(color=COLORS["muted"])),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=COLORS["muted"]),
        ),
    )
    return figure


def probability_chart(probabilities: dict[str, float]):
    """Return a probability bar chart."""
    labels = list(probabilities.keys())
    values = [probabilities[label] * 100 for label in labels]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=CLASS_PALETTE[: len(labels)],
                line=dict(width=0),
            ),
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            textfont=dict(color=COLORS["text"]),
            hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        height=300,
        margin=dict(l=10, r=55, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 108],
            gridcolor="#292B3B",
            tickfont=dict(color=COLORS["muted"]),
            ticksuffix="%",
        ),
        yaxis=dict(tickfont=dict(color=COLORS["text"]), autorange="reversed"),
        showlegend=False,
    )
    return figure


def confusion_matrix_chart(matrix: np.ndarray | list[list[int]], labels: list[str]):
    """Return a confusion matrix heatmap."""
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale=[
                [0, "#11121D"],
                [0.35, "#3C2268"],
                [0.7, "#9B5CFF"],
                [1, "#42E8E0"],
            ],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF"),
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    figure.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title=dict(text="Predicted Class", font=dict(color=COLORS["muted"])),
            tickfont=dict(color=COLORS["text"]),
            side="bottom",
        ),
        yaxis=dict(
            title=dict(text="True Class", font=dict(color=COLORS["muted"])),
            tickfont=dict(color=COLORS["text"]),
            autorange="reversed",
        ),
    )
    return figure


def training_history_chart(history: dict[str, list[float]]):
    """Return accuracy and loss curves from the saved training history."""
    epochs = list(range(1, len(history.get("accuracy", [])) + 1))
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Accuracy", "Loss"),
        horizontal_spacing=0.12,
    )
    if "accuracy" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100 for v in history["accuracy"]],
                name="Train Acc",
                mode="lines+markers",
                line=dict(color=COLORS["purple"], width=3),
                marker=dict(size=8),
            ),
            row=1,
            col=1,
        )
    if "val_accuracy" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100 for v in history["val_accuracy"]],
                name="Val Acc",
                mode="lines+markers",
                line=dict(color=COLORS["cyan"], width=3),
                marker=dict(size=8),
            ),
            row=1,
            col=1,
        )
    if "loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["loss"],
                name="Train Loss",
                mode="lines+markers",
                line=dict(color=COLORS["purple"], width=3, dash="dot"),
                marker=dict(size=8),
            ),
            row=1,
            col=2,
        )
    if "val_loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["val_loss"],
                name="Val Loss",
                mode="lines+markers",
                line=dict(color=COLORS["cyan"], width=3, dash="dot"),
                marker=dict(size=8),
            ),
            row=1,
            col=2,
        )
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["muted"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.26,
            xanchor="center",
            x=0.5,
            font=dict(color=COLORS["muted"]),
        ),
    )
    fig.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#292B3B", tickfont=dict(color=COLORS["muted"]))
    fig.update_yaxes(gridcolor="#292B3B", tickfont=dict(color=COLORS["muted"]))
    fig.update_yaxes(ticksuffix="%", row=1, col=1)
    for ann in fig.layout.annotations:
        ann.font.color = COLORS["text"]
    return fig
