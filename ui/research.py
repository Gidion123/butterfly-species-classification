"""Explore recorded CNN training and validation results."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import research
from ui import theme


def training_tab() -> None:
    primary, accent, _ = theme.palette()["series"]
    st.subheader("Comparing three training runs")
    runs = research.EXPERIMENTS
    fig = go.Figure()
    for metric, label, color in [
        ("val_accuracy", "Validation", primary),
        ("train_accuracy", "Training", accent),
    ]:
        fig.add_bar(
            x=runs["configuration"],
            y=runs[metric],
            name=label,
            marker_color=color,
            texttemplate="%{y:.2%}",
            textposition="outside",
            hovertemplate="%{x}<br>" + label + " accuracy %{y:.2%}<extra></extra>",
        )
    fig.update_layout(
        title="Accuracy at each run’s best validation epoch",
        yaxis_title="Accuracy",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 0.95],
        barmode="group",
        bargap=0.3,
        bargroupgap=0.08,
    )
    theme.chart(fig, 400)
    st.caption(
        "K3 reached 81.23% validation accuracy and 76.34% training accuracy at epoch 66. "
        "Dropout and augmentation make training examples harder to classify."
    )
    st.divider()
    learning_curves()
    training_notes()


def learning_curves() -> None:
    colors = theme.palette()
    selected_runs = st.multiselect(
        "Training runs",
        list(research.HISTORY),
        default=["K2 Deeper + BatchNorm", "K3 LR Scheduling"],
        help="K2 and K3 share the same convolutional backbone.",
    )
    view = st.radio(
        "Learning curves", ["Validation accuracy", "Training vs validation"], horizontal=True
    )
    if not selected_runs:
        st.info("Select at least one training run to show its learning curve.")
    else:
        fig = go.Figure()
        for index, run in enumerate(selected_runs):
            history = research.HISTORY[run]
            epochs = list(range(1, len(history["val"]) + 1))
            color = colors["series"][index]
            fig.add_scatter(
                x=epochs,
                y=history["val"],
                mode="lines",
                name=f"{run} · validation",
                line={"color": color, "width": 2.2, "dash": ["solid", "dash", "dashdot"][index]},
                hovertemplate="Epoch %{x}<br>Validation accuracy %{y:.2%}<extra>"
                + run
                + "</extra>",
            )
            if view == "Training vs validation":
                fig.add_scatter(
                    x=epochs,
                    y=history["train"],
                    mode="lines",
                    name=f"{run} · training",
                    line={"color": color, "width": 1.4, "dash": "dot"},
                    opacity=0.75,
                    hovertemplate="Epoch %{x}<br>Training accuracy %{y:.2%}<extra>"
                    + run
                    + "</extra>",
                )
        if "K3 LR Scheduling" in selected_runs:
            for epoch in research.LR_REDUCTION_EPOCHS:
                fig.add_vline(x=epoch, line_width=1, line_dash="dot", line_color=colors["muted"])
            fig.add_annotation(
                x=research.LR_REDUCTION_EPOCHS[0] + 1,
                y=0.03,
                text="Dotted lines mark K3 learning rate reductions",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font={"size": 11},
            )
        fig.update_layout(
            title="Accuracy by epoch",
            xaxis_title="Epoch",
            yaxis_title="Accuracy",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 0.88],
            margin_t=125,
        )
        theme.chart(fig, 460)
        st.caption(
            "K2 validation accuracy fell from 61.77% to 40.54% between epochs 19 and 20, "
            "then recovered to 61.00%. K3 reduced its learning rate six times, starting at epoch 28."
        )


def training_notes() -> None:
    st.markdown("""
| Run | Training configuration | Best validation accuracy | Observation |
| --- | --- | ---: | --- |
| K1 | Baseline CNN | 57.38% | Training accuracy was still rising at epoch 40. |
| K2 | Deeper CNN with batch normalization | 61.77% | Accuracy improved by 4.39 percentage points and varied sharply between epochs. |
| K3 | K2 backbone with 0.6 dropout and `ReduceLROnPlateau` | **81.23%** | Validation accuracy improved by 19.46 percentage points over K2. |

### Network architecture

The final CNN has 475,403 parameters. Training used random rotations, shifts, shear, zoom and horizontal flips. The 128 × 128 input size kept CPU training practical across all three runs.

```text
RGB image (128 × 128 × 3)
  → Conv2D(32)  → BatchNorm → ReLU → MaxPool    (128 → 64)
  → Conv2D(64)  → BatchNorm → ReLU → MaxPool    (64 → 32)
  → Conv2D(128) → BatchNorm → ReLU → MaxPool    (32 → 16)
  → Conv2D(256) → BatchNorm → ReLU → MaxPool    (16 → 8)
  → GlobalAveragePooling2D
  → Dense(256, ReLU) → Dropout(0.6)
  → Dense(75, softmax)
```
""")


def error_analysis_tab() -> None:
    primary, accent, _ = theme.palette()["series"]
    st.subheader("Which species are hardest to identify?")
    group = st.radio("Rank species by recall", ["Highest 10", "Lowest 10"], horizontal=True)
    data = research.HIGHEST_RECALL if group == "Highest 10" else research.LOWEST_RECALL
    data = data.sort_values("recall")
    fig = go.Figure()
    for metric, color in [("recall", primary), ("precision", accent)]:
        fig.add_bar(
            x=data[metric],
            y=data["species"],
            orientation="h",
            name=metric.title(),
            marker_color=color,
            customdata=data["support"],
            texttemplate="%{x:.2f}",
            textposition="outside",
            hovertemplate="%{y}<br>"
            + metric.title()
            + " %{x:.2f}<br>Validation photos %{customdata}<extra></extra>",
        )
    fig.update_layout(
        title="Precision and recall by species",
        xaxis_title="Score",
        barmode="group",
        xaxis_range=[0, 1.15],
    )
    theme.chart(fig, 490)
    if group == "Highest 10":
        st.caption(
            "The model identified every validation image of Julia, Zebra Long Wing and Paper Kite. Hover over a bar to see the sample size."
        )
    else:
        st.caption(
            "These species each had 15–19 validation images. Copper Tail had the lowest recall at 0.42."
        )

    st.markdown("""
### Why Blue Morpho is easy to miss

Blue Morpho had 0.91 precision and 0.67 recall. The model missed about one in three true examples. A possible explanation is the viewing angle. The underside of the wings is brown, while the upper surface is metallic blue.

### Examples of misclassification
""")
    st.dataframe(
        pd.DataFrame(
            research.CONFUSION_PAIRS,
            columns=["Actual species", "Predicted species", "Shared visual features"],
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("""
### Limits of the experiment

- The CNN learned from scratch with roughly 69 training images per species on average.
- Resizing to 128 × 128 pixels can remove fine details that distinguish similar wings.
- K3 changed dropout and the learning rate schedule together. The experiment cannot isolate their individual effects.
- The separate test set has no labels. The reported accuracy comes from the validation split.
""")
