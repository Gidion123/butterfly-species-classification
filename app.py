"""Streamlit interface for butterfly identification and CNN evaluation."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lib import butterfly, paths, theme
from PIL import UnidentifiedImageError

st.set_page_config(page_title="Butterfly CNN", layout="wide", initial_sidebar_state="collapsed")
theme.setup()
colors = theme.palette()
primary, accent, _ = colors["series"]


def sample_images():
    if not paths.BUTTERFLY_TRAIN_CSV.is_file() or not paths.BUTTERFLY_TRAIN_DIR.is_dir():
        return [], None

    # A GitHub checkout contains only a subset of the full training catalog.
    catalog = pd.read_csv(paths.BUTTERFLY_TRAIN_CSV)
    available = {photo.name for photo in paths.BUTTERFLY_TRAIN_DIR.glob("*.jpg")}
    catalog = catalog[catalog["filename"].isin(available)]
    if len(catalog) < 8 or not st.button("Try 8 sample images", type="primary"):
        return [], None
    sample = catalog.sample(8)
    images = [
        (name, (paths.BUTTERFLY_TRAIN_DIR / name).read_bytes()) for name in sample["filename"]
    ]
    return images, sample["label"].tolist()


def show_batch_charts(results):
    fig = go.Figure(go.Histogram(x=results["confidence"], nbinsx=20, marker_color=primary))
    fig.update_layout(
        title="Confidence distribution",
        xaxis_title="Top prediction confidence",
        yaxis_title="Images",
        xaxis_tickformat=".0%",
        bargap=0.06,
        showlegend=False,
    )
    theme.chart(fig, 320)
    st.caption(
        "Images on the left have lower confidence scores. Review their alternative matches first."
    )

    summary = (
        results.groupby("prediction")
        .agg(count=("prediction", "size"), mean_confidence=("confidence", "mean"))
        .sort_values(["count", "mean_confidence"])
    )
    fig = go.Figure(
        go.Bar(
            x=summary["count"],
            y=summary.index,
            orientation="h",
            marker_color=primary,
            text=summary["count"],
            textposition="outside",
            customdata=summary["mean_confidence"],
            hovertemplate="%{y}<br>Images %{x}<br>Mean confidence %{customdata:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Predicted species in this batch", xaxis_title="Images", showlegend=False
    )
    theme.chart(fig, min(620, max(300, 70 + 30 * len(summary))))
    st.caption(
        f"The model assigned {len(results)} images to {len(summary)} species. "
        f"Mean confidence was below 50% for {(summary['mean_confidence'] < 0.5).sum()} of those species."
    )


def show_results(images, results, probabilities):
    metrics = st.columns(3)
    metrics[0].metric("Images classified", len(results))
    metrics[1].metric("Mean confidence", f"{results['confidence'].mean():.1%}")
    if "correct" in results:
        metrics[2].metric("Correct predictions", f"{results['correct'].sum()}/{len(results)}")
    else:
        metrics[2].metric("Species predicted", results["prediction"].nunique())

    st.download_button(
        "Download predictions (CSV)",
        results.to_csv(index=False).encode(),
        "butterfly_predictions.csv",
        "text/csv",
        type="primary",
    )
    gallery = st.columns(4)
    for index, (_, content) in enumerate(images[:8]):
        with gallery[index % 4]:
            row = results.iloc[index]
            st.image(content, width="stretch")
            caption = f"**{row['prediction']}** ({row['confidence']:.0%})"
            if "correct" in results:
                caption += (
                    " · Correct"
                    if row["correct"]
                    else f" · Actual species: {row['actual_species']}"
                )
            st.caption(caption)
    st.dataframe(
        results,
        column_config={
            "filename": "File name",
            "actual_species": "Dataset label",
            "prediction": "Top match",
            "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
            "second_choice": "Second match",
            "second_confidence": st.column_config.NumberColumn("Second score", format="percent"),
            "third_choice": "Third match",
            "third_confidence": st.column_config.NumberColumn("Third score", format="percent"),
            "correct": "Correct",
        },
        width="stretch",
        hide_index=True,
        height=280,
    )
    st.caption(
        "The table shows the top three matches per photo. The CSV stores confidence scores "
        "as decimals between 0 and 1. Select an image below to compare its five highest scores."
    )

    # Prefix filenames so duplicate upload names remain individually selectable.
    options = [f"{index}. {name}" for index, (name, _) in enumerate(images, start=1)]
    selected = st.selectbox("Inspect the top five matches for an image", options)
    scores = probabilities[options.index(selected)]
    choices = np.argsort(scores)[::-1][:5]
    fig = go.Figure(
        go.Bar(
            x=scores[choices],
            y=[butterfly.SPECIES[index] for index in choices],
            orientation="h",
            marker_color=primary,
            texttemplate="%{x:.1%}",
            textposition="outside",
            hovertemplate="%{y}<br>Confidence %{x:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top five matches",
        xaxis_title="Confidence",
        xaxis_tickformat=".0%",
        xaxis_range=[0, min(1.15, float(scores.max()) * 1.2)],
        showlegend=False,
    )
    fig.update_yaxes(autorange="reversed")
    theme.chart(fig, 300)
    st.caption(
        "Similar scores for the top two species suggest the model has difficulty distinguishing them."
    )
    if len(results) >= 5:
        show_batch_charts(results)


def clear_results():
    st.session_state.pop("classification_results", None)


def classification_tab():
    st.subheader("Identify butterflies from photos")
    if not paths.BUTTERFLY_MODEL.is_file():
        st.warning(
            "Restore best_model_butterfly.keras to enable image classification. The research tabs remain available."
        )
        return
    try:
        model = butterfly.load_model(paths.BUTTERFLY_MODEL)
    except ImportError:
        st.warning("Install the TensorFlow and Keras dependencies to enable image classification.")
        st.code("python -m pip install -r requirements.txt")
        return
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(
            "The classifier could not load the saved weights. Check the model file and Keras version."
        )
        with st.expander("Technical details"):
            st.code(str(error))
        return

    st.write("Upload one or more photos or try eight labeled images from the dataset.")
    uploads = st.file_uploader(
        "Butterfly photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        on_change=clear_results,
    )
    images, labels = [], None
    if uploads:
        if "classification_results" not in st.session_state:
            images = [(file.name, file.getvalue()) for file in uploads]
    else:
        images, labels = sample_images()

    if images:
        with st.spinner("Identifying species…"):
            try:
                results, probabilities = butterfly.classify_images(model, images)
            except (UnidentifiedImageError, OSError):
                st.error(
                    "One of the photos could not be read. Upload valid JPG, PNG or WebP files."
                )
                return
        if labels:
            results.insert(1, "actual_species", labels)
            results["correct"] = results["actual_species"] == results["prediction"]
        st.session_state["classification_results"] = images, results, probabilities

    if "classification_results" in st.session_state:
        show_results(*st.session_state["classification_results"])


def training_tab():
    st.subheader("Comparing three training runs")
    runs = butterfly.EXPERIMENTS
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
    selected_runs = st.multiselect(
        "Training runs",
        list(butterfly.HISTORY),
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
            history = butterfly.HISTORY[run]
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
            for epoch in butterfly.LR_REDUCTION_EPOCHS:
                fig.add_vline(x=epoch, line_width=1, line_dash="dot", line_color=colors["muted"])
            fig.add_annotation(
                x=butterfly.LR_REDUCTION_EPOCHS[0] + 1,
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


def error_analysis_tab():
    st.subheader("Which species are hardest to identify?")
    group = st.radio("Rank species by recall", ["Highest 10", "Lowest 10"], horizontal=True)
    data = butterfly.HIGHEST_RECALL if group == "Highest 10" else butterfly.LOWEST_RECALL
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
            butterfly.CONFUSION_PAIRS,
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


metrics = st.container(key="summary").columns(5)
metrics[0].metric("Validation accuracy", "81.23%")
metrics[1].metric("Macro F1", "0.812")
metrics[2].metric("Species", "75")
metrics[3].metric("Labeled images", "6,499")
metrics[4].metric("Model parameters", "475,403")
st.caption(
    "The CNN was trained from scratch on 128 × 128 RGB images and evaluated on 1,300 validation photos."
)

classification, training, errors = st.tabs(
    ["Classify images", "Training results", "Error analysis"]
)
with classification:
    classification_tab()
with training:
    training_tab()
with errors:
    error_analysis_tab()

with st.sidebar:
    st.subheader("Research notebook")
    st.download_button(
        "Download notebook",
        paths.NOTEBOOK.read_bytes(),
        file_name=paths.NOTEBOOK.name,
        mime="application/x-ipynb+json",
    )
