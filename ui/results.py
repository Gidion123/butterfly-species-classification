"""Render photo previews, ranked matches and batch diagnostics."""

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib.butterfly import top_indices
from lib.species import SPECIES
from ui import theme


def show_batch_charts(results) -> None:
    primary = theme.palette()["series"][0]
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


def show_matches(images, probabilities) -> None:
    primary = theme.palette()["series"][0]
    # Prefix filenames so duplicate upload names remain individually selectable.
    options = [f"{index}. {name}" for index, (name, _) in enumerate(images, start=1)]
    selected = st.selectbox("Inspect the top five matches for an image", options)
    scores = probabilities[options.index(selected)]
    choices = top_indices(scores, 5)
    fig = go.Figure(
        go.Bar(
            x=scores[choices],
            y=[SPECIES[index] for index in choices],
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


CORRECT = "✓ Correct"
INCORRECT = "✕ Incorrect"


def prediction_caption(row: pd.Series) -> str:
    """Show correctness only when the dataset provides a reference label."""
    badge = ""
    reference = ""
    if "correct" in row:
        if row["correct"]:
            badge = f'<span class="verdict is-correct">{CORRECT}</span>'
        else:
            badge = f'<span class="verdict is-incorrect">{INCORRECT}</span>'
            actual = escape(row["actual_species"].title())
            reference = f'<div class="reference">Actual species · <strong>{actual}</strong></div>'

    species = escape(row["prediction"].title())
    return f"""
        <div class="prediction-caption">
          <div class="prediction-meta">{badge}
            <span class="confidence">{row["confidence"]:.0%} confidence</span>
          </div>
          <div class="species-name">{species}</div>
          {reference}
        </div>
    """


def show_gallery(images, results: pd.DataFrame) -> None:
    """Keep rows aligned even when a correction wraps onto a second line."""
    with st.container(key="prediction-gallery"):
        for start in range(0, min(len(images), 8), 4):
            columns = st.columns(4)
            for index, (_, content) in enumerate(images[start : start + 4], start=start):
                with columns[index - start].container(border=True, height="stretch"):
                    st.image(content, width="stretch")
                    st.html(prediction_caption(results.iloc[index]))


def show_table(results: pd.DataFrame) -> None:
    # The table uses colored tags. Keep the boolean column intact for CSV downloads.
    table = results
    if "correct" in results:
        table = results.drop(columns="correct")
        table.insert(
            1, "correct", results["correct"].map(lambda ok: [CORRECT if ok else INCORRECT])
        )
    st.dataframe(
        table,
        column_config={
            "filename": "File name",
            "actual_species": "Dataset label",
            "prediction": "Top match",
            "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
            "second_choice": "Second match",
            "second_confidence": st.column_config.NumberColumn("Second score", format="percent"),
            "third_choice": "Third match",
            "third_confidence": st.column_config.NumberColumn("Third score", format="percent"),
            "correct": st.column_config.MultiselectColumn(
                "Result", options=[CORRECT, INCORRECT], color=["#138052", "#c03736"], width=126
            ),
        },
        width="stretch",
        hide_index=True,
        height=280,
    )
    st.caption(
        "The table shows the top three matches per photo. The CSV stores confidence scores "
        "as decimals between 0 and 1. Select an image below to compare its five highest scores."
    )


def show_results(images, results, probabilities) -> None:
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
    show_gallery(images, results)
    show_table(results)
    show_matches(images, probabilities)
    if len(results) >= 5:
        show_batch_charts(results)
