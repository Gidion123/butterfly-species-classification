"""Streamlit layout and Plotly styles."""

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

LIGHT = {
    "series": ["#33654a", "#965e28", "#626a9e"],
    "text": "#52514e",
    "title": "#0b0b0b",
    "muted": "#626b67",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
}
DARK = {
    "series": ["#3987e5", "#d95926", "#199e70"],
    "text": "#c3c2b7",
    "title": "#ffffff",
    "muted": "#acada8",
    "grid": "#2c2c2a",
    "axis": "#383835",
}


def palette() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def set_chart_defaults() -> None:
    colors = palette()
    axis = {
        "showgrid": True,
        "gridcolor": colors["grid"],
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": colors["axis"],
        "ticks": "outside",
        "tickcolor": colors["axis"],
        "ticklen": 4,
        "tickfont": {"color": colors["muted"], "size": 12},
        "title_font": {"color": colors["text"], "size": 13},
        "automargin": True,
    }
    pio.templates["dashboard"] = go.layout.Template(
        layout=go.Layout(
            colorway=colors["series"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={
                "family": 'system-ui, -apple-system, "Segoe UI", sans-serif',
                "color": colors["text"],
                "size": 13,
            },
            title={
                "font": {"color": colors["title"], "size": 17},
                "x": 0,
                "xanchor": "left",
                "pad": {"b": 12},
            },
            xaxis=axis,
            yaxis=axis,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": colors["text"]},
            },
            margin={"l": 8, "r": 8, "t": 64, "b": 8},
            hoverlabel={"font": {"family": "system-ui, -apple-system, sans-serif", "size": 13}},
        )
    )
    pio.templates.default = "dashboard"


def chart(fig: go.Figure, height: int | None = None, **kw) -> None:

    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", **kw)


def render_header() -> None:
    from base64 import b64encode

    from lib.paths import BUTTERFLY_TRAIN_DIR

    # Labels match the corresponding rows in Training_set.csv.
    specimens = []
    for filename, label in [
        ("Image_4.jpg", "Monarch"),
        ("Image_207.jpg", "Blue Morpho"),
        ("Image_265.jpg", "Malachite"),
    ]:
        path = BUTTERFLY_TRAIN_DIR / filename
        if path.is_file():
            data = b64encode(path.read_bytes()).decode("ascii")
            specimens.append(
                f'<figure><img src="data:image/jpeg;base64,{data}" alt="{label} butterfly">'
                f"<figcaption>{label}</figcaption></figure>"
            )
    st.html(f"""
        <section class="project-cover">
          <div><p class="credit">Computer vision · Gidion Depari</p>
            <h1>Butterfly species classifier</h1>
            <p class="summary">Identify butterflies across 75 species. Compare the top five matches and check predictions against labeled photos.</p>
          </div>
          <div class="specimens">{"".join(specimens)}</div>
        </section>
    """)


def setup() -> None:
    set_chart_defaults()
    st.html(Path(__file__).with_name("styles.css"))
    render_header()
