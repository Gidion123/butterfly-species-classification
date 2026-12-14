"""Streamlit interface for butterfly identification and CNN evaluation."""

import streamlit as st

from lib import paths
from ui import theme
from ui.classification import classification_tab
from ui.research import error_analysis_tab, training_tab


def main() -> None:
    st.set_page_config(page_title="Butterfly CNN", layout="wide", initial_sidebar_state="collapsed")
    theme.setup()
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
        if paths.NOTEBOOK.is_file():
            st.download_button(
                "Download notebook",
                paths.NOTEBOOK.read_bytes(),
                file_name=paths.NOTEBOOK.name,
                mime="application/x-ipynb+json",
            )


if __name__ == "__main__":
    main()
