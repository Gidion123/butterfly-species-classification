"""Handle uploads and keep predictions scoped to the current Streamlit session."""

from zipfile import BadZipFile

import streamlit as st
from PIL import Image

from lib import butterfly, paths
from lib.images import available_samples, read_samples
from lib.model import load_model
from ui.results import show_results

classifier = st.cache_resource(show_spinner="Loading the butterfly classifier…")(load_model)


def sample_images():
    catalog = available_samples(paths.BUTTERFLY_TRAIN_CSV, paths.BUTTERFLY_TRAIN_DIR)
    if len(catalog) < 8 or not st.button("Try 8 sample images", type="primary"):
        return [], None
    return read_samples(catalog.sample(8), paths.BUTTERFLY_TRAIN_DIR)


def get_classifier():
    try:
        return classifier(paths.BUTTERFLY_MODEL)
    except ImportError:
        st.warning("Install the TensorFlow and Keras dependencies to enable image classification.")
        st.code("python -m pip install -r requirements.txt")
        return
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
        st.error(
            "The classifier could not load the saved weights. Check the model file and Keras version."
        )
        with st.expander("Technical details"):
            st.code(str(error))
        return


def clear_results() -> None:
    st.session_state.pop("classification_results", None)


def classification_tab() -> None:
    st.subheader("Identify butterflies from photos")
    if not paths.BUTTERFLY_MODEL.is_file():
        st.warning(
            "Restore best_model_butterfly.keras to enable image classification. The research tabs remain available."
        )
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
        model = get_classifier()
        if model is None:
            return
        with st.spinner("Identifying species…"):
            try:
                results, probabilities = butterfly.classify_images(model, images, labels=labels)
            except (Image.DecompressionBombError, OSError):
                st.error(
                    "One of the photos could not be read. Upload valid JPG, PNG or WebP files."
                )
                return
            except ValueError as error:
                st.error(f"Could not classify this batch. {error}")
                return
        st.session_state["classification_results"] = images, results, probabilities

    if "classification_results" in st.session_state:
        show_results(*st.session_state["classification_results"])
