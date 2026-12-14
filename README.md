# Butterfly Species Classification

**Gidion Depari** · [LinkedIn](https://www.linkedin.com/in/gidion2) · [GitHub](https://github.com/Gidion123)

A convolutional neural network trained from scratch to distinguish **75 butterfly species**. The strongest model reached **81.23% accuracy** on a stratified validation set of 1,300 images. The Streamlit app lets you inspect a prediction alongside the source photograph, its confidence score and the five most likely species.

![Butterfly classification dashboard with labeled Monarch, Blue Morpho and Malachite photographs from the training dataset](docs/images/overview.png)

## What changed during training

The original experiment split 6,499 labeled photographs into 5,199 training images and 1,300 validation images. Each configuration used the same split. Adding depth and batch normalization improved accuracy by 4.39 percentage points. With the same convolutional backbone, stronger dropout and a scheduled learning rate added a further 19.46 points in the third run. [Original experiment notebook](Assignment_CNN_Butterfly_%20Classification.ipynb)

| Configuration | Best validation accuracy | Best epoch |
| --- | ---: | ---: |
| Baseline CNN | 57.38% | 38 |
| Deeper CNN with batch normalization | 61.77% | 19 |
| Deeper CNN with stronger dropout and learning-rate scheduling | **81.23%** | **66** |

The final network has 475,403 parameters and achieved a validation macro F1 of **0.812**. The separate 2,786-image test set has no species labels, so the reported metrics come from validation. The model takes 128 × 128 RGB images with pixel values scaled to the range 0–1. [Detailed research notes](README_Butterfly_CNN_Classification.md) · [Dataset on Kaggle](https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification)

## Try the Streamlit app

From this project directory, create a dedicated environment once. The requirements pin **TensorFlow 2.15.0** for the original Keras checkpoint.

```bash
conda create -n portfolio-butterfly python=3.11 pip -y
conda activate portfolio-butterfly
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In **Classify images**, choose **Try 8 sample images** to review labeled photos. The gallery and the table compare each top prediction with the dataset label.

- A green **✓ Correct** badge marks a match.
- A red **✕ Incorrect** badge marks a mismatch. The card shows the actual species below the prediction.

![Eight sample predictions with green Correct badges and a red Incorrect badge on a Monarch misclassified as a Cairns Birdwing](docs/images/predictions.png)

The **confidence** percentage is the model’s score for its top prediction. A low score can still be correct. In this example, the model identified a Copper Tail at 41% confidence. When you upload your own JPG, PNG or WebP photos, the app shows predictions and scores without correctness badges because no reference labels are available.

The sample gallery draws from the labeled image collection. Use the notebook’s stratified validation results to assess performance. The **Training results** and **Error analysis** tabs show how the learning curves and per-species results vary.

### Reading the predictions

The gallery previews up to eight images. **Download predictions (CSV)** saves one row per image in `butterfly_predictions.csv`, including the three highest-scoring species. Select a filename below the table to compare the top five candidates.

| CSV field | Meaning |
| --- | --- |
| `filename`, `prediction`, `confidence` | Original filename, top species and its softmax score. A score of 0.82 appears as 82% in the app. |
| `second_choice`, `third_choice` | Alternative species, paired with `second_confidence` and `third_confidence`. |
| `actual_species`, `correct` | Available for labeled samples. These show the reference species and whether the top match agrees with it. |

## Research files

| File | Contents |
| --- | --- |
| [Experiment notebook](Assignment_CNN_Butterfly_%20Classification.ipynb) | Dataset exploration, the three training runs, learning curves and per-class evaluation with the original cell outputs. |
| [Saved Keras model](best_model_butterfly.keras) | Original classifier loaded by the app. |
| [Training catalog](butterfly-dataset/Training_set.csv) | Image filenames and species labels used to construct the split. |

The GitHub demo includes 101 labeled photos and both CSV catalogs. To rerun training, download the [complete dataset](https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification) into `butterfly-dataset/` using the notebook's Kaggle cell or extract the images into `train/` and `test/` under that folder. If the full dataset is already present, skip the download cell.

To explore the notebook, activate `portfolio-butterfly` and run these commands from the project directory.

```bash
python -m pip install -r requirements-research.txt
python -m jupyterlab "Assignment_CNN_Butterfly_ Classification.ipynb"
```

Notebook SHA-256: `47acd242532ee0cdfeb6e46bd38558f8b028229a05316eaadbcf5eda6f8fa7ab`.

## Code organization and tests

[`app.py`](app.py) configures the page and connects the tabs. The [`ui/`](ui/) package owns Streamlit widgets, session state and charts. The [`lib/`](lib/) package can run without a Streamlit session.

- [Image preparation](lib/images.py) reads available samples and converts each photo to a 128 × 128 RGB tensor.
- [Model loading](lib/model.py) restores the CNN. [Classification](lib/butterfly.py) ranks scores using the [training class order](lib/species.py).
- [Research data](lib/research.py) supplies the training curves and error analysis independently of the classifier.

Run the [test suite](tests/) from the project directory with the app environment active.

```bash
python -m unittest discover -s tests -v
```

The tests check the saved CNN against a bundled photo, validate the species order and exercise the sample gallery, correctness badges, unlabeled photos, invalid uploads and research controls. They use the included photos and do not retrain the network.
