# CardioCare AI

A small Flask website that estimates heart disease risk from 12 clinical measurements, using a Random Forest model trained on 1,000 patients. Each prediction comes with the model's confidence and a short rule-based explanation.

![CardioCare AI home page](docs/screenshot.png)

> This project was made as coursework for an Artificial Intelligence course. It is not a medical device and must not be used for diagnosis or treatment.

## Quick start

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. With uv installed:

```
uv sync
uv run app.py
```

`uv sync` installs Python 3.13 if needed, creates `.venv` and installs the exact versions in `uv.lock`. Then open http://127.0.0.1:5000 and fill in the form.

To retrain the model and regenerate the figures:

```
uv run train_model.py
uv run graphs.py
uv run model_graphs.py
```

Without uv, use Python 3.12 or newer and pip:

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Features

- **Risk prediction:** high or low risk, with the model's confidence and the probability of heart disease.
- **Rule-based explanation:** lists which of 7 common warning signs (age, blood pressure, cholesterol, heart rate, angina, oldpeak, vessels) are present.
- **Input checks:** missing, non-numeric and out-of-range values are rejected with a clear message.
- **Prediction log:** each prediction is saved to `prediction_history.csv` (kept out of git).
- **Model comparison:** Logistic Regression, Random Forest and a grid-search tuned Random Forest.

## Results

| Model | Test split accuracy | Cross-validated accuracy |
| --- | --- | --- |
| Logistic Regression | 96.5% | 96.6% |
| Random Forest | 99.0% | 97.8% |
| Tuned Random Forest (used by the site) | 99.5% | 97.6% |

Cross-validated accuracy is the mean of 10 repeats of 5-fold cross-validation. The saved model missed no disease cases on the test split. See [docs/evaluation.md](docs/evaluation.md) for details.

## Project structure

```
app.py               Flask app: form, validation, prediction, rules
train_model.py       trains and compares the models, saves model.pkl
graphs.py            data exploration figures (figure1 to figure3)
model_graphs.py      model comparison and confusion matrix figures
heart.csv            dataset
model.pkl            trained Random Forest
templates/, static/  HTML pages, CSS and images
docs/                how it works, evaluation, limitations
pyproject.toml       project settings and dependencies (uv)
uv.lock              exact dependency versions (uv)
requirements.txt     same pins for pip, exported from uv.lock
```

## Built with

Python, pandas, NumPy, scikit-learn, joblib, Matplotlib, Flask.

## Docs

- [How it works](docs/how-it-works.md)
- [Evaluation](docs/evaluation.md)
- [Limitations](docs/limitations.md)

## Authors

Group coursework for an Artificial Intelligence course, by:

- Talal Al Bulushi
- Abdulrahman Al Zadjali
- Al-Waleed Al Hilali

## Dataset

Doppala, Bhanu Prakash; Bhattacharyya, Debnath (2021), "Cardiovascular_Disease_Dataset", Mendeley Data, V1, [doi:10.17632/dzz48mvjht.1](https://doi.org/10.17632/dzz48mvjht.1). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## License

The code is released under the [MIT License](LICENSE). The dataset keeps its own CC BY 4.0 licence.
