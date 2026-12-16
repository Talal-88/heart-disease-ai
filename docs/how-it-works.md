# How it works

The project has two parts joined by one file: a training script that produces `model.pkl`, and a Flask website that loads it to make predictions.

```
heart.csv -> train_model.py -> model.pkl -> app.py (Flask) -> result page
```

## Data

`heart.csv` holds 1,000 patients with 12 clinical features and a `target` column (1 = heart disease, 0 = none). There are no missing cells and no duplicate rows. 580 patients have disease and 420 do not.

| Feature | Meaning | Values in the data |
| --- | --- | --- |
| age | Age in years | 20 to 80 |
| gender | 0 = female, 1 = male | 765 male, 235 female |
| chestpain | Chest pain type | 0 typical angina, 1 atypical angina, 2 non-anginal pain, 3 asymptomatic |
| restingBP | Resting blood pressure (mm Hg) | 94 to 200 |
| serumcholestrol | Serum cholesterol (mg/dl) | 0 to 602 (see [limitations](limitations.md)) |
| fastingbloodsugar | Fasting blood sugar > 120 mg/dl | 0 or 1 |
| restingrelectro | Resting ECG | 0 normal, 1 ST-T wave abnormality, 2 left ventricular hypertrophy |
| maxheartrate | Maximum heart rate achieved | 71 to 202 |
| exerciseangia | Exercise-induced angina | 0 or 1 |
| oldpeak | ST depression induced by exercise | 0 to 6.2 |
| slope | Slope of the peak exercise ST segment | 0, 1 upsloping, 2 flat, 3 downsloping |
| noofmajorvessels | Major vessels coloured by fluoroscopy | 0 to 3 |

`patientid` is dropped before training because it is an identifier, not a clinical measure.

## Exploring the data

`graphs.py` draws three charts with Matplotlib:

- `figure1.png`: class balance
- `figure2.png`: age distribution
- `figure3.png`: cholesterol distribution

## Training

`train_model.py` splits the data 80% training and 20% test (`random_state=42`), then trains and compares three models:

1. **Logistic Regression** (`max_iter=1000`): a linear baseline.
2. **Random Forest** with default settings (100 trees).
3. **Tuned Random Forest**: `GridSearchCV` tries 108 combinations of `n_estimators` (50, 100, 200), `max_depth` (None, 5, 10, 15), `min_samples_split` (2, 5, 10) and `min_samples_leaf` (1, 2, 4), each scored with 5-fold cross-validation on the training set.

The best combination (50 trees, `min_samples_split=5`, no depth limit) is saved to `model.pkl` with joblib.

A Random Forest is a group of decision trees. Each tree is trained on a random sample of patients and features, and the forest predicts by majority vote. The share of trees voting "disease" is the probability shown on the website.

`model_graphs.py` draws the model comparison (`figure4_model_accuracy.png`) and the confusion matrix (`figure5_confusion_matrix.png`). Its numbers are typed in from the output of `train_model.py`, so update them if you retrain.

## Website

`app.py` loads `model.pkl` once at start-up. The home page (`templates/index.html`) explains heart health and holds a 12-field form. When the form is sent, the `/predict` route:

1. Checks every field: present, numeric, inside a sensible range, and one of the allowed codes for category fields.
2. Asks the model for a class (high or low risk) and a probability.
3. Runs a separate rule-based check. It adds one point each for age over 55, blood pressure over 140, cholesterol over 240, maximum heart rate under 100, exercise angina, oldpeak over 2 and two or more major vessels. Three or more points means "higher risk". These rules are written by hand and are independent of the model, so the user gets a readable explanation next to the prediction.
4. Appends the inputs and the result to `prediction_history.csv`.
5. Shows the result page (`templates/result.html`): the risk, how confident the model is in that answer, the probability of disease, the rules that fired and a medical disclaimer.

The confidence shown is the model's certainty in the class it predicted, `max(p, 1 - p)`, where `p` is the probability of disease.
