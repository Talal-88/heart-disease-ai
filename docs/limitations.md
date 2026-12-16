# Limitations

This is a learning project, not a medical device. It must not be used to diagnose or treat anyone.

## Data

- **Cholesterol of 0:** 53 patients have a serum cholesterol of 0, which is not possible and is most likely a missing value. All 53 have disease, so the model can learn "cholesterol 0 means disease". The website does not accept cholesterol under 100, so this pattern never applies to real input. Replacing these values (for example with the median) and retraining would give a cleaner model.
- **Slope decides most cases:** every patient with slope 0 is healthy and every patient with slope 3 has disease. This makes the dataset easier than real clinical data and helps explain the high accuracy.
- **Slope code 0 is undocumented:** the data uses 0 alongside 1 (upsloping), 2 (flat) and 3 (downsloping). The form offers it as "Not specified (code 0)". Choosing it pushes the prediction strongly towards low risk.
- **Age and gender carry almost no signal** (correlation with the target about 0.01). In real populations both are known risk factors, which suggests this dataset may not represent the general population.
- **One source:** all patients come from one hospital in India, so results may not carry over to other populations.

## Model

- The 99.5% test accuracy comes from one split. Cross-validation gives about 97.6% (see [evaluation](evaluation.md)).
- Logistic Regression shows a convergence warning because the features are not scaled. Adding `StandardScaler` in a pipeline would fix it.
- `model.pkl` needs scikit-learn 1.8.0 to load.

## Website

- The form allows some values outside the training data (for example blood pressure 50 to 250, while the data covers 94 to 200). Predictions for those inputs are less reliable.
- `prediction_history.csv` stores every input in plain text. It is excluded from git for that reason.
- The app uses Flask's development server. Use a WSGI server such as Waitress or Gunicorn to host it.
