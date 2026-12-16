# Evaluation

The saved model is accurate on this dataset. On its 200-patient test split it gets 99.5%, but averaged over 50 different splits it gets about 97.6%, which is the fairer number to quote.

## Test split results

Results from `train_model.py` (80/20 split, `random_state=42`):

| Model | Accuracy |
| --- | --- |
| Logistic Regression | 96.5% |
| Random Forest (default) | 99.0% |
| Tuned Random Forest (saved) | 99.5% |

![Model accuracy comparison](../figure4_model_accuracy.png)

Confusion matrix for the saved model:

| | Predicted no disease | Predicted disease |
| --- | --- | --- |
| Actual no disease (83) | 82 | 1 |
| Actual disease (117) | 0 | 117 |

| Metric | Value |
| --- | --- |
| Accuracy | 99.5% |
| Precision (disease) | 99.2% |
| Recall / sensitivity | 100% |
| Specificity | 98.8% |
| F1 score | 99.6% |
| ROC AUC | 0.9995 |

No patient with disease was missed on the test split. For a screening tool this matters more than overall accuracy.

## Cross-validation

A single 200-patient split is a small sample: one extra mistake moves accuracy by 0.5 points. To get a steadier estimate, 5-fold cross-validation was repeated 10 times with different shuffles (50 rounds per model, all 1,000 patients):

| Model | Mean accuracy | Std | Worst fold | Best fold |
| --- | --- | --- | --- | --- |
| Logistic Regression | 96.6% | 1.3% | 93.5% | 99.5% |
| Random Forest (default) | 97.8% | 1.2% | 94.0% | 99.5% |
| Tuned Random Forest (saved settings) | 97.6% | 1.3% | 93.0% | 99.5% |

The original split was an easy one. The tuned settings are no better than the defaults; the grid search picked them because they won on one split.

## What the model relies on

Feature importance of the saved model:

| Feature | Share |
| --- | --- |
| slope | 42.3% |
| chestpain | 13.9% |
| restingBP | 11.5% |
| serumcholestrol | 7.2% |
| noofmajorvessels | 7.2% |
| restingrelectro | 4.2% |
| maxheartrate | 3.7% |
| oldpeak | 3.5% |
| fastingbloodsugar | 2.3% |
| gender | 2.1% |
| age | 1.9% |
| exerciseangia | 0.3% |

Slope, chest pain type and resting blood pressure make up about 68% of the model's decisions.

## Probability quality

On the test split, every patient the model gave a disease probability under 50% was healthy, and 99% of those above 50% had disease. The probability is a useful risk score on this data.

## Reproducing

```
pip install -r requirements.txt
python train_model.py
```

Numbers above were produced with scikit-learn 1.8.0 and Python 3.13.
