from flask import Flask, render_template, request
import numpy as np
import joblib
import csv
import math
import os
from datetime import datetime

app = Flask(__name__)

model = joblib.load("model.pkl")

# Input fields in the exact order the model was trained on
FIELD_NAMES = [
    "age", "gender", "chestpain", "restingBP", "serumcholestrol",
    "fastingbloodsugar", "restingrelectro", "maxheartrate",
    "exerciseangia", "oldpeak", "slope", "noofmajorvessels"
]

# Allowed values for the category fields (as they appear in heart.csv)
CATEGORY_OPTIONS = {
    "gender": {0, 1},
    "chestpain": {0, 1, 2, 3},
    "fastingbloodsugar": {0, 1},
    "restingrelectro": {0, 1, 2},
    "exerciseangia": {0, 1},
    "slope": {0, 1, 2, 3},
    "noofmajorvessels": {0, 1, 2, 3},
}


def rule_based_reasoning(age, restingBP, serumcholestrol, maxheartrate, exerciseangia, oldpeak, noofmajorvessels):
    score = 0
    reasons = []

    if age > 55:
        score += 1
        reasons.append("Age is above 55")

    if restingBP > 140:
        score += 1
        reasons.append("Resting blood pressure is high")

    if serumcholestrol > 240:
        score += 1
        reasons.append("Serum cholesterol is high")

    if maxheartrate < 100:
        score += 1
        reasons.append("Maximum heart rate is low")

    if exerciseangia == 1:
        score += 1
        reasons.append("Exercise-induced angina is present")

    if oldpeak > 2:
        score += 1
        reasons.append("Oldpeak value is elevated")

    if noofmajorvessels >= 2:
        score += 1
        reasons.append("Number of major vessels is high")

    if score >= 3:
        rule_result = "Rule-based reasoning also suggests higher risk."
    else:
        rule_result = "Rule-based reasoning suggests lower risk."

    return rule_result, reasons


def get_confidence_level(confidence):
    if confidence >= 90:
        return "High Confidence"
    elif confidence >= 70:
        return "Moderate Confidence"
    else:
        return "Low Confidence"


def save_prediction_to_csv(data_row):
    file_name = "prediction_history.csv"
    file_exists = os.path.isfile(file_name)

    with open(file_name, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "age",
                "gender",
                "chestpain",
                "restingBP",
                "serumcholestrol",
                "fastingbloodsugar",
                "restingrelectro",
                "maxheartrate",
                "exerciseangia",
                "oldpeak",
                "slope",
                "noofmajorvessels",
                "prediction_result",
                "confidence_percent",
                "confidence_level"
            ])

        writer.writerow(data_row)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    values = {}
    for field in FIELD_NAMES:
        raw = request.form.get(field, "").strip()
        if raw == "":
            return f"Invalid input: {field} is missing."
        try:
            values[field] = float(raw)
        except ValueError:
            return f"Invalid input: {field} must be a number."
        if not math.isfinite(values[field]):
            return f"Invalid input: {field} must be a number."

    for field, allowed in CATEGORY_OPTIONS.items():
        if values[field] not in allowed:
            return f"Invalid input: {field} must be one of {sorted(int(v) for v in allowed)}."

    age = values["age"]
    gender = values["gender"]
    chestpain = values["chestpain"]
    restingBP = values["restingBP"]
    serumcholestrol = values["serumcholestrol"]
    fastingbloodsugar = values["fastingbloodsugar"]
    restingrelectro = values["restingrelectro"]
    maxheartrate = values["maxheartrate"]
    exerciseangia = values["exerciseangia"]
    oldpeak = values["oldpeak"]
    slope = values["slope"]
    noofmajorvessels = values["noofmajorvessels"]

    if age < 1 or age > 120:
        return "Invalid input: Age must be between 1 and 120."

    if restingBP < 50 or restingBP > 250:
        return "Invalid input: Resting blood pressure is out of allowed range."

    if serumcholestrol < 100 or serumcholestrol > 600:
        return "Invalid input: Serum cholesterol is out of allowed range."

    if maxheartrate < 50 or maxheartrate > 220:
        return "Invalid input: Maximum heart rate is out of allowed range."

    if oldpeak < 0 or oldpeak > 10:
        return "Invalid input: Oldpeak is out of allowed range."

    features = np.array([[
        age,
        gender,
        chestpain,
        restingBP,
        serumcholestrol,
        fastingbloodsugar,
        restingrelectro,
        maxheartrate,
        exerciseangia,
        oldpeak,
        slope,
        noofmajorvessels
    ]])

    prediction = model.predict(features)[0]
    # Probability that the patient has heart disease (class 1)
    probability = model.predict_proba(features)[0][1] * 100
    risk_probability = round(probability, 2)
    # Confidence = how sure the model is of the class it predicted
    confidence = round(max(probability, 100 - probability), 2)
    confidence_level = get_confidence_level(confidence)

    if prediction == 1:
        result = "High Risk of Heart Disease"
        result_class = "high-risk"
        status_message = "The model indicates that this patient may require closer medical attention and further professional assessment."
    else:
        result = "Low Risk of Heart Disease"
        result_class = "low-risk"
        status_message = "The model indicates a lower predicted risk based on the entered clinical information."

    rule_result, reasons = rule_based_reasoning(
        age, restingBP, serumcholestrol, maxheartrate,
        exerciseangia, oldpeak, noofmajorvessels
    )

    disclaimer = (
        "This system is designed only as a decision-support tool and must not replace "
        "professional medical diagnosis, treatment, or consultation."
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    save_prediction_to_csv([
        timestamp,
        age,
        gender,
        chestpain,
        restingBP,
        serumcholestrol,
        fastingbloodsugar,
        restingrelectro,
        maxheartrate,
        exerciseangia,
        oldpeak,
        slope,
        noofmajorvessels,
        result,
        confidence,
        confidence_level
    ])

    return render_template(
        "result.html",
        result=result,
        risk_probability=risk_probability,
        confidence=confidence,
        confidence_level=confidence_level,
        rule_result=rule_result,
        reasons=reasons,
        result_class=result_class,
        status_message=status_message,
        disclaimer=disclaimer
    )


if __name__ == "__main__":
    # Debug mode is off by default; set FLASK_DEBUG=1 to turn it on while developing
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")