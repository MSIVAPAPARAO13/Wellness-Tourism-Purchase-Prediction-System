import os
import pickle
from flask import Flask, render_template, request
import pandas as pd

application = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "models", "xgboost_model.pkl")
preprocessor_path = os.path.join(BASE_DIR, "models", "preprocessor.pkl")

model = pickle.load(open(model_path, "rb"))
preprocessor = pickle.load(open(preprocessor_path, "rb"))


@application.route("/")
def index():
    return render_template("index.html")

@application.route("/predict", methods=["POST"])
def predict():
    persons = int(request.form.get("NumberOfPersonVisiting", 1))
    children = int(request.form.get("NumberOfChildrenVisiting", 0))

    input_data = {
        "Age": int(request.form.get("Age", 30)),
        "TypeofContact": request.form.get("TypeofContact", "Self Enquiry"),
        "CityTier": int(request.form.get("CityTier", 2)),
        "DurationOfPitch": int(request.form.get("DurationOfPitch", 15)),
        "Gender": request.form.get("Gender", "Male"),
        "Occupation": request.form.get("Occupation", "Salaried"),
        "MaritalStatus": request.form.get("MaritalStatus", "Married"),
        "NumberOfFollowups": int(request.form.get("NumberOfFollowups", 1)),
        "ProductPitched": request.form.get("ProductPitched", "Standard"),
        "PreferredPropertyStar": int(request.form.get("PreferredPropertyStar", 3)),
        "NumberOfTrips": int(request.form.get("NumberOfTrips", 2)),
        "Passport": int(request.form.get("Passport", 0)),
        "PitchSatisfactionScore": int(request.form.get("PitchSatisfactionScore", 3)),
        "OwnCar": int(request.form.get("OwnCar", 0)),
        "NumberOfChildrenVisiting": children,
        "Designation": request.form.get("Designation", "Executive"),
        "MonthlyIncome": float(request.form.get("MonthlyIncome", 30000)),
        "TotalVisiting": persons + children
    }

    input_df = pd.DataFrame([input_data])
    input_transformed = preprocessor.transform(input_df)

    prob = model.predict_proba(input_transformed)[0][1]
    threshold = 0.35
    prediction = "Will Purchase" if prob >= threshold else "Will Not Purchase"

    return render_template(
        "result.html",
        prediction=prediction,
        prob=round(prob, 3)
    )

@application.route("/dashboard")
def dashboard():
    metrics = {
        "accuracy": 0.91,
        "f1": 0.77,
        "roc_auc": 0.94
    }
    return render_template("dashboard.html", metrics=metrics)

if __name__ == "__main__":
    application.run(debug=True)
