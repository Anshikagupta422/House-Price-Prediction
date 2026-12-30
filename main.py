from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__, template_folder=str(BASE_DIR / "frontend"))
model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return render_template("details.html")


@app.post("/predict")
def predict():
    form = {
        "location": request.form.get("location", "").strip(),
        "property_type": request.form.get("property_type", "").strip(),
        "area": request.form.get("area", "").strip(),
        "bedrooms": request.form.get("bedrooms", "").strip(),
        "bathrooms": request.form.get("bathrooms", "").strip(),
        "floors": request.form.get("floors", "").strip(),
        "furnishing": request.form.get("furnishing", "").strip(),
        "age": request.form.get("age", "").strip(),
    }

    if not all(form.values()):
        return render_template(
            "details.html", error="Please fill in every field."
        ), 400

    allowed_values = {
        "location": {"Rural", "Suburban", "Prime", "Urban"},
        "property_type": {
            "Apartment",
            "Independent_House",
            "Townhouse",
            "Villa",
        },
        "furnishing": {"Furnished", "Semi_Furnished", "Unfurnished"},
    }
    if any(form[key] not in values for key, values in allowed_values.items()):
        return render_template(
            "details.html", error="Please select valid options from the form."
        ), 400

    try:
        area = int(form["area"])
        bedrooms = int(form["bedrooms"])
        bathrooms = int(form["bathrooms"])
        floors = int(form["floors"])
        age = int(form["age"])
    except ValueError:
        return render_template(
            "details.html", error="Numeric fields must contain whole numbers."
        ), 400

    if not 451 <= area <= 4498 or not 1 <= bedrooms <= 6:
        return render_template(
            "details.html", error="Area or bedroom count is outside the supported range."
        ), 400
    if not 1 <= bathrooms <= 4 or not 1 <= floors <= 4 or not 0 <= age <= 40:
        return render_template(
            "details.html", error="Please enter values within the shown ranges."
        ), 400

    features = pd.DataFrame(
        [
            {
                "Location_Zone": form["location"],
                "Property_Type": form["property_type"],
                "Builtup_Area_sqft": area,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Floors": floors,
                "Furnishing_Status": form["furnishing"],
                "Property_Age_Years": age,
            }
        ]
    )
    prediction = float(model.predict(features)[0])

    return render_template(
        "predict.html",
        prediction=f"{prediction:,.0f}",
        location=form["location"],
        property_type=form["property_type"].replace("_", " "),
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        floors=floors,
        furnishing=form["furnishing"].replace("_", " "),
        age=age,
    )


if __name__ == "__main__":
    app.run(debug=True)