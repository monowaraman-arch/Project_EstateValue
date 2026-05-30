from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "real_estate_model.pkl"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)

FEATURES = list(getattr(model, "feature_names_in_", [
    "RM",
    "LSTAT",
    "PTRATIO",
    "INDUS",
    "TAX",
    "NOX",
    "CRIM",
]))

FIELD_INFO = {
    "RM": {
        "label": "Average Rooms",
        "placeholder": "3.56 - 8.78",
        "help": "Average number of rooms per house",
    },
    "LSTAT": {
        "label": "Lower Status %",
        "placeholder": "1.73 - 76",
        "help": "Percentage of lower-status population",
    },
    "PTRATIO": {
        "label": "Pupil Teacher Ratio",
        "placeholder": "12.6 - 23",
        "help": "Student-teacher ratio by town",
    },
    "INDUS": {
        "label": "Industrial Area",
        "placeholder": "0.46 - 27.74",
        "help": "Non-retail business acres per town",
    },
    "TAX": {
        "label": "Tax Rate",
        "placeholder": "187 - 711",
        "help": "Property tax rate",
    },
    "NOX": {
        "label": "NOX Concentration",
        "placeholder": "0.385 - 0.871",
        "help": "Nitric oxides concentration",
    },
    "CRIM": {
        "label": "Crime Rate",
        "placeholder": "0.00632 - 88.9762",
        "help": "Crime rate by town",
    },
}

DEFAULT_VALUES = {
    "RM": "",
    "LSTAT": "",
    "PTRATIO": "",
    "INDUS": "",
    "TAX": "",
    "NOX": "",
    "CRIM": "",
}

HERO_IMAGE_URL = "https://images.unsplash.com/photo-1771366260867-7e07094579d7?auto=format&fit=crop&w=1600&q=85"
HERO_SOURCE_URL = "https://unsplash.com/photos/modern-white-house-with-glass-garage-doors-and-plants-MUiv6OcHoto"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    values = DEFAULT_VALUES.copy()

    if request.method == "POST":
        values = {feature: request.form.get(feature, "").strip() for feature in FEATURES}

        try:
            row = {feature: float(values[feature]) for feature in FEATURES}
            input_data = pd.DataFrame([row], columns=FEATURES)
            prediction = float(model.predict(input_data)[0])
        except ValueError:
            error = "Please enter valid numeric values for every field."

    return render_template(
        "index.html",
        features=FEATURES,
        field_info=FIELD_INFO,
        values=values,
        prediction=prediction,
        error=error,
        hero_image_url=HERO_IMAGE_URL,
        hero_source_url=HERO_SOURCE_URL,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
