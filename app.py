"""
app.py
-------
Flask backend for the Mushroom Classification UI.

Routes:
  GET  /              -> renders the input form (top 6 most predictive attributes)
  POST /predict        -> accepts JSON of the 6 displayed attributes, fills the
                           remaining 16 with the training-set mode, runs the
                           Decision Tree pipeline, and returns a JSON prediction.
  GET  /sample/<kind>  -> returns a real sample row ('edible' or 'poisonous')
                           so the "Load sample" buttons can populate the form.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/feature_meta.json", "r") as f:
    META = json.load(f)

COLUMNS = META["columns"]
ATTR_INFO = META["attr_info"]
TOP_FEATURES = META["top_features"]
MODES = META["modes"]


@app.route("/")
def index():
    fields = []
    for name in TOP_FEATURES:
        info = ATTR_INFO[name]
        fields.append({
            "name": name,
            "label": info["label"],
            "options": info["options"],  # code -> friendly name
            "default": MODES[name],
        })
    return render_template(
        "index.html", fields=fields, accuracy=round(META["test_accuracy"] * 100, 2)
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}

    # Build the full 22-attribute row: submitted codes for the displayed
    # attributes, training-set mode for everything else.
    row = {}
    for col in COLUMNS:
        if col in payload and payload[col]:
            row[col] = payload[col]
        else:
            row[col] = MODES[col]

    X = pd.DataFrame([row], columns=COLUMNS)
    proba = model.predict_proba(X)[0]
    classes = list(model.named_steps["clf"].classes_)
    pred = model.predict(X)[0]

    edible_prob = round(float(proba[classes.index("e")]) * 100, 2)
    poisonous_prob = round(float(proba[classes.index("p")]) * 100, 2)
    label = "edible" if pred == "e" else "poisonous"

    return jsonify({
        "label": label,
        "edible_probability": edible_prob,
        "poisonous_probability": poisonous_prob,
    })


@app.route("/sample/<kind>")
def sample(kind):
    key = "sample_edible" if kind == "edible" else "sample_poisonous"
    full_row = META[key]
    subset = {name: full_row[name] for name in TOP_FEATURES}
    return jsonify(subset)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
