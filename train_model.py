"""
train_model.py
----------------
Trains a Decision Tree classifier on the UCI Mushroom dataset to predict
whether a mushroom is edible or poisonous from 22 categorical attributes.

Saves:
  - model/model.pkl          -> trained sklearn Pipeline (OneHotEncoder + DecisionTreeClassifier)
  - model/feature_meta.json  -> column order, friendly labels/options, top features,
                                 column modes, sample rows, test accuracy

Run:
    python train_model.py
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

COLUMNS = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat",
]
FEATURE_COLUMNS = [c for c in COLUMNS if c != "class"]

# code -> friendly name, per attribute (from the UCI Mushroom dataset docs)
ATTR_INFO = {
    "cap-shape": {"label": "Cap Shape", "options": {"b": "Bell", "c": "Conical", "x": "Convex", "f": "Flat", "k": "Knobbed", "s": "Sunken"}},
    "cap-surface": {"label": "Cap Surface", "options": {"f": "Fibrous", "g": "Grooves", "y": "Scaly", "s": "Smooth"}},
    "cap-color": {"label": "Cap Color", "options": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "r": "Green", "p": "Pink", "u": "Purple", "e": "Red", "w": "White", "y": "Yellow"}},
    "bruises": {"label": "Bruises", "options": {"t": "Bruises", "f": "No Bruises"}},
    "odor": {"label": "Odor", "options": {"a": "Almond", "l": "Anise", "c": "Creosote", "y": "Fishy", "f": "Foul", "m": "Musty", "n": "None", "p": "Pungent", "s": "Spicy"}},
    "gill-attachment": {"label": "Gill Attachment", "options": {"a": "Attached", "d": "Descending", "f": "Free", "n": "Notched"}},
    "gill-spacing": {"label": "Gill Spacing", "options": {"c": "Close", "w": "Crowded", "d": "Distant"}},
    "gill-size": {"label": "Gill Size", "options": {"b": "Broad", "n": "Narrow"}},
    "gill-color": {"label": "Gill Color", "options": {"k": "Black", "n": "Brown", "b": "Buff", "h": "Chocolate", "g": "Gray", "r": "Green", "o": "Orange", "p": "Pink", "u": "Purple", "e": "Red", "w": "White", "y": "Yellow"}},
    "stalk-shape": {"label": "Stalk Shape", "options": {"e": "Enlarging", "t": "Tapering"}},
    "stalk-root": {"label": "Stalk Root", "options": {"b": "Bulbous", "c": "Club", "u": "Cup", "e": "Equal", "z": "Rhizomorphs", "r": "Rooted", "?": "Missing"}},
    "stalk-surface-above-ring": {"label": "Stalk Surface (Above Ring)", "options": {"f": "Fibrous", "y": "Scaly", "k": "Silky", "s": "Smooth"}},
    "stalk-surface-below-ring": {"label": "Stalk Surface (Below Ring)", "options": {"f": "Fibrous", "y": "Scaly", "k": "Silky", "s": "Smooth"}},
    "stalk-color-above-ring": {"label": "Stalk Color (Above Ring)", "options": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "o": "Orange", "p": "Pink", "e": "Red", "w": "White", "y": "Yellow"}},
    "stalk-color-below-ring": {"label": "Stalk Color (Below Ring)", "options": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "o": "Orange", "p": "Pink", "e": "Red", "w": "White", "y": "Yellow"}},
    "veil-type": {"label": "Veil Type", "options": {"p": "Partial", "u": "Universal"}},
    "veil-color": {"label": "Veil Color", "options": {"n": "Brown", "o": "Orange", "w": "White", "y": "Yellow"}},
    "ring-number": {"label": "Ring Number", "options": {"n": "None", "o": "One", "t": "Two"}},
    "ring-type": {"label": "Ring Type", "options": {"c": "Cobwebs", "e": "Evanescent", "f": "Flaring", "l": "Large", "n": "None", "p": "Pendant", "s": "Sheathing", "z": "Zone"}},
    "spore-print-color": {"label": "Spore Print Color", "options": {"k": "Black", "n": "Brown", "b": "Buff", "h": "Chocolate", "r": "Green", "o": "Orange", "u": "Purple", "w": "White", "y": "Yellow"}},
    "population": {"label": "Population", "options": {"a": "Abundant", "c": "Clustered", "n": "Numerous", "s": "Scattered", "v": "Several", "y": "Solitary"}},
    "habitat": {"label": "Habitat", "options": {"g": "Grasses", "l": "Leaves", "m": "Meadows", "p": "Paths", "u": "Urban", "w": "Waste", "d": "Woods"}},
}

N_DISPLAY_FEATURES = 6  # how many of the 22 attributes to show in the UI form


def main():
    df = pd.read_csv("data/mushrooms_raw.data", header=None, names=COLUMNS)

    X = df[FEATURE_COLUMNS]
    y = df["class"]  # 'e' = edible, 'p' = poisonous

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLUMNS)]
    )
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("clf", DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["edible", "poisonous"]))

    # Aggregate one-hot feature importances back to the original 22 columns
    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    encoded_names = ohe.get_feature_names_out(FEATURE_COLUMNS)
    importances = pipeline.named_steps["clf"].feature_importances_

    col_importance = {c: 0.0 for c in FEATURE_COLUMNS}
    for enc_name, imp in zip(encoded_names, importances):
        # enc_name looks like "cap-shape_b" -> original column is "cap-shape".
        # Pick the longest matching column prefix to avoid ambiguity.
        matched_col = max(
            (c for c in FEATURE_COLUMNS if enc_name.startswith(c + "_")), key=len
        )
        col_importance[matched_col] += float(imp)

    top_features = sorted(col_importance, key=col_importance.get, reverse=True)[:N_DISPLAY_FEATURES]
    print(f"Top {N_DISPLAY_FEATURES} features for UI: {top_features}")

    modes = {col: X[col].mode()[0] for col in FEATURE_COLUMNS}

    edible_row = df[df["class"] == "e"].iloc[0]
    poisonous_row = df[df["class"] == "p"].iloc[0]
    sample_edible = {col: edible_row[col] for col in FEATURE_COLUMNS}
    sample_poisonous = {col: poisonous_row[col] for col in FEATURE_COLUMNS}

    meta = {
        "columns": FEATURE_COLUMNS,
        "attr_info": ATTR_INFO,
        "top_features": top_features,
        "modes": modes,
        "sample_edible": sample_edible,
        "sample_poisonous": sample_poisonous,
        "test_accuracy": acc,
        "feature_importance": col_importance,
    }

    with open("model/model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    with open("model/feature_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved model/model.pkl, model/feature_meta.json")


if __name__ == "__main__":
    main()
