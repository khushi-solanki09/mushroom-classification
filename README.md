# Mushroom Classification — Edible or Poisonous?

A full-stack ML web app that predicts whether a mushroom is **edible** or **poisonous** from 22 categorical attributes, using a **Decision Tree** classifier trained on the classic **UCI Mushroom** dataset.

**Live demo (local):** run with `python app.py` → http://127.0.0.1:5001

![status](https://img.shields.io/badge/accuracy-100%25-2DD4BF) ![python](https://img.shields.io/badge/python-3.10+-blue) ![flask](https://img.shields.io/badge/flask-3.0-black)

## Features
- Decision Tree classifier, **100% test accuracy** (the dataset is perfectly separable — `odor` alone is almost fully predictive)
- Flask REST backend (`/predict`, `/sample/<kind>`) serving a scikit-learn `Pipeline` (OneHotEncoder + DecisionTreeClassifier)
- Vanilla JS frontend — form submits via `fetch()`, no page reload
- UI shows only the **top 6 most predictive attributes** (out of 22), ranked by aggregated Decision Tree feature importance; the remaining 16 are auto-filled with the most common ("mode") training value
- Dropdowns use human-readable labels (e.g. "Foul") instead of raw dataset codes (e.g. `f`)
- "Load edible sample" / "Load poisonous sample" buttons pull real rows from the dataset

## Project structure
```
02-mushroom-classification/
├── app.py                  # Flask backend + prediction API
├── train_model.py          # Trains and saves the model
├── model/
│   ├── model.pkl            # Trained sklearn Pipeline (OneHotEncoder + DecisionTreeClassifier)
│   └── feature_meta.json    # Attribute labels/options, top features, modes, sample rows
├── data/mushrooms_raw.data  # UCI Mushroom dataset
├── templates/index.html
├── static/style.css
├── static/script.js
└── requirements.txt
```

## How it works
1. **Training** (`train_model.py`): loads the UCI Mushroom dataset (8,124 rows, 22 categorical attributes), one-hot encodes everything inside a scikit-learn `Pipeline`, fits a `DecisionTreeClassifier`, and aggregates the one-hot feature importances back to the original 22 columns to pick the top 6 most predictive attributes for the UI form.
2. **Backend** (`app.py`): on `/predict`, merges the 6 form values with the 16 mode-filled values into a full attribute row, runs it through the pipeline, and returns `predict_proba()` as JSON.
3. **Frontend**: a single form (with friendly dropdowns) posts JSON to `/predict` via `fetch`; the response updates a CSS-based risk gauge and verdict badge without reloading the page.

## Run locally
```bash
pip install -r requirements.txt
python train_model.py   # regenerates model/ (already included, but you can retrain)
python app.py
# open http://127.0.0.1:5001
```

## Dataset
- Source: UCI Machine Learning Repository — "Mushroom" dataset, 8,124 samples, 22 categorical attributes, binary target (edible/poisonous).

## Disclaimer
Built for educational/portfolio purposes only. Never use this (or any model) to decide whether a real wild mushroom is safe to eat.

## Author
Khushi — B.Tech CSE, JUET Guna · Built as part of placement portfolio prep.
