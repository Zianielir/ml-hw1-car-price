"""Предсказание цены из исходного CSV с помощью модели из Colab."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.pickle"
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]


def load_model(path=MODEL_PATH):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def prepare_features(data, artifact):
    missing = sorted(set(RAW_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))

    features = data[RAW_COLUMNS].copy()
    features["name"] = features["name"].str.split().str.get(0)

    for column in ("mileage", "engine", "max_power"):
        features[column] = pd.to_numeric(
            features[column].astype("string").str.split(" ").str.get(0),
            errors="coerce",
        )

    # Те же правила разбора torque, что в задании 4.
    text = features["torque"].astype("string").str.lower().str.replace(
        ",", "", regex=False
    )
    torque = text.str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False).astype(float)
    unit = text.str.extract(r"(nm|kgm)", expand=False)
    features["torque"] = torque.where(unit.ne("kgm").fillna(True), torque * 9.80665)
    features["max_torque_rpm"] = text.str.extract(
        r"(?:@|\bat\b)\s*(?:\d+\s*-\s*)?(\d+)", expand=False
    ).astype(float)

    for column in ("year", "km_driven", "seats"):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    feature = artifact["feature"]
    if feature["operation"] != "square":
        raise ValueError("Неизвестная операция: " + feature["operation"])
    features[feature["name"]] = features[feature["source"]] ** 2
    features = features.fillna(artifact["fill_values"])

    bounds = artifact["clip_bounds"]
    if bounds is not None:
        columns = artifact["clip_columns"]
        features[columns] = features[columns].clip(
            lower=bounds.loc[0.05], upper=bounds.loc[0.95], axis=1
        )
    return features[artifact["input_columns"]]


def predict(data, artifact=None):
    if artifact is None:
        artifact = load_model()
    return np.asarray(artifact["pipeline"].predict(prepare_features(data, artifact)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Исходный CSV")
    parser.add_argument("--output", type=Path, required=True, help="CSV с прогнозами")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    data["predicted_price"] = predict(data)
    data.to_csv(args.output, index=False)
    print(f"Сохранено прогнозов: {len(data)}. Файл: {args.output}")


if __name__ == "__main__":
    main()
