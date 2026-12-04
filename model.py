# Importing the libraries
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "earthquake1826_2026.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
ENCODER_PATH = BASE_DIR / "encoders.pkl"
FEATURE_COLUMNS = [
    "time",
    "latitude",
    "longitude",
    "depth",
    "mag",
    "magType",
    "nst",
    "gap",
    "dmin",
    "rms",
    "id",
    "updated",
    "place",
    "type",
    "horizontalError",
    "depthError",
    "magError",
    "magNst",
]
TARGET_COLUMN = "status"
CATEGORICAL_COLUMNS = ["magType", "id", "place", "type"]


def to_unix_seconds(series):
    dates = pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
    return (dates - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def preprocess_dataframe(df):
    data = df.copy()
    data["time"] = to_unix_seconds(data["time"])
    data["updated"] = to_unix_seconds(data["updated"])

    encoders = {}
    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        data[column] = encoder.fit_transform(data[column].astype(str))
        encoders[column] = encoder

    X = data[FEATURE_COLUMNS].astype(float)
    y = data[TARGET_COLUMN]
    return X, y, encoders


def transform_single_record(raw_record, encoders):
    record = pd.DataFrame([raw_record], columns=FEATURE_COLUMNS)
    record["time"] = to_unix_seconds(record["time"])
    record["updated"] = to_unix_seconds(record["updated"])

    for column in CATEGORICAL_COLUMNS:
        record[column] = encoders[column].transform(record[column].astype(str))

    return record.astype(float)


def main():
    df = pd.read_csv(DATA_PATH)
    X, y, encoders = preprocess_dataframe(df)

    model = DecisionTreeClassifier(
        ccp_alpha=0.0,
        class_weight=None,
        criterion="entropy",
        max_depth=4,
        max_features=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        min_samples_leaf=1,
        min_samples_split=2,
        min_weight_fraction_leaf=0.0,
        random_state=42,
        splitter="best",
    )

    model.fit(X, y)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    with open(ENCODER_PATH, "wb") as file:
        pickle.dump(encoders, file)

    print("Saved model and encoders.")


if __name__ == "__main__":
    main()
