import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
import csv
import os
import pandas as pd
from datetime import datetime

from model import DATA_PATH, ENCODER_PATH, MODEL_PATH


app = Flask(__name__)


# ============================================================
# LOAD MODEL AND ENCODERS
# ============================================================

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

with ENCODER_PATH.open("rb") as encoder_file:
    encoders = pickle.load(encoder_file)

prediction_count = 0
HISTORY_FILE = DATA_PATH.with_name("prediction_history.csv")
EARTHQUAKE_FILE = DATA_PATH


MAX_MAP_RECORDS = 5000


# These are the EXACT 18 features used by the model.
# "status" is NOT an input. It is the target column.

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
    "magNst"
]


CATEGORICAL_COLUMNS = [
    "magType",
    "id",
    "place",
    "type"
]


NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "depth",
    "mag",
    "nst",
    "gap",
    "dmin",
    "rms",
    "horizontalError",
    "depthError",
    "magError",
    "magNst"
]


# ============================================================
# DATETIME CONVERSION
# ============================================================

def to_unix_seconds(value):

    value = str(value).strip()

    if value == "":
        raise ValueError(
            "Date/time value is empty"
        )

    try:

        date_value = pd.to_datetime(
            [value],
            errors="coerce",
            utc=True
        )

        if pd.isna(date_value[0]):

            raise ValueError

        return date_value[0].timestamp()

    except Exception:

        raise ValueError(
            "Invalid date/time value: "
            + value
        )


# ============================================================
# RISK LEVEL
# ============================================================

def calculate_risk_level(
    magnitude,
    depth
):

    magnitude = float(magnitude)
    depth = float(depth)


    if magnitude >= 7.0:

        return "Critical Risk"


    elif magnitude >= 6.0:

        return "High Risk"


    elif magnitude >= 5.0:

        return "Moderate Risk"


    else:

        return "Low Risk"


# ============================================================
# SAFETY RECOMMENDATION
# ============================================================

def get_recommendation(
    risk_level
):

    if risk_level == "Critical Risk":

        return (
            "Follow official emergency instructions immediately. "
            "If strong shaking occurs, Drop, Cover and Hold On. "
            "Move away from windows and unsafe structures."
        )


    elif risk_level == "High Risk":

        return (
            "Stay alert and follow official earthquake alerts. "
            "During strong shaking, Drop, Cover and Hold On. "
            "Stay away from windows and unstable structures."
        )


    elif risk_level == "Moderate Risk":

        return (
            "Stay informed about official earthquake alerts. "
            "Review basic earthquake safety procedures and "
            "be prepared to Drop, Cover and Hold On."
        )


    else:

        return (
            "Continue monitoring official earthquake information "
            "and remain aware of basic earthquake safety procedures."
        )


def get_earthquake_map_data():

    data = pd.read_csv(EARTHQUAKE_FILE)

    required_columns = FEATURE_COLUMNS + ["status"]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dataset is missing columns: "
            + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    data["latitude"] = pd.to_numeric(
        data["latitude"],
        errors="coerce"
    )

    data["longitude"] = pd.to_numeric(
        data["longitude"],
        errors="coerce"
    )

    data["mag"] = pd.to_numeric(
        data["mag"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["latitude", "longitude", "mag"]
    )

    data["time_sort"] = pd.to_datetime(
        data["time"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    data = data.sort_values(
        "time_sort",
        ascending=False,
        na_position="last"
    ).head(MAX_MAP_RECORDS)

    data = data.drop(columns=["time_sort"])

    records = []

    for record in data.to_dict(orient="records"):

        record["risk"] = calculate_risk_level(
            record["mag"],
            record["depth"]
        )

        for column in FEATURE_COLUMNS:

            if pd.isna(record[column]):
                record[column] = ""

        record["latitude"] = float(record["latitude"])
        record["longitude"] = float(record["longitude"])
        record["magnitude"] = float(record.pop("mag"))

        records.append(record)

    return records


# ============================================================
# HISTORY
# ============================================================

def get_history():

    history = []


    if not os.path.exists(
        HISTORY_FILE
    ):

        return history


    try:

        with open(
            HISTORY_FILE,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)


            if reader.fieldnames is None:

                return history


            reader.fieldnames = [
                str(field).strip()
                for field in reader.fieldnames
            ]


            for row in reader:

                number = row.get(
                    "Prediction No",
                    ""
                )

                timestamp = row.get(
                    "Timestamp",
                    ""
                )

                input_data = row.get(
                    "Input Data",
                    ""
                )

                prediction = row.get(
                    "Prediction",
                    ""
                )


                if (
                    not number
                    and not timestamp
                ):

                    continue


                history.append({

                    "number":
                    number,

                    "timestamp":
                    timestamp,

                    "input":
                    input_data,

                    "prediction":
                    prediction

                })


    except Exception as e:

        print(
            "History error:",
            e
        )


    return history


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    history = get_history()


    return render_template(

        "prediction.html",

        prediction_count=
        prediction_count,

        history=
        history,

        prediction_text=
        "Waiting for prediction..."

    )


# ============================================================
# PREDICTION
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    global prediction_count

    history = get_history()


    # ========================================================
    # GET ONLY THE 18 MODEL INPUTS
    # ========================================================

    raw_data = {

        "time":
        request.form.get(
            "time",
            ""
        ).strip(),

        "latitude":
        request.form.get(
            "latitude",
            ""
        ).strip(),

        "longitude":
        request.form.get(
            "longitude",
            ""
        ).strip(),

        "depth":
        request.form.get(
            "depth",
            ""
        ).strip(),

        "mag":
        request.form.get(
            "mag",
            ""
        ).strip(),

        "magType":
        request.form.get(
            "magType",
            ""
        ).strip(),

        "nst":
        request.form.get(
            "nst",
            ""
        ).strip(),

        "gap":
        request.form.get(
            "gap",
            ""
        ).strip(),

        "dmin":
        request.form.get(
            "dmin",
            ""
        ).strip(),

        "rms":
        request.form.get(
            "rms",
            ""
        ).strip(),

        "id":
        request.form.get(
            "id",
            ""
        ).strip(),

        "updated":
        request.form.get(
            "updated",
            ""
        ).strip(),

        "place":
        request.form.get(
            "place",
            ""
        ).strip(),

        "type":
        request.form.get(
            "type",
            ""
        ).strip(),

        "horizontalError":
        request.form.get(
            "horizontalError",
            ""
        ).strip(),

        "depthError":
        request.form.get(
            "depthError",
            ""
        ).strip(),

        "magError":
        request.form.get(
            "magError",
            ""
        ).strip(),

        "magNst":
        request.form.get(
            "magNst",
            ""
        ).strip()

    }


    # ========================================================
    # CHECK REQUIRED INPUTS
    # ========================================================

    for column in FEATURE_COLUMNS:

        if raw_data[column] == "":

            return render_template(

                "prediction.html",

                prediction_text=
                "Missing input: "
                + column,

                prediction_count=
                prediction_count,

                history=
                get_history()

            )


    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    data = pd.DataFrame(
        [raw_data],
        columns=FEATURE_COLUMNS,
        dtype=object
    )


    # ========================================================
    # CONVERT EVENT TIME
    # ========================================================

    try:

        data["time"] = [
            to_unix_seconds(raw_data["time"])
        ]

    except ValueError as e:

        print(
            "TIME ERROR:",
            e
        )

        return render_template(

            "prediction.html",

            prediction_text=
            str(e),

            prediction_count=
            prediction_count,

            history=
            get_history()

        )


    # ========================================================
    # CONVERT UPDATED TIME
    # ========================================================

    try:

        data["updated"] = [
            to_unix_seconds(raw_data["updated"])
        ]

    except ValueError as e:

        print(
            "UPDATED TIME ERROR:",
            e
        )

        return render_template(

            "prediction.html",

            prediction_text=
            str(e),

            prediction_count=
            prediction_count,

            history=
            get_history()

        )


    # ========================================================
    # CONVERT NUMERIC FEATURES
    # ========================================================

    for column in NUMERIC_COLUMNS:

        data[column] = pd.to_numeric(

            data[column],

            errors="coerce"

        )


    # ========================================================
    # CHECK NUMERIC FEATURES
    # ========================================================

    invalid_columns = []

    for column in NUMERIC_COLUMNS:

        if pd.isna(
            data.loc[0, column]
        ):

            invalid_columns.append(
                column
            )


    if invalid_columns:

        return render_template(

            "prediction.html",

            prediction_text=
            "Invalid numeric input: "
            + ", ".join(
                invalid_columns
            ),

            prediction_count=
            prediction_count,

            history=
            get_history()

        )


    # ========================================================
    # ENCODE CATEGORICAL FEATURES
    # ========================================================

    for column in CATEGORICAL_COLUMNS:

        encoder = encoders[column]

        value = str(
            raw_data[column]
        )


        if value in encoder.classes_:

            encoded_value = (
                encoder.transform(
                    [value]
                )[0]
            )

        else:

            # Unknown category
            # Use the first class from training

            encoded_value = 0


        data[column] = [encoded_value]


    # ========================================================
    # FINAL MODEL INPUT
    # ========================================================

    final_features = data[
        FEATURE_COLUMNS
    ].astype(float)


    # ========================================================
    # ML PREDICTION
    # ========================================================

    try:

        prediction = model.predict(
            final_features
        )

        output = prediction[0]


    except Exception as e:

        print(
            "MODEL ERROR:",
            e
        )

        return render_template(

            "prediction.html",

            prediction_text=
            "Prediction error: "
            + str(e),

            prediction_count=
            prediction_count,

            history=
            get_history()

        )


    # ========================================================
    # CONVERT PREDICTION TO DISPLAY TEXT
    # ========================================================

    output = str(output)


    # Do NOT assume that the model
    # must return 0 or 1.
    #
    # Your dataset contains a status value
    # such as "reviewed", so display the
    # actual model result.

    prediction_display = output


    # ========================================================
    # RISK LEVEL
    # ========================================================

    risk_level = calculate_risk_level(

        raw_data["mag"],

        raw_data["depth"]

    )
    # ========================================================
    # RECOMMENDATION
    # ========================================================

    recommendation_text = (
        get_recommendation(
            risk_level
        )
    )


    map_data = {

        "latitude": raw_data["latitude"],

        "longitude": raw_data["longitude"],

        "magnitude": raw_data["mag"],

        "depth": raw_data["depth"],

        "place": raw_data["place"],

        "risk": risk_level,

        "time": raw_data["time"]

    }


    # ========================================================
    # COUNT
    # ========================================================

    prediction_count += 1


    # ========================================================
    # TIMESTAMP
    # ========================================================

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


    # ========================================================
    # CREATE HISTORY FILE
    # ========================================================

    if not os.path.exists(
        HISTORY_FILE
    ):

        with open(

            HISTORY_FILE,

            "w",

            newline="",

            encoding="utf-8"

        ) as file:

            writer = csv.writer(file)

            writer.writerow([

                "Prediction No",

                "Timestamp",

                "Input Data",

                "Prediction"

            ])


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    with open(

        HISTORY_FILE,

        "a",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            prediction_count,

            timestamp,

            str(raw_data),

            prediction_display

        ])


    # ========================================================
    # GET HISTORY
    # ========================================================

    history = get_history()


    # ========================================================
    # RETURN RESULT
    # ========================================================

    return render_template(

        "prediction.html",

        prediction_text=
        "Prediction : "
        + prediction_display,

        prediction_count=
        prediction_count,

        history=
        history,

        recommendation_text=
        recommendation_text,

        risk_level=
        risk_level,

        map_data=
        map_data

    )


# ============================================================
# API
# ============================================================

@app.route(
    "/earthquake_map_data",
    methods=["GET"]
)
def earthquake_map_data():

    try:

        return jsonify({
            "success": True,
            "data": get_earthquake_map_data()
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route(
    "/predict_api",
    methods=["POST"]
)
def predict_api():

    try:

        request_data = request.get_json(
            force=True
        )


        # ====================================================
        # DATAFRAME
        # ====================================================

        record = pd.DataFrame(

            [request_data],

            columns=FEATURE_COLUMNS

        )


        # ====================================================
        # TIME
        # ====================================================

        record["time"] = [
            to_unix_seconds(request_data.get("time", ""))
        ]


        # ====================================================
        # UPDATED
        # ====================================================

        record["updated"] = [
            to_unix_seconds(request_data.get("updated", ""))
        ]


        # ====================================================
        # NUMERIC
        # ====================================================

        for column in NUMERIC_COLUMNS:

            record[column] = pd.to_numeric(

                record[column],

                errors="coerce"

            )


        # ====================================================
        # CATEGORICAL
        # ====================================================

        for column in CATEGORICAL_COLUMNS:

            encoder = encoders[column]

            value = str(
                request_data.get(
                    column,
                    ""
                )
            )


            if value in encoder.classes_:

                encoded_value = (
                    encoder.transform(
                        [value]
                    )[0]
                )

            else:

                encoded_value = 0


            record[column] = [encoded_value]


        # ====================================================
        # FINAL INPUT
        # ====================================================

        final_features = record[
            FEATURE_COLUMNS
        ].astype(float)


        # ====================================================
        # PREDICTION
        # ====================================================

        prediction = model.predict(
            final_features
        )


        output = str(
            prediction[0]
        )


        # ====================================================
        # RISK
        # ====================================================

        risk_level = calculate_risk_level(

            request_data.get(
                "mag",
                0
            ),

            request_data.get(
                "depth",
                0
            )

        )


        return jsonify({

            "prediction":
            output,

            "risk_level":
            risk_level

        })


    except Exception as e:

        return jsonify({

            "error":
            str(e)

        }), 400


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    app.run()