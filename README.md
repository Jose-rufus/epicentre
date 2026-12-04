# EpiCentre

**An Intelligent Earthquake Prediction and Monitoring System Using Machine Learning**

EpiCentre is a Flask dashboard for exploring earthquake catalog records on a map. A decision tree classifies the catalog review status of recorded events, such as automatic or reviewed. The dashboard also shows an illustrative risk category based on the recorded magnitude and depth. This student project works with existing event records and is intended for educational use.

![EpiCentre system architecture](system-architecture-simple.svg)

## Run locally

Use Python 3.11 or newer. Create a virtual environment named `.venv` with `python -m venv .venv`, then activate it for your shell.

```shell
python -m pip install -r requirements.txt
```

1. Export earthquake records as CSV from the [USGS Earthquake Catalog](https://earthquake.usgs.gov/earthquakes/search/). Select **Any** under **Review Status** to include both automatic and reviewed records. The export must include the event fields listed in `model.py`, including `status`.
2. Save the CSV in the repository root as `earthquake1826_2026.csv`.
3. Train the model and start the local dashboard.

```shell
python model.py
python app.py
```

Open http://127.0.0.1:5000. Reloading the map uses the local CSV. Run the training command again when replacing the dataset. The model, encoders, catalog CSV, and prediction history are stored locally. Generate the model and encoders from trusted data with the included training script.
