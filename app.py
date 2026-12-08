import os
import pickle

from flask import Flask, jsonify, render_template, request
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT",
]

app = Flask(__name__)
with open(os.path.join(BASE_DIR, "regmodel.pkl"), "rb") as f:
    regmodel = pickle.load(f)
with open(os.path.join(BASE_DIR, "scaling.pkl"), "rb") as f:
    scalar = pickle.load(f)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict_api", methods=["POST"])
def predict_api():
    data = request.json["data"]
    features = np.array([float(data[col]) for col in FEATURES], dtype=float).reshape(1, -1)
    new_data = scalar.transform(features)
    output = regmodel.predict(new_data)
    return jsonify(float(output[0]))


@app.route("/predict", methods=["POST"])
def predict():
    data = [float(request.form[col]) for col in FEATURES]
    final_input = scalar.transform(np.array(data, dtype=float).reshape(1, -1))
    output = float(regmodel.predict(final_input)[0])
    return render_template(
        "home.html",
        prediction_text=f"Prix estimé : {output:.2f} k$ (environ {output * 1000:,.0f} $)",
    )


if __name__ == "__main__":
    app.run(debug=True)
