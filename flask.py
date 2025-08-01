from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

models = {
    "logistic_regression": pickle.load(open("wild.pkl", "rb")),
    "decision_tree": pickle.load(open("flood.pkl", "rb")),
    "random_forest": pickle.load(open("earthquake.pkl", "rb")),
}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    model_name = data.get("model", "logistic_regression")
    features = np.array(data["features"]).reshape(1, -1)

    if model_name in models:
        prediction = models[model_name].predict(features)[0]
        return jsonify({"model": model_name, "prediction": prediction})
    else:
        return jsonify({"error": "Invalid model name"}), 400

if __name__ == "__main__":
    app.run(debug=True)
