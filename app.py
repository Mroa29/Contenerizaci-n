# -*- coding: utf-8 -*-
"""API Flask para servir un modelo de clasificación entrenado (Iris).
Rutas:
    GET  /           -> mensaje de salud
    POST /predict    -> recibe JSON {"features": [float, float, float, float]} y responde {"prediction": str}
"""

from flask import Flask, request, jsonify
from joblib import load
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

@app.get("/")
def root():
    exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "ok",
        "message": "API lista. Usa POST /predict",
        "model_loaded": exists
    }), 200

@app.post("/predict")
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type debe ser application/json"}), 400

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "JSON inválido"}), 400

    if "features" not in payload:
        return jsonify({"error": "Falta la clave 'features'"}), 400

    features = payload["features"]

    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "No se encontró 'model.pkl'. Entrena primero ejecutando: python train_model.py"}), 500

    try:
        bundle = load(MODEL_PATH)
        feature_count = bundle.get("feature_count", 4)
        class_names = bundle.get("class_names", ["class_0", "class_1", "class_2"])
        model = bundle["model"]
    except Exception as e:
        return jsonify({"error": "No fue posible cargar el modelo", "details": str(e)}), 500

    if not isinstance(features, (list, tuple)):
        return jsonify({"error": "'features' debe ser una lista numérica"}), 400
    if len(features) != feature_count:
        return jsonify({"error": f"'features' debe tener longitud {feature_count}"}), 400

    try:
        x = np.array(features, dtype=float).reshape(1, -1)
    except Exception:
        return jsonify({"error": "Todos los elementos de 'features' deben ser numéricos"}), 400

    try:
        pred_idx = int(model.predict(x)[0])
        pred_label = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else str(pred_idx)
        return jsonify({"prediction": pred_label, "prediction_index": pred_idx}), 200
    except Exception as e:
        return jsonify({"error": "Error realizando la predicción", "details": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
