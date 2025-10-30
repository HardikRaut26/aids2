from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS


MODEL_PATH = os.environ.get("MODEL_PATH", "model_streamlined.joblib")

app = Flask(__name__)
CORS(app)

_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Train it first: python train.py"
            )
        _model = joblib.load(MODEL_PATH)
    return _model


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload: Dict[str, Any] = request.get_json(force=True, silent=True) or {}
    if not payload:
        return jsonify({"error": "Empty or invalid JSON"}), 400

    # Expect a single sample as a JSON object or a list of objects under "instances"
    if "instances" in payload and isinstance(payload["instances"], list):
        data_input = payload["instances"]
    else:
        data_input = [payload]

    model = get_model()
    try:
        # Pandas DataFrame allows flexible column order; ColumnTransformer handles alignment
        import pandas as pd

        X = pd.DataFrame(data_input)
        preds = model.predict(X)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Ensure native Python types for JSON serialization
    predictions = [float(p) for p in preds]
    # If single object posted, return single value for convenience
    if "instances" not in payload:
        return jsonify({"prediction": predictions[0]})
    return jsonify({"predictions": predictions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Flask API server")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to listen on (overrides PORT env if provided)",
    )
    args = parser.parse_args()

    port = args.port if args.port is not None else int(os.environ.get("PORT", 5000))
    app.run(host=args.host, port=port)


