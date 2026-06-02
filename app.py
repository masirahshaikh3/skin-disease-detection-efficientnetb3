import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import json
from utils import preprocess_image

app = Flask(__name__)

MODEL_PATH = "model/skin_disease_model.keras"
LABELS_PATH = "model/class_labels.json"
UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH) as f:
    class_indices = json.load(f)

class_labels = {v: k.replace("_", " ") for k, v in class_indices.items()}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = confidence = image_path = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            image_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(image_path)

            img = preprocess_image(image_path)
            preds = model.predict(img)

            idx = int(np.argmax(preds))
            confidence = round(float(np.max(preds) * 100), 2)
            prediction = class_labels[idx]

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)
