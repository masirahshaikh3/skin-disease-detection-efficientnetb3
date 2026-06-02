import numpy as np
import matplotlib.pyplot as plt
import json
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import label_binarize


# ---------------------
# CONFIG
# ---------------------

IMG_SIZE = 380
BATCH_SIZE = 16
TEST_DIR = "dataset/test"


# ---------------------
# LOAD MODEL
# ---------------------

model = tf.keras.models.load_model("model/skin_disease_model.keras")
print("Model loaded successfully")


# ---------------------
# LOAD CLASS LABELS
# ---------------------

with open("model/class_labels.json", "r") as f:
    class_indices = json.load(f)

class_labels = list(class_indices.keys())
print("Classes:", class_labels)


# ---------------------
# LOAD TEST DATA
# ---------------------

test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False   # VERY IMPORTANT
)


# ---------------------
# GET PREDICTIONS
# ---------------------

test_data.reset()

y_scores = model.predict(test_data, verbose=1)
y_true = test_data.classes

NUM_CLASSES = test_data.num_classes

# One-hot encoding
y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))


# =========================================================
# 🔥 PRECISION vs THRESHOLD GRAPH
# =========================================================

plt.figure(figsize=(10,7))

for i in range(NUM_CLASSES):
    precision, recall, thresholds = precision_recall_curve(
        y_true_bin[:, i],
        y_scores[:, i]
    )

    # thresholds is smaller by 1 → adjust precision
    plt.plot(thresholds, precision[:-1], label=f"{class_labels[i]}")

plt.xlabel("Threshold")
plt.ylabel("Precision")
plt.title("Precision vs Threshold")
plt.legend()
plt.grid()

plt.savefig("model/precision_vs_threshold.png")
plt.show()


# =========================================================
# 🔥 RECALL vs THRESHOLD GRAPH
# =========================================================

plt.figure(figsize=(10,7))

for i in range(NUM_CLASSES):
    precision, recall, thresholds = precision_recall_curve(
        y_true_bin[:, i],
        y_scores[:, i]
    )

    plt.plot(thresholds, recall[:-1], label=f"{class_labels[i]}")

plt.xlabel("Threshold")
plt.ylabel("Recall")
plt.title("Recall vs Threshold")
plt.legend()
plt.grid()

plt.savefig("model/recall_vs_threshold.png")
plt.show()


print("\nGraphs saved in 'model/' folder")