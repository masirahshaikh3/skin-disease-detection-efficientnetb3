import numpy as np
import matplotlib.pyplot as plt
import json
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import precision_recall_curve, average_precision_score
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

# Convert to list
class_labels = list(class_indices.keys())

print("Classes:", class_labels)


# ---------------------
# TEST DATA
# ---------------------

test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False   # ✅ VERY IMPORTANT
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


# ---------------------
# MULTI-CLASS PR CURVE
# ---------------------

plt.figure(figsize=(10,7))

for i in range(NUM_CLASSES):
    precision, recall, _ = precision_recall_curve(
        y_true_bin[:, i],
        y_scores[:, i]
    )

    ap_score = average_precision_score(
        y_true_bin[:, i],
        y_scores[:, i]
    )

    plt.plot(recall, precision, label=f"{class_labels[i]} (AP={ap_score:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()

plt.savefig("model/pr_curve_multiclass.png")
plt.show()


# ---------------------
# MICRO-AVERAGE PR CURVE
# ---------------------

precision_micro, recall_micro, _ = precision_recall_curve(
    y_true_bin.ravel(),
    y_scores.ravel()
)

ap_micro = average_precision_score(
    y_true_bin,
    y_scores,
    average="micro"
)

plt.figure()

plt.plot(recall_micro, precision_micro,
         label=f"Micro-average (AP={ap_micro:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Micro-Average PR Curve")
plt.legend()
plt.grid()

plt.savefig("model/pr_curve_micro.png")
plt.show()


# ---------------------
# PRINT SCORES
# ---------------------

print("\nAverage Precision Scores:")

for i in range(NUM_CLASSES):
    ap = average_precision_score(y_true_bin[:, i], y_scores[:, i])
    print(f"{class_labels[i]}: {ap:.4f}")

print(f"\nMicro-average AP: {ap_micro:.4f}")