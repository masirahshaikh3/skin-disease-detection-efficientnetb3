import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.layers import BatchNormalization, Dropout

from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau

from sklearn.utils.class_weight import compute_class_weight


IMG_SIZE = 380   # EfficientNetB4 size
BATCH_SIZE = 16
EPOCHS = 40

TRAIN_DIR="dataset/train"
TEST_DIR="dataset/test"


# ---------------------
# Data Generator
# ---------------------

train_gen = ImageDataGenerator(

    preprocessing_function=preprocess_input,

    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8,1.2]

)

test_gen = ImageDataGenerator(

    preprocessing_function=preprocess_input

)


train_data = train_gen.flow_from_directory(

    TRAIN_DIR,
    target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"

)

test_data = test_gen.flow_from_directory(

    TEST_DIR,
    target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"

)

NUM_CLASSES=train_data.num_classes

print("Classes :",NUM_CLASSES)


# ---------------------
# Class Weight
# ---------------------

labels=train_data.classes

class_weights=compute_class_weight(

    class_weight="balanced",
    classes=np.unique(labels),
    y=labels

)

class_weights=dict(enumerate(class_weights))


# ---------------------
# EfficientNet Model
# ---------------------

base_model=EfficientNetB4(

    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE,IMG_SIZE,3)

)


# freeze layers

for layer in base_model.layers:

    layer.trainable=False


x=base_model.output

x=GlobalAveragePooling2D()(x)

x=BatchNormalization()(x)

x=Dense(512,activation="relu")(x)

x=Dropout(0.5)(x)

output=Dense(NUM_CLASSES,activation="softmax")(x)


model=Model(base_model.input,output)


model.compile(

optimizer=tf.keras.optimizers.Adam(1e-4),

loss="categorical_crossentropy",

metrics=["accuracy"]

)


callbacks=[

EarlyStopping(

patience=6,

restore_best_weights=True

),

ReduceLROnPlateau(

patience=3,

factor=0.3

)

]


# ---------------------
# TRAIN
# ---------------------

model.fit(

train_data,

validation_data=test_data,

epochs=EPOCHS,

class_weight=class_weights,

callbacks=callbacks

)


# ---------------------
# Fine Tune
# ---------------------

for layer in base_model.layers[-80:]:

 layer.trainable=True


model.compile(

optimizer=tf.keras.optimizers.Adam(1e-5),

loss="categorical_crossentropy",

metrics=["accuracy"]

)


model.fit(

train_data,

validation_data=test_data,

epochs=15,

class_weight=class_weights

)



# ---------------------
# SAVE
# ---------------------

os.makedirs("model",exist_ok=True)

model.save("model/skin_disease_model.keras")


with open("model/class_labels.json","w") as f:

 json.dump(train_data.class_indices,f)


print("MODEL SAVED SUCCESSFULLY")
