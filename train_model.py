
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from pathlib import Path
import numpy as np

# =====================================
# SETTINGS
# =====================================

DATASET_DIR = Path("dataset")
MODEL_DIR = Path("models")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
SEED = 123

tf.keras.utils.set_random_seed(SEED)
MODEL_DIR.mkdir(exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names

print("\nCategories:", class_names)

if len(class_names) != 7:
    raise ValueError("Expected exactly 7 categories.")

# =====================================
# CLASS COUNTS
# =====================================

all_labels = []

for _, labels in train_ds:
    all_labels.extend(labels.numpy().tolist())

class_counts = np.bincount(
    all_labels,
    minlength=len(class_names)
)

print("\nTraining image counts:")

for name, count in zip(class_names, class_counts):
    print(f"{name}: {count}")

if np.any(class_counts == 0):
    raise ValueError("A category has no training images.")

# =====================================
# BALANCED CLASS WEIGHTS
# =====================================

total_samples = np.sum(class_counts)

weights = np.sqrt(
    total_samples / (len(class_names) * class_counts)
)

weights = weights / np.mean(weights)
weights = np.clip(weights, 0.5, 3.0)

class_weights = {
    i: float(weights[i])
    for i in range(len(class_names))
}

print("\nClass weights:")

for name, weight in zip(class_names, weights):
    print(f"{name}: {weight:.3f}")

# =====================================
# DATASET OPTIMIZATION
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =====================================
# DATA AUGMENTATION
# =====================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
])

# =====================================
# MOBILENETV2
# =====================================

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# =====================================
# BUILD MODEL
# =====================================

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)
x = layers.Lambda(preprocess_input)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# =====================================
# CALLBACKS
# =====================================

checkpoint = ModelCheckpoint(
    str(MODEL_DIR / "best_waste_classifier.keras"),
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stopping,
    reduce_lr
]

# =====================================
# PHASE 1
# =====================================

print("\n========== PHASE 1 ==========")

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# PHASE 2
# =====================================

print("\n========== PHASE 2 ==========")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# SAVE BEST MODEL
# =====================================

print("\nLoading best checkpoint...")

best_model = tf.keras.models.load_model(
    str(MODEL_DIR / "best_waste_classifier.keras")
)

best_model.save(
    str(MODEL_DIR / "waste_classifier.keras")
)

with open(
    MODEL_DIR / "class_names.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(class_names))

print("\n================================")
print("AI MODEL TRAINING COMPLETED!")
print("Best model saved successfully.")
print("Categories:", class_names)
print("================================")
