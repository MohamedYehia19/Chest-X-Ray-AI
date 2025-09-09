import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np
import os

train_dir = r"C:/Users/LAP/Desktop/X_ray/chest_xray/train"
val_dir   = r"C:/Users/LAP/Desktop/X_ray/chest_xray/val"
test_dir  = r"C:/Users/LAP/Desktop/X_ray/chest_xray/test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data Generators مع Augmentation للتراين بس
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


print("Class indices:", train_gen.class_indices)

# (VGG16 + Fine-Tuning)
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))

# نقفل أول 15 Layer ونفتح الباقي
for layer in base_model.layers[:15]:
    layer.trainable = False
for layer in base_model.layers[15:]:
    layer.trainable = True

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(3, activation="softmax")   #    (covid, normal, pneumonia)
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # Learning rate صغير علشان fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint("best_chest_xray.h5", save_best_only=True, monitor="val_loss")

# Training
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=[early_stop, checkpoint]
)

# Evaluation
test_loss, test_acc = model.evaluate(test_gen)
print("✅ Test Accuracy:", test_acc)


model.save("final_chest_xray.keras")


