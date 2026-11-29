import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# Keep laptop CPU responsive & cool during training
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

DATA_DIR = "cropped_dataset"
MODEL_OUT = "baby_expression_model.keras"
CLASSES_OUT = "class_names.json"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32

def train():
    # 1. Load 80/20 train-validation split before augmentation
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print("Detected Classes:", class_names)

    with open(CLASSES_OUT, "w") as f:
        json.dump(class_names, f)

    # 2. Balanced class weights
    train_labels = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weight_dict = dict(enumerate(weights))
    print("Class Weights:", class_weight_dict)

    # 3. Cache in RAM for fast CPU training
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(500).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # 4. Data augmentation (training only)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.1),
    ])

    # 5. Pretrained ResNet50V2 Backbone (stronger facial feature representation than MobileNetV2)
    base_model = tf.keras.applications.ResNet50V2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(160, 160, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.resnet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)

    model = models.Model(inputs, outputs)

    # --- PHASE 1: Train classification head ---
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("\n--- Phase 1: Training Classifier Head ---")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weight_dict,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=3,
                restore_best_weights=True
            )
        ]
    )

    # --- PHASE 2: Fine-tune top 30 layers while keeping BatchNorm frozen ---
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\n--- Phase 2: Fine-Tuning Top 30 ResNet50V2 Layers ---")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weight_dict,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=3,
                restore_best_weights=True
            )
        ]
    )

    # 6. Evaluate per-class accuracy & confusion matrix
    print("\n--- Validation Evaluation Report ---")
    y_true = []
    y_pred = []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print(classification_report(y_true, y_pred, target_names=class_names))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

    model.save(MODEL_OUT)
    print(f"\nSaved '{MODEL_OUT}' and '{CLASSES_OUT}'.")

if __name__ == "__main__":
    train()