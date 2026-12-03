import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

DATA_DIR = "binary_dataset"
EXTRACTOR_OUT = "feature_extractor.keras"
XGB_OUT = "xgb_baby_classifier.json"
CLASSES_OUT = "class_names.json"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def train_hybrid():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    class_names = train_ds.class_names
    assert len(class_names) == 2, f"Expected 2 folders (Distress, Normal), found: {class_names}"
    print("Classes detected:", class_names)
    with open(CLASSES_OUT, "w") as f:
        json.dump(class_names, f)

    y_train_all = np.concatenate([y.numpy().flatten() for _, y in train_ds], axis=0).astype(int)
    weights = compute_class_weight("balanced", classes=np.unique(y_train_all), y=y_train_all)
    class_weight_dict = dict(enumerate(weights))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds_aug = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds_clean = val_ds.cache().prefetch(AUTOTUNE)

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.06),
        layers.RandomBrightness(0.1),
        layers.RandomContrast(0.1),
    ])

    base_model = tf.keras.applications.EfficientNetV2B0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    embedding_layer = layers.GlobalAveragePooling2D(name="face_embedding")(x)
    x = layers.BatchNormalization()(embedding_layer)
    x = layers.Dense(256, activation="swish")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    cnn_model = models.Model(inputs, outputs)
    loss_fn = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05)

    # --- STAGE 1: Adapt Classifier Head ---
    cnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"]
    )
    print("\n--- Stage 1: Warming Up CNN Head ---")
    cnn_model.fit(
        train_ds_aug,
        validation_data=val_ds_clean,
        epochs=8,
        class_weight=class_weight_dict,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)]
    )

    # --- STAGE 2: Fine-Tune Top 60 CNN Layers for Infant Facial Features ---
    base_model.trainable = True
    for layer in base_model.layers[:-60]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=4e-5,
        decay_steps=15 * len(train_ds_aug),
        alpha=1e-6
    )

    cnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=loss_fn,
        metrics=["accuracy"]
    )
    print("\n--- Stage 2: Fine-Tuning EfficientNetV2B0 Backbone ---")
    cnn_model.fit(
        train_ds_aug,
        validation_data=val_ds_clean,
        epochs=15,
        class_weight=class_weight_dict,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)]
    )

    # Build clean inference feature extractor (without random augmentation)
    clean_input = tf.keras.Input(shape=(224, 224, 3))
    clean_feats = base_model(clean_input, training=False)
    clean_embedding = layers.GlobalAveragePooling2D()(clean_feats)
    feature_extractor = models.Model(clean_input, clean_embedding)
    feature_extractor.save(EXTRACTOR_OUT)

    # --- STAGE 3: Extract Clean Embeddings & Train XGBoost ---
    print("\n--- Stage 3: Extracting Embeddings & Training XGBoost ---")
    # Reload unshuffled training dataset so every image matches its label cleanly
    train_ds_eval = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="binary"
    )

    def get_embeddings(ds):
        embs, lbls = [], []
        for imgs, labels in ds:
            embs.append(feature_extractor.predict(imgs, verbose=0))
            lbls.append(labels.numpy().flatten())
        return np.vstack(embs), np.concatenate(lbls).astype(int)

    X_train, y_train = get_embeddings(train_ds_eval)
    X_val, y_val = get_embeddings(val_ds_clean)

    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_pos = float(neg_count / max(pos_count, 1))

    xgb_clf = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42
    )

    xgb_clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    xgb_clf.save_model(XGB_OUT)

    print("\n--- Hybrid (EfficientNetV2B0 + XGBoost) Validation Report ---")
    val_preds = xgb_clf.predict(X_val)
    print(classification_report(y_val, val_preds, target_names=class_names))
    print("Confusion Matrix:\n", confusion_matrix(y_val, val_preds))
    print(f"\nSaved '{EXTRACTOR_OUT}', '{XGB_OUT}', and '{CLASSES_OUT}'.")

if __name__ == "__main__":
    train_hybrid()
