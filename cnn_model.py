"""
Independent Convolutional Neural Network (CNN) classifier using TensorFlow / Keras.

This model runs completely independently (no fusion with classical features),
uses the exact same train/test split for fair comparison, and saves/loads
as an independent `.keras` model.
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union

import cv2
import numpy as np

from config import CATEGORIES, CNN_BATCH_SIZE, CNN_EPOCHS, CNN_IMG_SIZE, RANDOM_STATE
from image_processing import ProcessingConfig, process_image_pipeline


def prepare_cnn_image(
    image_or_path: Union[str, np.ndarray],
    target_size: Tuple[int, int] = CNN_IMG_SIZE,
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    """
    Loads an image and prepares a normalized float32 (H, W, 3) RGB tensor in [0, 1].
    """
    if isinstance(image_or_path, str):
        image = cv2.imread(image_or_path)
    elif isinstance(image_or_path, np.ndarray):
        image = image_or_path
    else:
        raise TypeError(f"Unsupported image input type: {type(image_or_path)}")

    if image is None:
        return None

    resized = cv2.resize(image, target_size)

    if proc_config is not None and proc_config.has_active_filters():
        processed, _ = process_image_pipeline(resized, proc_config)
        if processed.ndim == 2:
            rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    else:
        if resized.ndim == 2:
            rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        elif resized.shape[2] == 4:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    return (rgb.astype(np.float32) / 255.0)


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (CNN_IMG_SIZE[1], CNN_IMG_SIZE[0], 3),
    num_classes: int = len(CATEGORIES),
    random_state: int = RANDOM_STATE,
):
    """Builds and compiles an independent TensorFlow/Keras CNN classifier."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(int(random_state))

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),

            layers.Flatten(),
            layers.Dropout(0.40),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="RPS_CNN",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
    random_state: int = RANDOM_STATE,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Trains the independent CNN strictly on `X_train` and `y_train`.
    Uses a small validation split drawn ONLY from `X_train` for EarlyStopping.
    """
    from tensorflow import keras

    rng = np.random.RandomState(int(random_state))
    perm = rng.permutation(len(X_train))
    X_shuf = X_train[perm]
    y_shuf = y_train[perm]

    model = build_cnn_model(
        input_shape=X_shuf.shape[1:],
        num_classes=len(CATEGORIES),
        random_state=random_state,
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    class _LogCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if log_cb and logs:
                acc = logs.get("accuracy", 0.0) * 100.0
                val_acc = logs.get("val_accuracy", 0.0) * 100.0
                loss = logs.get("loss", 0.0)
                val_loss = logs.get("val_loss", 0.0)
                log_cb(
                    f"  [CNN Epoch {epoch + 1}/{epochs}] "
                    f"loss={loss:.4f}, acc={acc:.2f}% | val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%"
                )

    history = model.fit(
        X_shuf,
        y_shuf,
        epochs=int(epochs),
        batch_size=int(batch_size),
        validation_split=0.12,
        callbacks=[early_stop, _LogCallback()],
        verbose=0,
    )
    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}


def save_cnn_model(model: Any, filepath: str) -> None:
    model.save(filepath)


def load_cnn_model(filepath: str) -> Any:
    import tensorflow as tf
    return tf.keras.models.load_model(filepath)


def predict_cnn_batch(model: Any, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (predicted_class_indices, class_probabilities)."""
    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs
