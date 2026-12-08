import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).absolute().parent
DATASET_DIR = ROOT / "dataset"
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15

keras.utils.set_random_seed(42)

train_ds = keras.utils.image_dataset_from_directory(
    str(DATASET_DIR / "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=42,
)
class_names = train_ds.class_names
if len(class_names) < 2:
    raise SystemExit("В dataset/train должно быть минимум два класса.")

val_ds = keras.utils.image_dataset_from_directory(
    str(DATASET_DIR / "val"),
    class_names=class_names,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10),
])
train_aug = train_ds.map(lambda imgs, lbls: (augment(imgs, training=True), lbls))

backbone = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    alpha=1.0,
    include_top=False,
    weights="imagenet",
)
backbone.trainable = False

inputs = keras.Input(shape=(*IMG_SIZE, 3), name="image")
x = layers.Rescaling(1 / 127.5, offset=-1.0)(inputs)
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = keras.Model(inputs, outputs, name="room_classifier")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

stopper = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)
model.fit(train_aug, validation_data=val_ds, epochs=EPOCHS, callbacks=[stopper])

keras_file = ROOT / "model.keras"
onnx_file = ROOT / "model.onnx"
classes_file = ROOT / "classes.json"

model.save(keras_file)
model.export(onnx_file, format="onnx")
classes_file.write_text(json.dumps(class_names, ensure_ascii=False), encoding="utf-8")
print(
    f"Сохранено: {keras_file.name} ({keras_file.stat().st_size / 1024 / 1024:.2f} МиБ), "
    f"{onnx_file.name} ({onnx_file.stat().st_size / 1024 / 1024:.2f} МиБ), {classes_file.name}."
)

test_ds = keras.utils.image_dataset_from_directory(
    str(DATASET_DIR / "test"),
    class_names=class_names,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)
test_metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
print(f"Тестовая accuracy: {test_metrics['accuracy']:.1%}")

batch_x, _ = next(iter(test_ds))
batch_np = batch_x.numpy().astype(np.float32)
keras_out = model.predict(batch_np, verbose=0)

ort_session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
in_name = ort_session.get_inputs()[0].name
onnx_out = ort_session.run(None, {in_name: batch_np})[0]
diff = float(np.max(np.abs(keras_out - onnx_out)))
print(f"Сверка Keras vs ONNX Runtime: max_diff = {diff:.2e}")
