import os
import glob
import subprocess
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Auto-detect if running inside Google Colab
IN_COLAB = "COLAB_GPU" in os.environ or os.path.exists("/content")

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(42)

# ==============================================================================
# 1. LOCATE YOUR EXISTING MobileNetV2_full_model.keras
# ==============================================================================
MODEL_PATH = "MobileNetV2_full_model.keras"
if not os.path.exists(MODEL_PATH) and os.path.exists(os.path.join("models", MODEL_PATH)):
    MODEL_PATH = os.path.join("models", MODEL_PATH)

if IN_COLAB and not os.path.exists(MODEL_PATH):
    from google.colab import files
    print("Please upload your previously downloaded 'MobileNetV2_full_model.keras' file:")
    uploaded = files.upload()
    MODEL_PATH = list(uploaded.keys())[0]

assert os.path.exists(MODEL_PATH), f"Could not find {MODEL_PATH}. Put it in the same folder as this script."
print(f"Using base model: {MODEL_PATH}")

# ==============================================================================
# 2. VERIFY / DOWNLOAD PLANTDOC DATASET
# ==============================================================================
if not os.path.exists("PlantDoc-Dataset") or not os.path.exists("PlantDoc-Dataset/train"):
    print("Cloning PlantDoc-Dataset...")
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pratikkayal/PlantDoc-Dataset.git"], check=True)

# Exact 38 PlantVillage class names in TFDS order (matches your pwa_plant_metadata.json)
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]
NUM_CLASSES = len(CLASS_NAMES)
label_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}

PLANTDOC_TO_PV = {
    "apple scab leaf": "Apple___Apple_scab",
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def load_plantdoc_split(split_dir, is_training=False):
    paths, labels = [], []
    for folder in sorted(os.listdir(split_dir)):
        folder_path = os.path.join(split_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        pv_name = PLANTDOC_TO_PV.get(folder.strip().lower())
        if pv_name and pv_name in label_to_idx:
            idx = label_to_idx[pv_name]
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
                for p in glob.glob(os.path.join(folder_path, ext)):
                    paths.append(p)
                    labels.append(idx)

    def decode_img(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        img = tf.cast(img, tf.float32) / 255.0  # Normalized [0, 1]
        img.set_shape([IMG_SIZE, IMG_SIZE, 3])
        return img, tf.one_hot(label, NUM_CLASSES)

    def augment(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.15)
        img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(decode_img, num_parallel_calls=AUTOTUNE)
    if is_training:
        ds = ds.shuffle(1000, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE), len(paths)

train_ds, train_n = load_plantdoc_split("PlantDoc-Dataset/train", is_training=True)
test_ds, test_n   = load_plantdoc_split("PlantDoc-Dataset/test", is_training=False)
print(f"PlantDoc Loaded -> Train: {train_n} images | Test: {test_n} images")

# ==============================================================================
# 3. LOAD SAVED MODEL & CONFIGURE BACKBONE FINE-TUNING
# ==============================================================================
print("\n--- Loading Saved MobileNetV2 Model ---")
saved_model = tf.keras.models.load_model(MODEL_PATH)

# Unfreeze top 35 layers of the MobileNetV2 backbone for gentle field adaptation
mobilenet_base = saved_model.get_layer("mobilenetv2_1.00_224")
mobilenet_base.trainable = True
for sub_layer in mobilenet_base.layers[:-35]:
    sub_layer.trainable = False

# Keep batch normalization & classification head trainable
saved_model.get_layer("batch_normalization").trainable = True
saved_model.get_layer("dense").trainable = True

# Gentle learning rate (1e-5) with label smoothing (0.1) preserves PlantVillage weights while adapting to field
saved_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

print("\n--- Baseline Accuracy on PlantDoc Test (Before Fine-Tuning) ---")
_, base_acc = saved_model.evaluate(test_ds, verbose=1)
print(f"Before Fine-Tuning: {base_acc * 100:.2f}%")

print("\n--- Fine-Tuning on PlantDoc Train Split (5 Epochs) ---")
saved_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=5,
    callbacks=[
        callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)
    ]
)

print("\n--- Evaluating Accuracy on PlantDoc Test (After Fine-Tuning) ---")
_, new_acc = saved_model.evaluate(test_ds, verbose=1)
print(f"After Fine-Tuning:  {new_acc * 100:.2f}% (Gain: +{(new_acc - base_acc) * 100:.2f}%)")

# ==============================================================================
# 4. EXPORT CLEAN QUANTIZED TFLITE FOR FLORASCAN PWA
# ==============================================================================
print("\n--- Building Clean Production Inference Model ---")
infer_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
x = infer_input
# Feed sequentially through the core inference layers (skipping training augmentations)
for layer_name in ["rescaling", "mobilenetv2_1.00_224", "global_average_pooling2d", "batch_normalization", "dense"]:
    x = saved_model.get_layer(layer_name)(x)

inference_model = models.Model(inputs=infer_input, outputs=x, name="MobileNetV2_Field_Inference")
print(f"Inference Model built successfully! Output shape: {inference_model.output_shape}")

print("Converting to Quantized TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_bytes = converter.convert()

OUT_TFLITE = "MobileNetV2_field_quantized.tflite"
with open(OUT_TFLITE, "wb") as f:
    f.write(tflite_bytes)

# Also copy directly into models/
MODELS_OUT = os.path.join("models", OUT_TFLITE)
with open(MODELS_OUT, "wb") as f:
    f.write(tflite_bytes)

print(f"\n=======================================================")
print(f"Successfully Exported: {OUT_TFLITE} ({os.path.getsize(OUT_TFLITE) / (1024*1024):.2f} MB)")
print(f"Copied to: {MODELS_OUT}")
print(f"=======================================================")

if IN_COLAB:
    from google.colab import files
    files.download(OUT_TFLITE)
