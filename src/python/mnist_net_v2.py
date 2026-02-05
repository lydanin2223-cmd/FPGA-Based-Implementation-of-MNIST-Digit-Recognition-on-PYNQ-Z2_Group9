import numpy as np
import cv2
import os
import time
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense
from sklearn.utils import shuffle
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
dataset_dir = 'E:/FPGA_AI/FPGA_AI/src/python/MNIST_Dataset_JPG'
dims = (10, 10)
EPOCHS = 50
BATCH_SIZE = 128

# Force CPU only
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ============================================================
# LOAD DATASET
# ============================================================
print("Loading dataset...")

train_images, train_labels = [], []
test_images, test_labels = [], []

for split in ["training", "testing"]:
    for label in range(10):
        folder = f"{dataset_dir}/MNIST_JPG_{split}/{label}/"
        for filename in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, filename), 0)
            if img is None:
                continue
            img = cv2.resize(img, dims, interpolation=cv2.INTER_AREA)
            img = img.astype("float32") / 255.0

            if split == "training":
                train_images.append(img)
                train_labels.append(label)
            else:
                test_images.append(img)
                test_labels.append(label)

train_images = np.asarray(train_images)
test_images = np.asarray(test_images)
train_labels = np.asarray(train_labels, dtype=np.uint8)
test_labels = np.asarray(test_labels, dtype=np.uint8)

train_images, train_labels = shuffle(train_images, train_labels)
test_images, test_labels = shuffle(test_images, test_labels)

print("Training samples:", len(train_images))
print("Testing samples :", len(test_images))

# ============================================================
# MODEL
# ============================================================
model = Sequential([
    Flatten(input_shape=dims),
    Dense(32, activation='relu', use_bias=False),
    Dense(16, activation='relu', use_bias=False),
    Dense(10, activation='softmax', use_bias=False),
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# TRAIN
# ============================================================
history = model.fit(
    train_images,
    train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)

# ============================================================
# EVALUATE (TIMING)
# ============================================================
start_t = time.time()
loss, acc = model.evaluate(test_images, test_labels, verbose=0)
eval_t = time.time() - start_t

print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {acc:.4f}")
print(f"Eval time ({len(test_images)} imgs): {eval_t:.4f}s")
print(f"Per image     : {eval_t/len(test_images):.6f}s")

# ============================================================
# EXPORT WEIGHTS (FPGA)
# ============================================================
print("Exporting weights...")

for w in range(1, len(model.layers)):
    W = model.layers[w].weights[0].numpy()
    fname = f"layer_{w}_weights.txt"

    with open(fname, "w") as f:
        f.write("{\n")
        for i in range(W.shape[0]):
            f.write("{")
            for j in range(W.shape[1]):
                f.write(f"{W[i][j]:.8f}")
                if j < W.shape[1] - 1:
                    f.write(", ")
            f.write("}")
            if i < W.shape[0] - 1:
                f.write(",\n")
        f.write("\n}")

    print(f"Saved {fname}")

# ============================================================
# PREPARE FIGURES (DO NOT SHOW YET)
# ============================================================

# ---- Training curves ----
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()

# ---- Test images + predictions ----
plt.figure(figsize=(10,4))

for i in range(5):
    x = test_images[i]
    pred = int(np.argmax(model.predict(x[np.newaxis, ...], verbose=0)))
    gt = int(test_labels[i])

    plt.subplot(1,5,i+1)
    plt.imshow(x, cmap='gray')
    plt.axis('off')
    plt.title(f"G:{gt}\nP:{pred}")

plt.tight_layout()

# ============================================================
# SHOW EVERYTHING AT THE VERY END (BLOCKING)
# ============================================================
print("All done. Close the figures to exit.")
plt.show()
