import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization, GlobalAveragePooling2D, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau
from keras.utils import load_img, img_to_array
from keras.preprocessing.image import ImageDataGenerator
from keras.losses import Huber

IMAGE_DIR = './generated_images'
LABELS_CSV = './generated_images/gaussian_image_data.csv'
IMG_SIZE = (64, 64)

mu_x_max = 256
mu_y_max = 256
sigma_x_max = 256
sigma_y_max = 256

def load_data(image_dir, labels_csv, img_size):
    df = pd.read_csv(labels_csv)
    images = []
    targets = []

    for _, row in df.iterrows():
        img_path = os.path.join(image_dir, row['filename'])
        img = load_img(img_path, target_size=img_size, color_mode='grayscale')
        img = img_to_array(img) / 255.0
        images.append(img)
        targets.append([
            row['mu_x'] / mu_x_max,
            row['mu_y'] / mu_y_max,
            row['sigma_x'] / sigma_x_max,
            row['sigma_y'] / sigma_y_max
        ])

    return np.array(images), np.array(targets)

X, y = load_data(IMAGE_DIR, LABELS_CSV, IMG_SIZE)
print("Dataset shape:", X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42
)

datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
datagen.fit(X_train_final)

def build_model(input_shape):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),

        GlobalAveragePooling2D(),

        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(4, activation='sigmoid')  
    ])
    return model

model = build_model((IMG_SIZE[0], IMG_SIZE[1], 1))
model.compile(optimizer=Adam(1e-4), loss=Huber(), metrics=['mae'])
model.summary()

lr_scheduler = ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5, min_lr=1e-6)

history = model.fit(
    datagen.flow(X_train_final, y_train_final, batch_size=32),
    validation_data=(X_val, y_val),
    epochs=100,
    callbacks=[lr_scheduler]
)

loss, mae = model.evaluate(X_test, y_test)
print(f"\nTest MAE: {mae:.4f}")

idx = np.random.randint(len(X_test))
X_sample = X_test[idx:idx+1]
y_true = y_test[idx]
y_pred = model.predict(X_sample)[0]

y_true_denorm = np.array([
    y_true[0] * mu_x_max,
    y_true[1] * mu_y_max,
    y_true[2] * sigma_x_max,
    y_true[3] * sigma_y_max
])

y_pred_denorm = np.array([
    y_pred[0] * mu_x_max,
    y_pred[1] * mu_y_max,
    y_pred[2] * sigma_x_max,
    y_pred[3] * sigma_y_max
])

print("\nSample Prediction:")
print(f"True      : mu_x = {y_true_denorm[0]:.2f}, mu_y = {y_true_denorm[1]:.2f}, sigma_x = {y_true_denorm[2]:.2f}, sigma_y = {y_true_denorm[3]:.2f}")
print(f"Predicted : mu_x = {y_pred_denorm[0]:.2f}, mu_y = {y_pred_denorm[1]:.2f}, sigma_x = {y_pred_denorm[2]:.2f}, sigma_y = {y_pred_denorm[3]:.2f}")


plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(X_sample[0, ..., 0], cmap='viridis', origin='lower')
plt.title("Original")
plt.colorbar()

x = np.linspace(0, IMG_SIZE[0], IMG_SIZE[0])
y = np.linspace(0, IMG_SIZE[1], IMG_SIZE[1])
X_mesh, Y_mesh = np.meshgrid(x, y)

Z_pred = np.exp(
    -(((X_mesh - y_pred_denorm[0]) ** 2) / (2 * y_pred_denorm[2] ** 2) +
      ((Y_mesh - y_pred_denorm[1]) ** 2) / (2 * y_pred_denorm[3] ** 2))
)
Z_pred /= np.max(Z_pred)

plt.subplot(1, 2, 2)
plt.imshow(Z_pred, cmap='viridis', origin='lower')
plt.title("Predicted")
plt.colorbar()

plt.tight_layout()
plt.show()