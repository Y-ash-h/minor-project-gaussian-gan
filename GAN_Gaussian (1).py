import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Dense, Reshape, Flatten, LeakyReLU, Conv2D, MaxPooling2D, GlobalAveragePooling2D, BatchNormalization, Dropout
from keras.optimizers import Adam
from keras.preprocessing.image import load_img, img_to_array
from keras.utils import load_img
from sklearn.model_selection import train_test_split

IMG_SIZE = 64
NUM_SAMPLES = 10000
SAVE_DIR = "./gaussian_dataset"
LATENT_DIM = 100
EPOCHS_GAN = 1000
BATCH_SIZE = 64

os.makedirs(SAVE_DIR, exist_ok=True)
label_path = os.path.join(SAVE_DIR, "labels.csv")

# Label scaling/descaling functions
amp_min, amp_max = 0.5, 1.0
sigma_min, sigma_max = 3.0, 15.0

def scale_labels(y):
    y_scaled = np.zeros_like(y)
    y_scaled[:, 0] = (y[:, 0] - amp_min) / (amp_max - amp_min)
    y_scaled[:, 1] = (y[:, 1] - sigma_min) / (sigma_max - sigma_min)
    y_scaled[:, 2] = (y[:, 2] - sigma_min) / (sigma_max - sigma_min)
    return y_scaled

def descale_labels(y_scaled):
    y = np.zeros_like(y_scaled)
    y[:, 0] = y_scaled[:, 0] * (amp_max - amp_min) + amp_min
    y[:, 1] = y_scaled[:, 1] * (sigma_max - sigma_min) + sigma_min
    y[:, 2] = y_scaled[:, 2] * (sigma_max - sigma_min) + sigma_min
    return y

def create_gaussian_image(amplitude, sigma_x, sigma_y, img_size = 64):
    x = np.linspace(0, img_size-1, img_size)
    y = np.linspace(0, img_size-1, img_size)
    x,y = np.meshgrid(x,y)
    x0, y0 = img_size/2, img_size/2
    
    gaussian = amplitude * np.exp(-(((x - x0) ** 2) / (2 * sigma_x ** 2) + ((y - y0) ** 2) / (2 * sigma_y ** 2)))
    
    return gaussian

if not os.path.exists(label_path):
    print("Creating Dataset")
    data = []
    
    for i in range(NUM_SAMPLES):
        amp = np.random.uniform(0.5,1.0)
        sigma_x = np.random.uniform(3,15)
        sigma_y = np.random.uniform(3,15)
        
        img = create_gaussian_image(amp, sigma_x, sigma_y, IMG_SIZE)
        img_uint8 = (img/img.max() * 255).astype(np.uint8)
        
        filename = f"{i:05d}.png"
        # Correctly save normalized uint8 image
        img_uint8 = (img / img.max() * 255).astype(np.uint8)
        Image.fromarray(img_uint8).save(os.path.join(SAVE_DIR, filename))
        data.append([filename, amp, sigma_x, sigma_y])
    
    df = pd.DataFrame(data, columns=["filename", "amplitude", "sigma_x", "sigma_y"])
    df.to_csv(label_path, index=False)
    print("Dataset created.")
else:
    print("Dataset already exists.")
    

def build_generator():
    model = Sequential([
        Dense(128, input_dim = LATENT_DIM),
        LeakyReLU(0.2),
        Dense(256),
        LeakyReLU(0.2),
        Dense(512),
        LeakyReLU(0.2),
        Dense(IMG_SIZE * IMG_SIZE, activation = 'sigmoid'),
        Reshape((IMG_SIZE, IMG_SIZE, 1))
    ])
    return model

def build_discriminator():
    model = Sequential([
        Flatten(input_shape = (IMG_SIZE, IMG_SIZE, 1)),
        Dense(512),
        LeakyReLU(0.2),
        Dense(256),
        LeakyReLU(0.2),
        Dense(1, activation = 'sigmoid')
    ])
    return model

def load_images(dir_path, df):
    images = []
    for fname in df['filename']:
        img = load_img(os.path.join(dir_path, fname), color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
        img = np.array(img) / 255.0  # shape: (IMG_SIZE, IMG_SIZE)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)  # shape: (IMG_SIZE, IMG_SIZE, 1)
        images.append(img)
    images = np.array(images)
    print("Loaded images shape:", images.shape)  # Debug print
    return images

print("Loading Dataset")
df = pd.read_csv(label_path)
X = load_images(SAVE_DIR, df)

print("Building GAN")
generator = build_generator()
discriminator = build_discriminator()
discriminator.compile(optimizer=Adam(2e-4, beta_1=0.5), loss='binary_crossentropy', metrics=['accuracy'])

z = Input(shape = (LATENT_DIM,))
img = generator(z)
discriminator.trainable = False
validity = discriminator(img)
combined = Model(z, validity)
combined.compile(optimizer=Adam(2e-4, beta_1=0.5), loss='binary_crossentropy')

print("Training GAN")
for epoch in range(EPOCHS_GAN):
    idx = np.random.randint(0, X.shape[0], BATCH_SIZE)
    real_imgs = X[idx]
    
    noise = np.random.normal(0,1,(BATCH_SIZE, LATENT_DIM))
    fake_imgs = generator.predict(noise, verbose = 0)
    # No label smoothing: use 1.0 for real, 0.0 for fake
    real_labels = np.ones((BATCH_SIZE, 1))
    fake_labels = np.zeros((BATCH_SIZE, 1))

    # Add noise to real images
    real_imgs_noisy = real_imgs + 0.01 * np.random.normal(0, 1, real_imgs.shape)
    real_imgs_noisy = np.clip(real_imgs_noisy, 0., 1.)

    # Train Discriminator
    d_loss_real = discriminator.train_on_batch(real_imgs_noisy, real_labels)
    gen_imgs = generator.predict(noise)
    d_loss_fake = discriminator.train_on_batch(gen_imgs, fake_labels)
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
    
    noise = np.random.normal(0,1,(BATCH_SIZE, LATENT_DIM))
    g_loss = combined.train_on_batch(noise, np.ones((BATCH_SIZE, 1)))

    # Print GAN training progress and discriminator predictions
    if epoch % 100 == 0:
        d_loss_value = d_loss[0] if isinstance(d_loss, (list, tuple, np.ndarray)) else d_loss
        d_acc_value = d_loss[1] if isinstance(d_loss, (list, tuple, np.ndarray)) and len(d_loss) > 1 else 0
        g_loss_value = g_loss[0] if isinstance(g_loss, (list, tuple, np.ndarray)) else g_loss
        d_real_pred = discriminator.predict(real_imgs_noisy, verbose=0)
        d_fake_pred = discriminator.predict(gen_imgs, verbose=0)
        print(f"[Epoch {epoch}] D loss: {d_loss_value:.4f}, D acc: {100*d_acc_value:.2f}% | G loss: {g_loss_value:.4f}")
        print(f"    D(real) mean: {np.mean(d_real_pred):.3f}, D(fake) mean: {np.mean(d_fake_pred):.3f}")

y = df[['amplitude', 'sigma_x', 'sigma_y']].values
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.1, random_state=42)

y_train_scaled = scale_labels(y_train)
y_test_scaled = scale_labels(y_test)

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    Conv2D(32, (3,3)),
    BatchNormalization(),
    LeakyReLU(),
    MaxPooling2D(2),
    Conv2D(64, (3,3)),
    BatchNormalization(),
    LeakyReLU(),
    MaxPooling2D(2),
    GlobalAveragePooling2D(),
    Dense(64),
    BatchNormalization(),
    LeakyReLU(),
    Dropout(0.5),
    Dense(3, activation='linear')
])

model.compile(optimizer=Adam(1e-4), loss='mse', metrics=['mae'])
print("Training Regression Model")
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
]
model.fit(X_train, y_train_scaled, epochs=60, batch_size=32, validation_split=0.1, callbacks=callbacks)

loss, mae = model.evaluate(X_test, y_test_scaled)
print(f"Regression MAE : {mae:.4f}")

idx = np.random.randint(len(X_test))
sample = X_test[idx:idx+1]
true_params = y_test[idx]
pred_params_scaled = model.predict(sample)[0]
pred_params = descale_labels(pred_params_scaled.reshape(1, -1))[0]

print("Prediction")
print(f"True     : amplitude = {true_params[0]:.3f}, sigma_x = {true_params[1]:.2f}, sigma_y = {true_params[2]:.2f}")
print(f"Predicted: amplitude = {pred_params[0]:.3f}, sigma_x = {pred_params[1]:.2f}, sigma_y = {pred_params[2]:.2f}")

plt.subplot(1,2,1)
# Debug: print sample stats before plotting
print("Sample shape:", sample.shape)
print("Sample min:", np.min(sample))
print("Sample max:", np.max(sample))
print("Sample mean:", np.mean(sample))
if np.allclose(sample, 0):
    print("WARNING: Input sample is all zeros! The image may appear blank.")
# Set common vmin and vmax for both images
vmin = 0
vmax = 1  # or use: vmax = max(np.max(sample), np.max(g_pred))

plt.subplot(1,2,1)
plt.imshow(np.squeeze(sample), cmap='viridis', vmin=vmin, vmax=vmax)
plt.title("Input Image")
plt.colorbar()

amp, sx, sy = pred_params
x = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
y = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
x, y = np.meshgrid(x,y)
g_pred = amp * np.exp(-(((x - IMG_SIZE / 2) ** 2) / (2 * sx ** 2) + ((y - IMG_SIZE / 2) ** 2) / (2 * sy ** 2)))

plt.subplot(1,2,2)
plt.imshow(g_pred, cmap='viridis', vmin=vmin, vmax=vmax)
plt.title("Predicted")
plt.colorbar()

plt.tight_layout()
plt.show()



# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from PIL import Image
# import tensorflow as tf
# from tensorflow.keras.models import Model, Sequential
# from tensorflow.keras.layers import (Input, Dense, Reshape, Flatten, LeakyReLU, Conv2D, 
#                                      MaxPooling2D, GlobalAveragePooling2D, BatchNormalization, 
#                                      Dropout, Lambda)
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.preprocessing.image import load_img
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# IMG_SIZE = 64
# NUM_SAMPLES = 5000
# SAVE_DIR = "./gaussian_dataset"
# LATENT_DIM = 100
# EPOCHS_GAN = 1000
# BATCH_SIZE = 64

# os.makedirs(SAVE_DIR, exist_ok=True)
# label_path = os.path.join(SAVE_DIR, "labels.csv")

# amp_min, amp_max = 0.5, 1.0
# sigma_min, sigma_max = 3.0, 15.0

# def scale_labels(y):
#     y_scaled = np.zeros_like(y)
#     y_scaled[:, 0] = (y[:, 0] - amp_min) / (amp_max - amp_min)
#     y_scaled[:, 1] = (y[:, 1] - sigma_min) / (sigma_max - sigma_min)
#     y_scaled[:, 2] = (y[:, 2] - sigma_min) / (sigma_max - sigma_min)
#     return y_scaled

# def descale_labels(y_scaled):
#     y = np.zeros_like(y_scaled)
#     y[:, 0] = y_scaled[:, 0] * (amp_max - amp_min) + amp_min
#     y[:, 1] = y_scaled[:, 1] * (sigma_max - sigma_min) + sigma_min
#     y[:, 2] = y_scaled[:, 2] * (sigma_max - sigma_min) + sigma_min
#     return y

# def create_gaussian_image(amplitude, sigma_x, sigma_y, img_size=64):
#     x = np.linspace(0, img_size-1, img_size)
#     y = np.linspace(0, img_size-1, img_size)
#     x, y = np.meshgrid(x, y)
#     x0, y0 = img_size / 2, img_size / 2
#     gaussian = amplitude * np.exp(-(((x - x0)**2) / (2 * sigma_x**2) + ((y - y0)**2) / (2 * sigma_y**2)))
#     return gaussian

# if not os.path.exists(label_path):
#     print("Creating Dataset")
#     data = []
#     for i in range(NUM_SAMPLES):
#         amp = np.random.uniform(0.5, 1.0)
#         sigma_x = np.random.uniform(3, 15)
#         sigma_y = np.random.uniform(3, 15)
#         img = create_gaussian_image(amp, sigma_x, sigma_y)
#         img_uint8 = (img / img.max() * 255).astype(np.uint8)
#         filename = f"{i:05d}.png"
#         Image.fromarray(img_uint8).save(os.path.join(SAVE_DIR, filename))
#         data.append([filename, amp, sigma_x, sigma_y])
#     df = pd.DataFrame(data, columns=["filename", "amplitude", "sigma_x", "sigma_y"])
#     df.to_csv(label_path, index=False)
#     print("Dataset created.")
# else:
#     print("Dataset already exists.")

# def load_images(dir_path, df):
#     images = []
#     for fname in df['filename']:
#         img = load_img(os.path.join(dir_path, fname), color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
#         img = np.array(img) / 255.0
#         img = np.expand_dims(img, axis=-1)
#         images.append(img)
#     return np.array(images)

# def build_generator():
#     model = Sequential([
#         Dense(128, input_dim=LATENT_DIM),
#         LeakyReLU(0.2),
#         Dense(256),
#         LeakyReLU(0.2),
#         Dense(512),
#         LeakyReLU(0.2),
#         Dense(IMG_SIZE * IMG_SIZE, activation='sigmoid'),
#         Reshape((IMG_SIZE, IMG_SIZE, 1))
#     ])
#     return model

# def build_discriminator():
#     model = Sequential([
#         Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 1)),
#         Dense(512),
#         LeakyReLU(0.2),
#         Dense(256),
#         LeakyReLU(0.2),
#         Dense(1, activation='sigmoid')
#     ])
#     return model

# def add_coord_channels(x):
#     batch_size = tf.shape(x)[0]
#     xx_range = tf.linspace(0.0, 1.0, IMG_SIZE)
#     yy_range = tf.linspace(0.0, 1.0, IMG_SIZE)
#     xx_channel = tf.tile(tf.reshape(xx_range, (1, 1, IMG_SIZE, 1)), [batch_size, IMG_SIZE, 1, 1])
#     yy_channel = tf.tile(tf.reshape(yy_range, (1, IMG_SIZE, 1, 1)), [batch_size, 1, IMG_SIZE, 1])
#     return tf.concat([x, xx_channel, yy_channel], axis=-1)

# print("Loading Dataset")
# df = pd.read_csv(label_path)
# X = load_images(SAVE_DIR, df)
# y = df[['amplitude', 'sigma_x', 'sigma_y']].values
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
# y_train_scaled = scale_labels(y_train)
# y_test_scaled = scale_labels(y_test)

# print("Training GAN")
# generator = build_generator()
# discriminator = build_discriminator()
# discriminator.compile(optimizer=Adam(2e-4, beta_1=0.5), loss='binary_crossentropy', metrics=['accuracy'])

# z = Input(shape=(LATENT_DIM,))
# img = generator(z)
# discriminator.trainable = False
# validity = discriminator(img)
# combined = Model(z, validity)
# combined.compile(optimizer=Adam(2e-4, beta_1=0.5), loss='binary_crossentropy')

# for epoch in range(EPOCHS_GAN):
#     idx = np.random.randint(0, X.shape[0], BATCH_SIZE)
#     real_imgs = X[idx]
#     noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
#     fake_imgs = generator.predict(noise, verbose=0)

#     real_labels = np.ones((BATCH_SIZE, 1)) * 0.9
#     fake_labels = np.zeros((BATCH_SIZE, 1)) + 0.1

#     real_imgs_noisy = real_imgs + 0.05 * np.random.normal(0, 1, real_imgs.shape)
#     real_imgs_noisy = np.clip(real_imgs_noisy, 0., 1.)

#     d_loss_real = discriminator.train_on_batch(real_imgs_noisy, real_labels)
#     d_loss_fake = discriminator.train_on_batch(fake_imgs, fake_labels)
#     d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

#     noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
#     g_loss = combined.train_on_batch(noise, np.ones((BATCH_SIZE, 1)))

#     if epoch % 100 == 0:
#         d_loss_value = d_loss[0] if isinstance(d_loss, (list, tuple, np.ndarray)) else d_loss
#         d_acc_value = d_loss[1] if isinstance(d_loss, (list, tuple, np.ndarray)) else 0
#         g_loss_value = g_loss[0] if isinstance(g_loss, (list, tuple, np.ndarray)) else g_loss
#         print(f"[{epoch}] D loss: {d_loss_value:.4f}, acc: {100*d_acc_value:.2f} | G loss: {g_loss_value:.4f}")


# print("Training Regression Model")
# input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
# coords = Lambda(add_coord_channels)(input_img)

# x = Conv2D(32, (5,5), padding='same', activation='relu')(coords)
# x = BatchNormalization()(x)
# x = MaxPooling2D()(x)
# x = Conv2D(64, (3,3), padding='same', activation='relu')(x)
# x = BatchNormalization()(x)
# x = MaxPooling2D()(x)
# x = GlobalAveragePooling2D()(x)
# x = Dense(64, activation='relu')(x)
# x = Dropout(0.5)(x)
# output = Dense(3, activation='linear')(x)

# model = Model(inputs=input_img, outputs=output)
# model.compile(optimizer=Adam(1e-4), loss='mse', metrics=['mae'])

# callbacks = [
#     EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
#     ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
# ]
# model.fit(X_train, y_train_scaled, epochs=30, batch_size=32, validation_split=0.1, callbacks=callbacks)

# loss, mae = model.evaluate(X_test, y_test_scaled)
# print(f"MAE on test set: {mae:.4f}")

# idx = np.random.randint(len(X_test))
# sample = X_test[idx:idx+1]
# true_params = y_test[idx]
# pred_scaled = model.predict(sample)[0]
# pred_params = descale_labels(pred_scaled.reshape(1, -1))[0]

# print("True:", true_params)
# print("Pred:", pred_params)

# plt.subplot(1, 2, 1)
# plt.imshow(np.squeeze(sample), cmap='viridis')
# plt.title("Input Image")
# plt.colorbar()

# amp, sx, sy = pred_params
# x = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
# y = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
# x, y = np.meshgrid(x,y)
# g_pred = amp * np.exp(-(((x - IMG_SIZE / 2) ** 2) / (2 * sx ** 2) + ((y - IMG_SIZE / 2) ** 2) / (2 * sy ** 2)))

# plt.subplot(1, 2, 2)
# plt.imshow(g_pred, cmap='viridis')
# plt.title("Predicted")
# plt.colorbar()
# plt.tight_layout()
# plt.show()


























# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from PIL import Image
# import tensorflow as tf
# from tensorflow.keras.models import Model, Sequential
# from tensorflow.keras.layers import (Input, Dense, Reshape, Flatten, LeakyReLU, Conv2D, 
#                                      MaxPooling2D, GlobalAveragePooling2D, BatchNormalization, 
#                                      Dropout, Lambda)
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.losses import BinaryCrossentropy
# from tensorflow.keras.preprocessing.image import load_img
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# IMG_SIZE = 64
# NUM_SAMPLES = 5000
# SAVE_DIR = "./gaussian_dataset"
# LATENT_DIM = 100
# EPOCHS_GAN = 1000
# BATCH_SIZE = 64

# os.makedirs(SAVE_DIR, exist_ok=True)
# label_path = os.path.join(SAVE_DIR, "labels.csv")

# amp_min, amp_max = 0.5, 1.0
# sigma_min, sigma_max = 3.0, 15.0

# def scale_labels(y):
#     y_scaled = np.zeros_like(y)
#     y_scaled[:, 0] = (y[:, 0] - amp_min) / (amp_max - amp_min)
#     y_scaled[:, 1] = (y[:, 1] - sigma_min) / (sigma_max - sigma_min)
#     y_scaled[:, 2] = (y[:, 2] - sigma_min) / (sigma_max - sigma_min)
#     return y_scaled

# def descale_labels(y_scaled):
#     y = np.zeros_like(y_scaled)
#     y[:, 0] = y_scaled[:, 0] * (amp_max - amp_min) + amp_min
#     y[:, 1] = y_scaled[:, 1] * (sigma_max - sigma_min) + sigma_min
#     y[:, 2] = y_scaled[:, 2] * (sigma_max - sigma_min) + sigma_min
#     return y

# def create_gaussian_image(amplitude, sigma_x, sigma_y, img_size=64):
#     x = np.linspace(0, img_size-1, img_size)
#     y = np.linspace(0, img_size-1, img_size)
#     x, y = np.meshgrid(x, y)
#     x0, y0 = img_size / 2, img_size / 2
#     gaussian = amplitude * np.exp(-(((x - x0)**2) / (2 * sigma_x**2) + ((y - y0)**2) / (2 * sigma_y**2)))
#     return gaussian

# if not os.path.exists(label_path):
#     print("Creating Dataset")
#     data = []
#     for i in range(NUM_SAMPLES):
#         amp = np.random.uniform(0.5, 1.0)
#         sigma_x = np.random.uniform(3, 15)
#         sigma_y = np.random.uniform(3, 15)
#         img = create_gaussian_image(amp, sigma_x, sigma_y)
#         img_uint8 = (img / img.max() * 255).astype(np.uint8)
#         filename = f"{i:05d}.png"
#         Image.fromarray(img_uint8).save(os.path.join(SAVE_DIR, filename))
#         data.append([filename, amp, sigma_x, sigma_y])
#     df = pd.DataFrame(data, columns=["filename", "amplitude", "sigma_x", "sigma_y"])
#     df.to_csv(label_path, index=False)
#     print("Dataset created.")
# else:
#     print("Dataset already exists.")

# def load_images(dir_path, df):
#     images = []
#     for fname in df['filename']:
#         img = load_img(os.path.join(dir_path, fname), color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
#         img = np.array(img) / 255.0
#         img = np.expand_dims(img, axis=-1)
#         images.append(img)
#     return np.array(images)

# def build_generator():
#     model = Sequential([
#         Dense(128, input_dim=LATENT_DIM),
#         LeakyReLU(0.2),
#         Dense(256),
#         LeakyReLU(0.2),
#         Dense(512),
#         LeakyReLU(0.2),
#         Dense(IMG_SIZE * IMG_SIZE, activation='sigmoid'),
#         Reshape((IMG_SIZE, IMG_SIZE, 1))
#     ])
#     return model

# def build_discriminator():
#     model = Sequential([
#         Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 1)),
#         Dense(512),
#         LeakyReLU(0.2),
#         Dense(256),
#         LeakyReLU(0.2),
#         Dense(1)  # No activation, we'll use from_logits=True
#     ])
#     return model

# def add_coord_channels(x):
#     batch_size = tf.shape(x)[0]
#     xx_range = tf.linspace(0.0, 1.0, IMG_SIZE)
#     yy_range = tf.linspace(0.0, 1.0, IMG_SIZE)
#     xx_channel = tf.tile(tf.reshape(xx_range, (1, 1, IMG_SIZE, 1)), [batch_size, IMG_SIZE, 1, 1])
#     yy_channel = tf.tile(tf.reshape(yy_range, (1, IMG_SIZE, 1, 1)), [batch_size, 1, IMG_SIZE, 1])
#     return tf.concat([x, xx_channel, yy_channel], axis=-1)

# print("Loading Dataset")
# df = pd.read_csv(label_path)
# X = load_images(SAVE_DIR, df)
# y = df[['amplitude', 'sigma_x', 'sigma_y']].values
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
# y_train_scaled = scale_labels(y_train)
# y_test_scaled = scale_labels(y_test)

# print("Training GAN")
# loss_fn = BinaryCrossentropy(from_logits=True)

# generator = build_generator()
# discriminator = build_discriminator()
# discriminator.compile(optimizer=Adam(2e-4, beta_1=0.5), loss=loss_fn, metrics=['accuracy'])

# discriminator.trainable = False
# z = Input(shape=(LATENT_DIM,))
# gen_img = generator(z)
# validity = discriminator(gen_img)
# combined = Model(z, validity)
# combined.compile(optimizer=Adam(2e-4, beta_1=0.5), loss=loss_fn)

# for epoch in range(EPOCHS_GAN):
#     idx = np.random.randint(0, X.shape[0], BATCH_SIZE)
#     real_imgs = X[idx]
#     noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
#     fake_imgs = generator.predict(noise, verbose=0)

#     real_labels = np.ones((BATCH_SIZE, 1)) * 0.9
#     fake_labels = np.zeros((BATCH_SIZE, 1)) + 0.1

#     real_imgs_noisy = real_imgs + 0.05 * np.random.normal(0, 1, real_imgs.shape)
#     real_imgs_noisy = np.clip(real_imgs_noisy, 0., 1.)

#     d_loss_real = discriminator.train_on_batch(real_imgs_noisy, real_labels)
#     d_loss_fake = discriminator.train_on_batch(fake_imgs, fake_labels)
#     d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

#     noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
#     g_loss = combined.train_on_batch(noise, np.ones((BATCH_SIZE, 1)))

#     if epoch % 100 == 0:
#         d_loss_value = d_loss[0] if isinstance(d_loss, (list, tuple, np.ndarray)) else d_loss
#         d_acc_value = d_loss[1] if isinstance(d_loss, (list, tuple, np.ndarray)) else 0
#         g_loss_value = g_loss[0] if isinstance(g_loss, (list, tuple, np.ndarray)) else g_loss
#         print(f"[{epoch}] D loss: {d_loss_value:.4f}, acc: {100*d_acc_value:.2f} | G loss: {g_loss_value:.4f}")

# print("Training Regression Model")
# model = Sequential([
#     Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
#     Conv2D(32, (3,3)),
#     BatchNormalization(),
#     LeakyReLU(),
#     MaxPooling2D(2),
#     Conv2D(64, (3,3)),
#     BatchNormalization(),
#     LeakyReLU(),
#     MaxPooling2D(2),
#     GlobalAveragePooling2D(),
#     Dense(64),
#     BatchNormalization(),
#     LeakyReLU(),
#     Dropout(0.5),
#     Dense(3, activation='linear')
# ])

# model.compile(optimizer=Adam(1e-4), loss='mse', metrics=['mae'])
# callbacks = [
#     EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
#     ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
# ]
# model.fit(X_train, y_train_scaled, epochs=30, batch_size=32, validation_split=0.1, callbacks=callbacks)

# loss, mae = model.evaluate(X_test, y_test_scaled)
# print(f"Regression MAE : {mae:.4f}")

# idx = np.random.randint(len(X_test))
# sample = X_test[idx:idx+1]
# true_params = y_test[idx]
# pred_params_scaled = model.predict(sample)[0]
# pred_params = descale_labels(pred_params_scaled.reshape(1, -1))[0]

# print("Prediction")
# print(f"True     : amplitude = {true_params[0]:.3f}, sigma_x = {true_params[1]:.2f}, sigma_y = {true_params[2]:.2f}")
# print(f"Predicted: amplitude = {pred_params[0]:.3f}, sigma_x = {pred_params[1]:.2f}, sigma_y = {pred_params[2]:.2f}")

# plt.subplot(1,2,1)
# print("Sample shape:", sample.shape)
# print("Sample min:", np.min(sample))
# print("Sample max:", np.max(sample))
# print("Sample mean:", np.mean(sample))
# if np.allclose(sample, 0):
#     print("WARNING: Input sample is all zeros! The image may appear blank.")
# plt.imshow(np.squeeze(sample), cmap='viridis')
# plt.title("Input Image")
# plt.colorbar()

# amp, sx, sy = pred_params
# x = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
# y = np.linspace(0, IMG_SIZE -1, IMG_SIZE)
# x, y = np.meshgrid(x,y)
# g_pred = amp * np.exp(-(((x - IMG_SIZE / 2) ** 2) / (2 * sx ** 2) + ((y - IMG_SIZE / 2) ** 2) / (2 * sy ** 2)))

# plt.subplot(1,2,2)
# plt.imshow(g_pred, cmap = 'viridis')
# plt.title("Predicted")
# plt.colorbar()

# plt.tight_layout()
# plt.show()



























