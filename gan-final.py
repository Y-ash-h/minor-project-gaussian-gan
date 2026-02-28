# Conditional GAN for generating Gaussian images from amplitude, sigma_x, sigma_y

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from keras.models import Model
from keras.layers import (Input, Dense, Reshape, LeakyReLU, Concatenate,
                          Conv2D, Dropout, Flatten)
from keras.optimizers import Adam
from keras.preprocessing.image import load_img

# -------------------- Constants --------------------
IMG_SIZE = 128  # Increased from 64 to 128 for better resolution
NUM_SAMPLES = 10000
SAVE_DIR = "./gaussian_dataset"
LATENT_DIM = 3
EPOCHS_GAN = 2300
BATCH_SIZE = 32  # Reduced batch size to accommodate larger images

os.makedirs(SAVE_DIR, exist_ok=True)
label_path = os.path.join(SAVE_DIR, "labels.csv")

# -------------------- Label Scaling --------------------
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

def create_gaussian_image(amplitude, sigma_x, sigma_y, img_size=None):
    if img_size is None:
        img_size = IMG_SIZE  # Use the global IMG_SIZE
    x = np.linspace(0, img_size - 1, img_size)
    y = np.linspace(0, img_size - 1, img_size)
    x, y = np.meshgrid(x, y)
    x0, y0 = img_size / 2, img_size / 2
    gaussian = amplitude * np.exp(-(((x - x0) ** 2) / (2 * sigma_x ** 2) + ((y - y0) ** 2) / (2 * sigma_y ** 2)))
    return gaussian

# -------------------- Dataset --------------------
if not os.path.exists(label_path):
    data = []
    for i in range(NUM_SAMPLES):
        amp = np.random.uniform(0.5, 1.0)
        sigma_x = np.random.uniform(3, 15)
        sigma_y = np.random.uniform(3, 15)
        img = create_gaussian_image(amp, sigma_x, sigma_y, IMG_SIZE)
        img_uint8 = (img / img.max() * 255).astype(np.uint8)
        filename = f"{i:05d}.png"
        Image.fromarray(img_uint8).save(os.path.join(SAVE_DIR, filename))
        data.append([filename, amp, sigma_x, sigma_y])
    pd.DataFrame(data, columns=["filename", "amplitude", "sigma_x", "sigma_y"]).to_csv(label_path, index=False)

# -------------------- Load Data --------------------
def load_images(dir_path, df):
    images = []
    for fname in df['filename']:
        img = load_img(os.path.join(dir_path, fname), color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
        img = np.array(img) / 255.0
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
        images.append(img)
    return np.array(images)

df = pd.read_csv(label_path)
X = load_images(SAVE_DIR, df)
y = df[['amplitude', 'sigma_x', 'sigma_y']].values
y_scaled = scale_labels(y)

# -------------------- Generator --------------------
from keras.layers import BatchNormalization

def build_generator():
    label_input = Input(shape=(3,))
    # Enhanced network capacity for larger images
    x = Dense(512, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_input)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    x = Dense(1024, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    # Skip connection with input for better gradient flow
    x = Concatenate()([x, label_input])
    
    x = Dense(2048, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    x = Dense(4096, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    x = Dense(8192, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    # Final layer with tanh activation for better gradient flow
    x = Dense(IMG_SIZE * IMG_SIZE, activation='tanh', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = Reshape((IMG_SIZE, IMG_SIZE, 1))(x)
    return Model(label_input, x)

# -------------------- Discriminator --------------------
def build_discriminator():
    # Image input branch
    img_input = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    label_input = Input(shape=(3,))
    
    # Process label
    label_dense = Dense(128, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_input)
    label_dense = LeakyReLU(0.2)(label_dense)
    label_dense = Dense(IMG_SIZE * IMG_SIZE, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_dense)
    label_broadcast = Reshape((IMG_SIZE, IMG_SIZE, 1))(label_dense)
    
    # Combine image and label
    combined = Concatenate()([img_input, label_broadcast])
    
    # Enhanced convolutional layers for larger images
    x = Conv2D(64, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(combined)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    x = Conv2D(128, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    x = Conv2D(256, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    x = Conv2D(512, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    # Dense layers
    x = Flatten()(x)
    x = Dense(512, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    # Output layer
    x = Dense(1, activation='sigmoid', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    
    return Model([img_input, label_input], x)

# -------------------- Training --------------------
# Split data into train and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_scaled_train = scale_labels(y_train)
y_scaled_test = scale_labels(y_test)

def compute_discriminator_accuracy(images, labels, batch_size=32):
    """Compute discriminator accuracy on real and fake images"""
    all_real_preds = []
    all_fake_preds = []
    n_batches = len(images) // batch_size
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        
        batch_images = tf.convert_to_tensor(images[start_idx:end_idx], dtype=tf.float32)
        batch_labels = tf.convert_to_tensor(labels[start_idx:end_idx], dtype=tf.float32)
        
        # Add noise to labels for robustness
        noisy_labels = tf.clip_by_value(
            batch_labels + tf.random.normal(shape=batch_labels.shape, stddev=0.05),
            0.0, 1.0
        )
        
        # Real images with noise
        real_preds = discriminator([batch_images, noisy_labels], training=False)
        all_real_preds.append(real_preds)
        
        # Fake images
        fake_images = generator(noisy_labels, training=False)
        fake_preds = discriminator([fake_images, noisy_labels], training=False)
        all_fake_preds.append(fake_preds)
    
    # Concatenate all predictions
    all_real_preds = tf.concat(all_real_preds, axis=0)
    all_fake_preds = tf.concat(all_fake_preds, axis=0)
    
    # Calculate accuracies
    real_acc = float(tf.reduce_mean(tf.cast(all_real_preds > 0.5, tf.float32)))
    fake_acc = float(tf.reduce_mean(tf.cast(all_fake_preds < 0.5, tf.float32)))
    
    return real_acc, fake_acc

generator = build_generator()
discriminator = build_discriminator()
g_optimizer = Adam(2e-4, beta_1=0.5)
d_optimizer = Adam(2e-4, beta_1=0.5)

def train_d_step(real_imgs, real_labels, fake_imgs):
    with tf.GradientTape() as tape:
        # Real images
        real_pred = discriminator([real_imgs, real_labels], training=True)
        # Fake images
        fake_pred = discriminator([fake_imgs, real_labels], training=True)
        
        # Calculate losses with label smoothing
        real_loss = tf.reduce_mean(
            tf.keras.losses.binary_crossentropy(
                tf.ones_like(real_pred) * 0.9,
                real_pred
            )
        )
        fake_loss = tf.reduce_mean(
            tf.keras.losses.binary_crossentropy(
                tf.zeros_like(fake_pred) + 0.1,
                fake_pred
            )
        )
        total_loss = real_loss + fake_loss
        
    # Calculate gradients
    gradients = tape.gradient(total_loss, discriminator.trainable_variables)
    
    # Apply gradients
    d_optimizer.apply_gradients(zip(gradients, discriminator.trainable_variables))
    
    return total_loss

def train_g_step_with_mse(true_labels):
    with tf.GradientTape() as tape:
        fake_imgs = generator(true_labels, training=True)
        fake_pred = discriminator([fake_imgs, true_labels], training=True)
        
        # Adversarial loss with label smoothing
        g_loss_adv = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(fake_pred) * 0.9, fake_pred))
        
        # Ground truth images
        gt_imgs = tf.convert_to_tensor([create_gaussian_image(*descale_labels(l.numpy().reshape(1, -1))[0], IMG_SIZE) for l in true_labels], dtype=tf.float32)
        gt_imgs = tf.expand_dims(gt_imgs, axis=-1)
        
        # Normalize images using a smoother min-max normalization
        gt_imgs = (gt_imgs - tf.reduce_min(gt_imgs, axis=[1,2,3], keepdims=True)) / (tf.reduce_max(gt_imgs, axis=[1,2,3], keepdims=True) - tf.reduce_min(gt_imgs, axis=[1,2,3], keepdims=True) + 1e-8)
        fake_imgs = (fake_imgs + 1) / 2  # Convert from tanh range (-1,1) to (0,1)
        
        # MSE loss with increased weight
        g_loss_mse = tf.reduce_mean(tf.square(fake_imgs - gt_imgs))
        
        # Add L2 regularization loss
        reg_loss = tf.reduce_sum(generator.losses)
        
        # Combined loss with adjusted weights
        g_loss = g_loss_adv + 200 * g_loss_mse + 0.01 * reg_loss
    grads = tape.gradient(g_loss, generator.trainable_variables)
    g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
    return g_loss

# -------------------- GAN Training --------------------
print("Training Conditional GAN")

# Ensure discriminator is trainable
discriminator.trainable = True

# Initialize discriminator's weights
_ = discriminator([
    tf.zeros((1, IMG_SIZE, IMG_SIZE, 1)),
    tf.zeros((1, 3))
])

print("Starting training...")
for epoch in range(EPOCHS_GAN):
    idx = np.random.randint(0, X.shape[0], BATCH_SIZE)
    real_imgs = tf.convert_to_tensor(X[idx], dtype=tf.float32)
    true_labels = tf.convert_to_tensor(y_scaled[idx], dtype=tf.float32)
    real_labels = tf.clip_by_value(true_labels + tf.random.normal(shape=true_labels.shape, stddev=0.01), 0.0, 1.0)
    fake_imgs = generator(real_labels, training=False)
    d_loss = train_d_step(real_imgs, real_labels, fake_imgs)
    g_loss = train_g_step_with_mse(true_labels)

    # Print progress every 100 epochs
    if (epoch + 1) % 100 == 0:
        # Calculate accuracies
        train_real_acc, train_fake_acc = compute_discriminator_accuracy(X_train, y_scaled_train)
        test_real_acc, test_fake_acc = compute_discriminator_accuracy(X_test, y_scaled_test)
        
        print(f"Epoch {epoch + 1}/{EPOCHS_GAN}:")
        print(f"  Losses     - D: {d_loss:.4f}, G: {g_loss:.4f}")
        print(f"  Train Acc  - Real: {train_real_acc:.4f}, Fake: {train_fake_acc:.4f}")
        print(f"  Test Acc   - Real: {test_real_acc:.4f}, Fake: {test_fake_acc:.4f}")
        print("-" * 50)

# -------------------- Testing --------------------
amp = float(input("Enter amplitude (0.5 to 1.0): "))
sx = float(input("Enter sigma_x (3.0 to 15.0): "))
sy = float(input("Enter sigma_y (3.0 to 15.0): "))
params = np.array([[amp, sx, sy]])
params_scaled = scale_labels(params)
generated = generator.predict(params_scaled)[0].squeeze()
ground_truth = create_gaussian_image(amp, sx, sy, IMG_SIZE)

ground_truth = (ground_truth - ground_truth.min()) / (ground_truth.max() - ground_truth.min())
generated = (generated - generated.min()) / (generated.max() - generated.min())

mse = np.mean((generated - ground_truth) ** 2)
print(f"MSE between generated and ground truth: {mse:.6f}")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("Ground Truth")
plt.imshow(ground_truth, cmap='viridis')
plt.colorbar()
plt.subplot(1, 2, 2)
plt.title("Generated")
plt.imshow(generated, cmap='viridis')
plt.colorbar()
plt.tight_layout()

# Save the plot to a file
output_filename = "gaussian_comparison.png"
plt.savefig(output_filename)
print(f"Comparison plot saved as {output_filename}")

plt.show()

# -------------------- GUI Testing --------------------
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import time

def create_modern_gui():
    import tkinter as tk
    from tkinter import ttk
    from tkinter import messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    import time

    root = tk.Tk()
    root.title("Gaussian Generator")

    # Configure window
    root.configure(bg='#f0f0f0')
    root.option_add('*Font', 'Helvetica 10')
    root.grid_columnconfigure(1, weight=1)

    # Create frames
    control_frame = ttk.Frame(root, padding="10")
    control_frame.grid(row=0, column=0, sticky="nsew")

    plot_frame = ttk.Frame(root, padding="10")
    plot_frame.grid(row=0, column=1, sticky="nsew")

    # Matplotlib figure
    fig = Figure(figsize=(10, 4))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # Title
    ttk.Label(control_frame, text="Parameters", font=('Helvetica', 12, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)

    # Amplitude Entry
    ttk.Label(control_frame, text="Amplitude").grid(row=1, column=0, sticky="w")
    amp_entry = ttk.Entry(control_frame)
    amp_entry.insert(0, "0.75")
    amp_entry.grid(row=1, column=1, padx=5)

    # Sigma X Entry
    ttk.Label(control_frame, text="Sigma X").grid(row=2, column=0, sticky="w")
    sigma_x_entry = ttk.Entry(control_frame)
    sigma_x_entry.insert(0, "9.0")
    sigma_x_entry.grid(row=2, column=1, padx=5)

    # Sigma Y Entry
    ttk.Label(control_frame, text="Sigma Y").grid(row=3, column=0, sticky="w")
    sigma_y_entry = ttk.Entry(control_frame)
    sigma_y_entry.insert(0, "9.0")
    sigma_y_entry.grid(row=3, column=1, padx=5)

    # MSE display
    mse_label = ttk.Label(control_frame, text="MSE: N/A", font=('Helvetica', 10))
    mse_label.grid(row=5, column=0, columnspan=2, pady=20)

    # Generate Button
    def update_image():
        try:
            amp = float(amp_entry.get())
            sigma_x = float(sigma_x_entry.get())
            sigma_y = float(sigma_y_entry.get())

            # Scale input
            params = np.array([[amp, sigma_x, sigma_y]])
            params_scaled = scale_labels(params)

            # Generate
            generated = generator.predict(params_scaled, verbose=0)[0].squeeze()
            ground_truth = create_gaussian_image(amp, sigma_x, sigma_y)

            # Normalize
            ground_truth = (ground_truth - ground_truth.min()) / (ground_truth.max() - ground_truth.min() + 1e-8)
            generated = (generated - generated.min()) / (generated.max() - generated.min() + 1e-8)

            mse = np.mean((generated - ground_truth) ** 2)
            mse_label.config(text=f"MSE: {mse:.6f}")

            # Plot
            ax1.clear()
            ax2.clear()
            ax1.set_title("Ground Truth")
            im1 = ax1.imshow(ground_truth, cmap='viridis')
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

            ax2.set_title("Generated")
            im2 = ax2.imshow(generated, cmap='viridis')
            fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

            canvas.draw()

        except Exception as e:
            messagebox.showerror("Error", f"Invalid input or generation failed:\n{str(e)}")

    generate_btn = ttk.Button(control_frame, text="Generate", command=update_image)
    generate_btn.grid(row=4, column=0, columnspan=2, pady=10)

    # Save Button
    def save_plot():
        try:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"gaussian_comparison_{timestamp}.png"
            fig.savefig(filename)
            messagebox.showinfo("Success", f"Plot saved as {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save plot: {str(e)}")

    save_btn = ttk.Button(control_frame, text="Save Plot", command=save_plot)
    save_btn.grid(row=6, column=0, columnspan=2, pady=10)

    # Center window
    root.update_idletasks()
    w = root.winfo_width()
    h = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (w // 2)
    y = (root.winfo_screenheight() // 2) - (h // 2)
    root.geometry(f'{w}x{h}+{x}+{y}')

    root.mainloop()

# if __name__ == "__main__":
#     create_modern_gui()
print("\n🎉 Training complete! Launching GUI for testing...\n")
create_modern_gui()

