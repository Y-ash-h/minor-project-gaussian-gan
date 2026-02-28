# Conditional GAN for generating Gaussian images from amplitude, sigma_x, sigma_y
# Enhanced with model saving and loading capabilities

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from keras.models import Model, load_model
from keras.layers import (Input, Dense, Reshape, LeakyReLU, Concatenate,
                          Conv2D, Dropout, Flatten, BatchNormalization)
from keras.optimizers import Adam
from keras.preprocessing.image import load_img
import pickle
import json
from scipy import ndimage

# -------------------- Constants --------------------
IMG_SIZE = 64
NUM_SAMPLES = 10000
SAVE_DIR = "./gaussian_dataset"
MODEL_DIR = "./saved_models"
LATENT_DIM = 5  # Now includes amplitude, sigma_x, sigma_y, x_center, y_center
EPOCHS_GAN = 2300
BATCH_SIZE = 64

# Create directories
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

label_path = os.path.join(SAVE_DIR, "labels.csv")
generator_path = os.path.join(MODEL_DIR, "generator.h5")
discriminator_path = os.path.join(MODEL_DIR, "discriminator.h5")
scaler_path = os.path.join(MODEL_DIR, "scaler_params.json")

# -------------------- Label Scaling --------------------
amp_min, amp_max = 0.5, 1.0
sigma_min, sigma_max = 3.0, 15.0
pos_min, pos_max = 16.0, 48.0  # Position range (keeping Gaussian away from edges)

def scale_labels(y):
    y_scaled = np.zeros_like(y)
    y_scaled[:, 0] = (y[:, 0] - amp_min) / (amp_max - amp_min)  # amplitude
    y_scaled[:, 1] = (y[:, 1] - sigma_min) / (sigma_max - sigma_min)  # sigma_x
    y_scaled[:, 2] = (y[:, 2] - sigma_min) / (sigma_max - sigma_min)  # sigma_y
    y_scaled[:, 3] = (y[:, 3] - pos_min) / (pos_max - pos_min)  # x_center
    y_scaled[:, 4] = (y[:, 4] - pos_min) / (pos_max - pos_min)  # y_center
    return y_scaled

def descale_labels(y_scaled):
    y = np.zeros_like(y_scaled)
    y[:, 0] = y_scaled[:, 0] * (amp_max - amp_min) + amp_min  # amplitude
    y[:, 1] = y_scaled[:, 1] * (sigma_max - sigma_min) + sigma_min  # sigma_x
    y[:, 2] = y_scaled[:, 2] * (sigma_max - sigma_min) + sigma_min  # sigma_y
    y[:, 3] = y_scaled[:, 3] * (pos_max - pos_min) + pos_min  # x_center
    y[:, 4] = y_scaled[:, 4] * (pos_max - pos_min) + pos_min  # y_center
    return y

def save_scaler_params():
    """Save scaling parameters"""
    params = {
        'amp_min': amp_min,
        'amp_max': amp_max,
        'sigma_min': sigma_min,
        'sigma_max': sigma_max,
        'pos_min': pos_min,
        'pos_max': pos_max
    }
    with open(scaler_path, 'w') as f:
        json.dump(params, f)

def load_scaler_params():
    """Load scaling parameters"""
    global amp_min, amp_max, sigma_min, sigma_max, pos_min, pos_max
    if os.path.exists(scaler_path):
        with open(scaler_path, 'r') as f:
            params = json.load(f)
            amp_min = params['amp_min']
            amp_max = params['amp_max']
            sigma_min = params['sigma_min']
            sigma_max = params['sigma_max']
            pos_min = params.get('pos_min', 16.0)  # Default for backward compatibility
            pos_max = params.get('pos_max', 48.0)  # Default for backward compatibility
        print("Loaded scaling parameters from saved model")

def create_gaussian_image(amplitude, sigma_x, sigma_y, x_center=None, y_center=None, img_size=64):
    """Create a Gaussian image with specified parameters"""
    x = np.linspace(0, img_size - 1, img_size)
    y = np.linspace(0, img_size - 1, img_size)
    x, y = np.meshgrid(x, y)
    
    # Use center position or default to image center
    x0 = x_center if x_center is not None else img_size / 2
    y0 = y_center if y_center is not None else img_size / 2
    
    gaussian = amplitude * np.exp(-(((x - x0) ** 2) / (2 * sigma_x ** 2) + ((y - y0) ** 2) / (2 * sigma_y ** 2)))
    return gaussian

# -------------------- Model Architecture --------------------
def build_generator():
    label_input = Input(shape=(5,))  # Now includes x_center, y_center
    # Increase network capacity and add more normalization
    x = Dense(256, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_input)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    x = Dense(512, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    # Skip connection with input
    x = Concatenate()([x, label_input])
    
    x = Dense(1024, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    x = Dense(2048, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    
    # Final layer with tanh activation for better gradient flow
    x = Dense(IMG_SIZE * IMG_SIZE, activation='tanh', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = Reshape((IMG_SIZE, IMG_SIZE, 1))(x)
    return Model(label_input, x)

def build_discriminator():
    # Image input branch
    img_input = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    label_input = Input(shape=(5,))  # Now includes x_center, y_center
    
    # Process label
    label_dense = Dense(64, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_input)
    label_dense = LeakyReLU(0.2)(label_dense)
    label_dense = Dense(IMG_SIZE * IMG_SIZE, kernel_regularizer=tf.keras.regularizers.l2(0.01))(label_dense)
    label_broadcast = Reshape((IMG_SIZE, IMG_SIZE, 1))(label_dense)
    
    # Combine image and label
    combined = Concatenate()([img_input, label_broadcast])
    
    # Convolutional layers with batch normalization
    x = Conv2D(32, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(combined)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    x = Conv2D(64, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = LeakyReLU(0.2)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    
    x = Conv2D(128, (3,3), strides=2, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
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

# -------------------- Model Loading/Saving --------------------
def save_models(generator, discriminator):
    """Save both generator and discriminator models"""
    try:
        generator.save(generator_path)
        discriminator.save(discriminator_path)
        save_scaler_params()
        print(f"✅ Models saved successfully!")
        print(f"   Generator: {generator_path}")
        print(f"   Discriminator: {discriminator_path}")
        print(f"   Scaler params: {scaler_path}")
    except Exception as e:
        print(f"❌ Error saving models: {e}")

def load_models():
    """Load pre-trained models if they exist"""
    if os.path.exists(generator_path) and os.path.exists(discriminator_path):
        try:
            load_scaler_params()
            generator = load_model(generator_path)
            discriminator = load_model(discriminator_path)
            print("✅ Pre-trained models loaded successfully!")
            return generator, discriminator, True
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            print("Will create new models instead...")
            return None, None, False
    else:
        print("📝 No pre-trained models found. Will train new models...")
        return None, None, False

def models_exist():
    """Check if trained models exist"""
    return (os.path.exists(generator_path) and 
            os.path.exists(discriminator_path) and 
            os.path.exists(scaler_path))

# -------------------- Dataset Generation --------------------
def generate_dataset():
    """Generate dataset if it doesn't exist or needs updating for position parameters"""
    # Check if dataset exists and has the right schema
    needs_regeneration = False
    
    if not os.path.exists(label_path):
        needs_regeneration = True
        print("📊 No dataset found. Generating new dataset...")
    else:
        # Check if existing dataset has position parameters
        try:
            df_check = pd.read_csv(label_path)
            if 'x_center' not in df_check.columns or 'y_center' not in df_check.columns:
                needs_regeneration = True
                print("📊 Dataset exists but missing position parameters. Regenerating...")
            else:
                print("✅ Dataset already exists with position parameters!")
        except Exception as e:
            needs_regeneration = True
            print(f"📊 Error reading existing dataset: {e}. Regenerating...")
    
    if needs_regeneration:
        print("🔄 Generating dataset with position parameters...")
        data = []
        for i in range(NUM_SAMPLES):
            amp = np.random.uniform(0.5, 1.0)
            sigma_x = np.random.uniform(3, 15)
            sigma_y = np.random.uniform(3, 15)
            x_center = np.random.uniform(16.0, 48.0)  # Random x position
            y_center = np.random.uniform(16.0, 48.0)  # Random y position
            
            img = create_gaussian_image(amp, sigma_x, sigma_y, x_center, y_center)
            img_uint8 = (img / img.max() * 255).astype(np.uint8)
            filename = f"{i:05d}.png"
            Image.fromarray(img_uint8).save(os.path.join(SAVE_DIR, filename))
            data.append([filename, amp, sigma_x, sigma_y, x_center, y_center])
            
            if (i + 1) % 1000 == 0:
                print(f"   Generated {i + 1}/{NUM_SAMPLES} images...")
        
        pd.DataFrame(data, columns=["filename", "amplitude", "sigma_x", "sigma_y", "x_center", "y_center"]).to_csv(label_path, index=False)
        print("✅ Dataset generation complete with position parameters!")

# -------------------- Training Functions --------------------
def load_images(dir_path, df):
    images = []
    for fname in df['filename']:
        img = load_img(os.path.join(dir_path, fname), color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
        img = np.array(img) / 255.0
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
        images.append(img)
    return np.array(images)

def compute_discriminator_accuracy(discriminator, generator, images, labels, batch_size=32):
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

def train_models():
    """Train the GAN models"""
    from sklearn.model_selection import train_test_split
    
    # Generate dataset
    generate_dataset()
    
    # Load data
    print("📊 Loading training data...")
    df = pd.read_csv(label_path)
    X = load_images(SAVE_DIR, df)
    y = df[['amplitude', 'sigma_x', 'sigma_y', 'x_center', 'y_center']].values
    y_scaled = scale_labels(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_scaled_train = scale_labels(y_train)
    y_scaled_test = scale_labels(y_test)
    
    # Build models
    print("🏗️ Building models...")
    generator = build_generator()
    discriminator = build_discriminator()
    
    # Optimizers
    g_optimizer = Adam(2e-4, beta_1=0.5)
    d_optimizer = Adam(2e-4, beta_1=0.5)
    
    # Training functions
    def train_d_step(real_imgs, real_labels, fake_imgs):
        with tf.GradientTape() as tape:
            real_pred = discriminator([real_imgs, real_labels], training=True)
            fake_pred = discriminator([fake_imgs, real_labels], training=True)
            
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
            
        gradients = tape.gradient(total_loss, discriminator.trainable_variables)
        d_optimizer.apply_gradients(zip(gradients, discriminator.trainable_variables))
        return total_loss
    
    def train_g_step_with_mse(true_labels):
        with tf.GradientTape() as tape:
            fake_imgs = generator(true_labels, training=True)
            fake_pred = discriminator([fake_imgs, true_labels], training=True)
            
            g_loss_adv = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(fake_pred) * 0.9, fake_pred))
            
            gt_imgs = tf.convert_to_tensor([create_gaussian_image(*descale_labels(l.numpy().reshape(1, -1))[0]) for l in true_labels], dtype=tf.float32)
            gt_imgs = tf.expand_dims(gt_imgs, axis=-1)
            
            gt_imgs = (gt_imgs - tf.reduce_min(gt_imgs, axis=[1,2,3], keepdims=True)) / (tf.reduce_max(gt_imgs, axis=[1,2,3], keepdims=True) - tf.reduce_min(gt_imgs, axis=[1,2,3], keepdims=True) + 1e-8)
            fake_imgs = (fake_imgs + 1) / 2
            
            g_loss_mse = tf.reduce_mean(tf.square(fake_imgs - gt_imgs))
            reg_loss = tf.reduce_sum(generator.losses)
            g_loss = g_loss_adv + 200 * g_loss_mse + 0.01 * reg_loss
            
        grads = tape.gradient(g_loss, generator.trainable_variables)
        g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
        return g_loss
    
    # Training loop
    print("🚂 Starting training...")
    discriminator.trainable = True
    
    # Initialize discriminator's weights
    _ = discriminator([
        tf.zeros((1, IMG_SIZE, IMG_SIZE, 1)),
        tf.zeros((1, 5))
    ])
    
    for epoch in range(EPOCHS_GAN):
        idx = np.random.randint(0, X.shape[0], BATCH_SIZE)
        real_imgs = tf.convert_to_tensor(X[idx], dtype=tf.float32)
        true_labels = tf.convert_to_tensor(y_scaled[idx], dtype=tf.float32)
        real_labels = tf.clip_by_value(true_labels + tf.random.normal(shape=true_labels.shape, stddev=0.01), 0.0, 1.0)
        fake_imgs = generator(real_labels, training=False)
        d_loss = train_d_step(real_imgs, real_labels, fake_imgs)
        g_loss = train_g_step_with_mse(true_labels)
        
        # Print progress and save periodically
        if (epoch + 1) % 100 == 0:
            train_real_acc, train_fake_acc = compute_discriminator_accuracy(discriminator, generator, X_train, y_scaled_train)
            test_real_acc, test_fake_acc = compute_discriminator_accuracy(discriminator, generator, X_test, y_scaled_test)
            
            print(f"Epoch {epoch + 1}/{EPOCHS_GAN}:")
            print(f"  Losses     - D: {d_loss:.4f}, G: {g_loss:.4f}")
            print(f"  Train Acc  - Real: {train_real_acc:.4f}, Fake: {train_fake_acc:.4f}")
            print(f"  Test Acc   - Real: {test_real_acc:.4f}, Fake: {test_fake_acc:.4f}")
            print("-" * 50)
            
            # Save models every 500 epochs
            if (epoch + 1) % 500 == 0:
                save_models(generator, discriminator)
                print(f"💾 Models saved at epoch {epoch + 1}")
    
    # Save final models
    save_models(generator, discriminator)
    print("🎉 Training completed and models saved!")
    
    return generator, discriminator

# -------------------- Main Execution Logic --------------------
def main():
    """Main function that handles model loading or training"""
    print("🤖 Gaussian GAN - Enhanced with Model Persistence")
    print("=" * 60)
    
    # Check if models exist
    if models_exist():
        print("🔍 Found existing trained models!")
        choice = input("Do you want to:\n  1. Load existing models (recommended)\n  2. Retrain from scratch\nEnter choice (1/2): ").strip()
        
        if choice == "1":
            generator, discriminator, loaded = load_models()
            if loaded:
                return generator, discriminator
            else:
                print("Failed to load models, will train new ones...")
        elif choice == "2":
            print("🔄 Retraining models from scratch...")
            return train_models()
        else:
            print("Invalid choice, loading existing models...")
            generator, discriminator, loaded = load_models()
            if loaded:
                return generator, discriminator
    
    # Train new models if we reach here
    print("🚂 Training new models...")
    return train_models()

# -------------------- GUI Testing --------------------
# -------------------- Fixed GUI Testing --------------------
def create_modern_gui(generator):
    import tkinter as tk
    from tkinter import ttk
    from tkinter import messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("Gaussian Generator - AI Powered")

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
    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # Title
    ttk.Label(control_frame, text="🎯 Gaussian Parameters", font=('Helvetica', 12, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)

    # Amplitude Entry
    ttk.Label(control_frame, text="Amplitude (0.5-1.0)").grid(row=1, column=0, sticky="w")
    amp_entry = ttk.Entry(control_frame)
    amp_entry.insert(0, "0.75")
    amp_entry.grid(row=1, column=1, padx=5)

    # Sigma X Entry
    ttk.Label(control_frame, text="Sigma X (3.0-15.0)").grid(row=2, column=0, sticky="w")
    sigma_x_entry = ttk.Entry(control_frame)
    sigma_x_entry.insert(0, "9.0")
    sigma_x_entry.grid(row=2, column=1, padx=5)

    # Sigma Y Entry
    ttk.Label(control_frame, text="Sigma Y (3.0-15.0)").grid(row=3, column=0, sticky="w")
    sigma_y_entry = ttk.Entry(control_frame)
    sigma_y_entry.insert(0, "9.0")
    sigma_y_entry.grid(row=3, column=1, padx=5)

    # X Center Entry
    ttk.Label(control_frame, text="X Center (16.0-48.0)").grid(row=4, column=0, sticky="w")
    x_center_entry = ttk.Entry(control_frame)
    x_center_entry.insert(0, "32.0")
    x_center_entry.grid(row=4, column=1, padx=5)

    # Y Center Entry
    ttk.Label(control_frame, text="Y Center (16.0-48.0)").grid(row=5, column=0, sticky="w")
    y_center_entry = ttk.Entry(control_frame)
    y_center_entry.insert(0, "32.0")
    y_center_entry.grid(row=5, column=1, padx=5)

    # Generate Button
    def update_image():
        try:
            status_label.config(text="🔄 Generating...", foreground='blue')
            root.update()
            
            amp = float(amp_entry.get())
            sigma_x = float(sigma_x_entry.get())
            sigma_y = float(sigma_y_entry.get())
            x_center = float(x_center_entry.get())
            y_center = float(y_center_entry.get())

            # Validate inputs
            if not (0.5 <= amp <= 1.0):
                raise ValueError("Amplitude must be between 0.5 and 1.0")
            if not (3.0 <= sigma_x <= 15.0):
                raise ValueError("Sigma X must be between 3.0 and 15.0")
            if not (3.0 <= sigma_y <= 15.0):
                raise ValueError("Sigma Y must be between 3.0 and 15.0")
            if not (16.0 <= x_center <= 48.0):
                raise ValueError("X Center must be between 16.0 and 48.0")
            if not (16.0 <= y_center <= 48.0):
                raise ValueError("Y Center must be between 16.0 and 48.0")

            # Scale input
            params = np.array([[amp, sigma_x, sigma_y, x_center, y_center]])
            params_scaled = scale_labels(params)

            # Generate with improved post-processing for clarity
            generated = generator.predict(params_scaled, verbose=0)[0].squeeze()
            ground_truth = create_gaussian_image(amp, sigma_x, sigma_y, x_center, y_center)

            # Enhanced normalization for better clarity
            # Apply slight gaussian smoothing to reduce noise/artifacts
            from scipy import ndimage
            generated = ndimage.gaussian_filter(generated, sigma=0.3)  # Very light smoothing
            
            # Normalize with better range preservation
            ground_truth = (ground_truth - ground_truth.min()) / (ground_truth.max() - ground_truth.min() + 1e-8)
            generated = (generated - generated.min()) / (generated.max() - generated.min() + 1e-8)

            # Apply slight sharpening to generated image for clarity
            kernel = np.array([[-0.1, -0.1, -0.1],
                              [-0.1,  1.8, -0.1],
                              [-0.1, -0.1, -0.1]])
            generated = ndimage.convolve(generated, kernel)
            generated = np.clip(generated, 0, 1)  # Ensure values stay in valid range

            mse = np.mean((generated - ground_truth) ** 2)
            mse_label.config(text=f"MSE: {mse:.6f}")

            # Clear the entire figure and recreate subplots
            fig.clear()
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)

            # Plot with fresh colorbars
            ax1.set_title("Ground Truth", fontsize=12, pad=10)
            im1 = ax1.imshow(ground_truth, cmap='viridis', interpolation='bilinear')
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, shrink=0.8)

            ax2.set_title("Generated (AI)", fontsize=12, pad=10)
            im2 = ax2.imshow(generated, cmap='viridis', interpolation='bilinear')
            fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, shrink=0.8)
            
            # Remove axis ticks for cleaner look
            ax1.set_xticks([])
            ax1.set_yticks([])
            ax2.set_xticks([])
            ax2.set_yticks([])

            # Refresh canvas
            fig.tight_layout()
            canvas.draw()
            status_label.config(text="✅ Generation complete!", foreground='green')

        except Exception as e:
            messagebox.showerror("Error", f"Invalid input or generation failed:\n{str(e)}")
            status_label.config(text="❌ Generation failed!", foreground='red')
            print(f"Detailed error: {e}")

    generate_btn = ttk.Button(control_frame, text="🎨 Generate", command=update_image)
    generate_btn.grid(row=6, column=0, columnspan=2, pady=10)

    mse_label = ttk.Label(control_frame, text="MSE: N/A", font=('Helvetica', 10, 'bold'))
    mse_label.grid(row=7, column=0, columnspan=2, pady=20)

    status_label = ttk.Label(control_frame, text="✅ Model loaded and ready!", font=('Helvetica', 9), foreground='green')
    status_label.grid(row=8, column=0, columnspan=2, pady=5)

    def save_plot():
        try:
            import tkinter.filedialog as fd
            filename = fd.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
            )
            if filename:
                fig.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved as {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save plot:\n{str(e)}")

    save_btn = ttk.Button(control_frame, text="💾 Save Plot", command=save_plot)
    save_btn.grid(row=9, column=0, columnspan=2, pady=10)

    # Center window
    root.update_idletasks()
    w = root.winfo_width()
    h = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (w // 2)
    y = (root.winfo_screenheight() // 2) - (h // 2)
    root.geometry(f'{w}x{h}+{x}+{y}')

    # Initial generation
    update_image()
    
    root.mainloop()

# -------------------- Test the GAN --------------------
def test_gan():
    """Test the trained GAN with interactive GUI"""
    generator, discriminator = main()
    if generator is not None:
        print("\n🎮 Starting interactive GUI...")
        create_modern_gui(generator)
    else:
        print("❌ No trained model available for testing")

if __name__ == "__main__":
    test_gan()



