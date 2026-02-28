import numpy as np
import matplotlib.pyplot as plt
import random as r
import os
import csv
from PIL import Image

width, height = 256, 256

save_dir = "generated_images"
os.makedirs(save_dir, exist_ok=True)

csv_filename = "gaussian_image_data.csv"
csv_path = os.path.join(save_dir, csv_filename)

with open(csv_path, mode='w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['filename', 'sigma_x', 'sigma_y', 'mu_x', 'mu_y'])

    for i in range(200):  
        sigma_x = r.randint(25, 256)
        sigma_y = r.randint(25, 256)
        mu_x = r.randint(30, width - 30)
        mu_y = r.randint(30, height - 30)

        x = np.arange(0, width)
        y = np.arange(0, height)
        x, y = np.meshgrid(x, y)

        gaussian = (1 / (2 * np.pi * sigma_x * sigma_y)) * np.exp(
            -(((x - mu_x) ** 2) / (2 * sigma_x ** 2) + ((y - mu_y) ** 2) / (2 * sigma_y ** 2))
        )

        gaussian_normalized = gaussian / np.max(gaussian)

        filename = f"Gaussian_image_{i + 1:03d}.png"
        filepath = os.path.join(save_dir, filename)
        Image.fromarray((gaussian_normalized * 255).astype(np.uint8)).save(filepath)


        writer.writerow([filename, sigma_x, sigma_y, mu_x, mu_y])

print("Images and CSV file saved.")
