import os
import numpy as np
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
import matplotlib
matplotlib.use('TkAgg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import time

def create_gaussian_image(amplitude, sigma_x, sigma_y, img_size=64):
    """Create a 2D Gaussian distribution image with given parameters"""
    x = np.linspace(0, img_size-1, img_size)
    y = np.linspace(0, img_size-1, img_size)
    x, y = np.meshgrid(x, y)
    x0, y0 = img_size/2, img_size/2
    
    gaussian = amplitude * np.exp(-(((x - x0) ** 2) / (2 * sigma_x ** 2) + 
                                  ((y - y0) ** 2) / (2 * sigma_y ** 2)))
    
    return gaussian

def create_gui():
    def update_image(*args):
        try:
            # Get values from sliders
            amp = float(amp_entry.get())
            sigma_x = float(sigma_x_entry.get())
            sigma_y = float(sigma_y_entry.get())
            
            # Validate input ranges
            if not (0.5 <= amp <= 1.0):
                raise ValueError("Amplitude must be between 0.5 and 1.0")
            if not (3.0 <= sigma_x <= 15.0):
                raise ValueError("Sigma X must be between 3.0 and 15.0")
            if not (3.0 <= sigma_y <= 15.0):
                raise ValueError("Sigma Y must be between 3.0 and 15.0")
            
            # Generate Gaussian image
            gaussian = create_gaussian_image(amp, sigma_x, sigma_y)
            
            # Normalize for display
            gaussian_norm = (gaussian - gaussian.min()) / (gaussian.max() - gaussian.min())
            
            # Update plot
            ax.clear()
            ax.set_title(f"Gaussian (A={amp:.2f}, σx={sigma_x:.1f}, σy={sigma_y:.1f})")
            im = ax.imshow(gaussian_norm, cmap='viridis')
            fig.colorbar(im, ax=ax)
            canvas.draw()
            
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

    # Create main window
    root = tk.Tk()
    root.title("Gaussian Image Generator")
    
    # Configure style for a modern look
    style = ttk.Style()
    if root.tk.call('tk', 'windowingsystem') == 'aqua':  # macOS
        style.theme_use('aqua')
    else:
        style.theme_use('clam')
    
    # Create main frames
    control_frame = ttk.Frame(root, padding="10")
    control_frame.grid(row=0, column=0, sticky="nsew")
    
    plot_frame = ttk.Frame(root, padding="10")
    plot_frame.grid(row=0, column=1, sticky="nsew")
    
    # Parameter inputs
    ttk.Label(control_frame, text="Parameters", font=('Helvetica', 12, 'bold')).grid(
        row=0, column=0, columnspan=2, pady=(0,10))
    
    # Amplitude input
    ttk.Label(control_frame, text="Amplitude (0.5 - 1.0):").grid(row=1, column=0, sticky="w")
    amp_entry = ttk.Entry(control_frame, width=10)
    amp_entry.insert(0, "0.75")
    amp_entry.grid(row=1, column=1, padx=5, pady=5)
    
    # Sigma X input
    ttk.Label(control_frame, text="Sigma X (3.0 - 15.0):").grid(row=2, column=0, sticky="w")
    sigma_x_entry = ttk.Entry(control_frame, width=10)
    sigma_x_entry.insert(0, "9.0")
    sigma_x_entry.grid(row=2, column=1, padx=5, pady=5)
    
    # Sigma Y input
    ttk.Label(control_frame, text="Sigma Y (3.0 - 15.0):").grid(row=3, column=0, sticky="w")
    sigma_y_entry = ttk.Entry(control_frame, width=10)
    sigma_y_entry.insert(0, "9.0")
    sigma_y_entry.grid(row=3, column=1, padx=5, pady=5)
    
    # Generate button
    generate_btn = ttk.Button(control_frame, text="Generate Image", command=update_image)
    generate_btn.grid(row=4, column=0, columnspan=2, pady=20)
    
    # Create matplotlib figure
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def save_image():
        try:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"gaussian_{timestamp}.png"
            fig.savefig(filename)
            messagebox.showinfo("Success", f"Image saved as {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image: {str(e)}")
    
    # Save button
    save_btn = ttk.Button(control_frame, text="Save Image", command=save_image)
    save_btn.grid(row=5, column=0, columnspan=2, pady=(0,10))
    
    # Configure grid
    root.grid_columnconfigure(1, weight=1)
    root.grid_rowconfigure(0, weight=1)
    
    # Initial plot
    update_image()
    
    # Center window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    def on_closing():
        try:
            plt.close('all')
            root.destroy()
        except Exception as e:
            print(f"Error during cleanup: {str(e)}")
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    return root

if __name__ == "__main__":
    root = create_gui()
    root.mainloop()
