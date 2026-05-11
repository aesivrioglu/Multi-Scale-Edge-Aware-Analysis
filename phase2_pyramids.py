import cv2
import numpy as np
import os

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# Kendi utils modülümüzden fonksiyonları çekiyoruz
from utils import load_image, get_representative_images

def build_pyramids(image, levels=4):
    gaussian_pyr = [image]
    current_img = image.copy()

    for i in range(1, levels):
        current_img = cv2.pyrDown(current_img)
        gaussian_pyr.append(current_img)

    laplacian_pyr = []
    for i in range(levels - 1):
        current_layer = gaussian_pyr[i]
        up_layer = cv2.pyrUp(gaussian_pyr[i+1])
        height, width = current_layer.shape
        up_layer = cv2.resize(up_layer, (width, height))
        laplacian = cv2.subtract(np.float32(current_layer), np.float32(up_layer))
        laplacian_pyr.append(laplacian)

    laplacian_pyr.append(np.float32(gaussian_pyr[-1]))
    return gaussian_pyr, laplacian_pyr

def save_pyramids_plot(gaussian_pyr, laplacian_pyr, img_name, output_dir):
    levels = len(gaussian_pyr)
    fig, axes = plt.subplots(2, levels, figsize=(16, 8))
    fig.suptitle(f"Multi-Scale Pyramids for: {img_name}", fontsize=16)

    for i in range(levels):
        axes[0, i].imshow(gaussian_pyr[i], cmap='gray')
        axes[0, i].set_title(f"Gaussian L{i}\n{gaussian_pyr[i].shape}")
        axes[0, i].axis('off')

        lap_visual = cv2.normalize(laplacian_pyr[i], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        axes[1, i].imshow(lap_visual, cmap='gray')
        axes[1, i].set_title(f"Laplacian L{i}\n{laplacian_pyr[i].shape}")
        axes[1, i].axis('off')

    plt.tight_layout()
    safe_name = img_name.replace(" ", "_").lower()
    save_path = os.path.join(output_dir, f"{safe_name}_pyramids.png")

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    DATASET_DIR = "dataset"
    OUTPUT_DIR = "outputs/Phase2_Pyramids"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    LEVELS = 4

    print(f"--- Starting Phase 2 (Pyramids) ---")
    images = get_representative_images()

    for label, filename in images.items():
        img_path = os.path.join(DATASET_DIR, filename)
        img_gray = load_image(img_path, as_gray=True)
        g_pyr, l_pyr = build_pyramids(img_gray, levels=LEVELS)
        save_pyramids_plot(g_pyr, l_pyr, label, OUTPUT_DIR)

    print("Phase 2 complete!\n")    