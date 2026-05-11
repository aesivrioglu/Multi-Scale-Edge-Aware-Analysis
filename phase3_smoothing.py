import cv2
import os

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from utils import load_image, get_representative_images

def apply_smoothing_filters(image):
    smoothed = {}
    smoothed['Gaussian (5x5)'] = cv2.GaussianBlur(image, (5, 5), sigmaX=1.5)
    smoothed['Median (k=5)'] = cv2.medianBlur(image, 5)
    smoothed['Bilateral'] = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    smoothed['NLM'] = cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)
    return smoothed

def save_smoothing_plot(original, smoothed_dict, img_name, output_dir):
    n_plots = len(smoothed_dict) + 1
    fig, axes = plt.subplots(1, n_plots, figsize=(20, 5))
    fig.suptitle(f"Pre-edge Smoothing for: {img_name}", fontsize=16)

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title("Original")
    axes[0].axis('off')

    for i, (filter_name, img) in enumerate(smoothed_dict.items(), start=1):
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(filter_name)
        axes[i].axis('off')

    plt.tight_layout()
    safe_name = img_name.replace(" ", "_").lower()
    save_path = os.path.join(output_dir, f"{safe_name}_smoothing.png")

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    DATASET_DIR = "dataset"
    OUTPUT_DIR = "outputs/Phase3_Smoothing"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"--- Starting Phase 3 (Smoothing) ---")
    images = get_representative_images()

    for label, filename in images.items():
        img_path = os.path.join(DATASET_DIR, filename)
        img_gray = load_image(img_path, as_gray=True)
        smoothed_images = apply_smoothing_filters(img_gray)
        save_smoothing_plot(img_gray, smoothed_images, label, OUTPUT_DIR)

    print("Phase 3 complete!\n")