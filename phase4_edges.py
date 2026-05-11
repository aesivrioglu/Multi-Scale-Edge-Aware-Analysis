import cv2
import numpy as np
import os

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# Ortak yardımcı modülümüz
from utils import load_image, get_representative_images

def get_edge_maps(smoothed_img):
    """
    Yumuşatılmış bir görüntü üzerinde 3 farklı kenar bulucu (Sobel, Scharr, Canny) çalıştırır.
    """
    edges = {}

    # 1. Sobel Gradient Magnitude (X ve Y yönlerindeki türevlerin büyüklüğü)
    sobelx = cv2.Sobel(smoothed_img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(smoothed_img, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobelx, sobely)
    edges['Sobel Magnitude'] = cv2.convertScaleAbs(sobel_mag) # 0-255 uint8'e çevir

    # 2. Scharr Gradient Magnitude (Sobel'e göre özellikle çapraz kenarlarda daha hassastır)
    scharrx = cv2.Scharr(smoothed_img, cv2.CV_64F, 1, 0)
    scharry = cv2.Scharr(smoothed_img, cv2.CV_64F, 0, 1)
    scharr_mag = cv2.magnitude(scharrx, scharry)
    edges['Scharr Magnitude'] = cv2.convertScaleAbs(scharr_mag)

    # 3. Canny Edge Detection (Gürültüye en dayanıklı klasik yöntem)
    # Eşik değerlerini (50, 150) standart bıraktık.
    edges['Canny'] = cv2.Canny(smoothed_img, 50, 150)

    return edges

def save_experimental_matrix(original, img_name, output_dir):
    """
    3 Yumuşatma x 3 Kenar Bulma olacak şekilde 3x3'lük bir figür oluşturur ve kaydeder.
    """
    # Ödev gereği 3 farklı pre-edge (ön işleme) filtresi seçiyoruz
    smoothers = {
        'Gaussian Blur': cv2.GaussianBlur(original, (5, 5), sigmaX=1.5),
        'Bilateral Filter': cv2.bilateralFilter(original, d=9, sigmaColor=75, sigmaSpace=75),
        'NLM Filter': cv2.fastNlMeansDenoising(original, None, h=10, templateWindowSize=7, searchWindowSize=21)
    }

    # 3x3'lük bir alt grafik (subplot) ızgarası açıyoruz
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(f"3x3 Experimental Matrix for: {img_name}", fontsize=18, fontweight='bold', y=0.95)

    # Matrisi satır satır ve sütun sütun doldur
    for row_idx, (smooth_name, smooth_img) in enumerate(smoothers.items()):
        edge_maps = get_edge_maps(smooth_img)

        for col_idx, (edge_name, edge_img) in enumerate(edge_maps.items()):
            ax = axes[row_idx, col_idx]
            ax.imshow(edge_img, cmap='gray')

            # Sütun başlıkları (Edge Detectors - Sadece en üst satırda)
            if row_idx == 0:
                ax.set_title(edge_name, fontsize=14, pad=10)

            # Satır başlıkları (Smoothing Filters - Sadece en sol sütunda)
            if col_idx == 0:
                ax.set_ylabel(smooth_name, fontsize=14, labelpad=15)

            # Eksen sayılarını gizle, resimler net görünsün
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.93]) # Başlığın resimlerle çakışmasını engelle

    # Raporluk formatta PNG kaydet
    safe_name = img_name.replace(" ", "_").lower()
    save_path = os.path.join(output_dir, f"{safe_name}_edge_matrix.png")

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved Matrix: {save_path}")

if __name__ == "__main__":
    DATASET_DIR = "dataset"
    OUTPUT_DIR = "outputs/Phase4_Edges"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"--- Starting Phase 4 (3x3 Experimental Matrix) ---")
    images = get_representative_images()

    for label, filename in images.items():
        img_path = os.path.join(DATASET_DIR, filename)

        try:
            img_gray = load_image(img_path, as_gray=True)
            save_experimental_matrix(img_gray, label, OUTPUT_DIR)
        except Exception as e:
            print(f"Error processing {label}: {e}")

    print("Phase 4 complete! Check your outputs folder.\n")

