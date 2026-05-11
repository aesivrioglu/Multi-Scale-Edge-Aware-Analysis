import cv2
import numpy as np
import os

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from utils import load_image, get_representative_images

def detect_lines(img_path, output_dir, img_name):
    """
    Şemsiyeli gece fotoğrafında yaya geçidi çizgilerini bulur.
    Bilateral Filter -> Canny Edge -> HoughLinesP
    """
    img_color = cv2.imread(img_path)
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)

    # 1. Ön İşleme (Bilateral ile gürültüyü sil, kenarı koru)
    blurred = cv2.bilateralFilter(img_gray, d=9, sigmaColor=75, sigmaSpace=75)

    # 2. Canny ile Kenar Çıkar
    edges = cv2.Canny(blurred, 50, 150)

    # 3. Hough Line Tespiti (Olasılıksal - Probabilistic)
    # minLineLength: Çizgi sayılacak minimum piksel uzunluğu
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=60, maxLineGap=10)

    # Çizgileri orijinal renkli resmin üzerine çiz (Yeşil renk)
    result_img = img_color.copy()
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(result_img, (x1, y1), (x2, y2), (0, 255, 0), 3)

    # Görselleştir ve Kaydet
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle(f"Hough Line Detection: {img_name}", fontsize=16, fontweight='bold')

    axes[0].imshow(edges, cmap='gray')
    axes[0].set_title("Canny Edges (After Bilateral)")
    axes[0].axis('off')

    axes[1].imshow(result_img)
    axes[1].set_title(f"Detected Lines (Found: {len(lines) if lines is not None else 0})")
    axes[1].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"hough_lines_{img_name.replace(' ', '_').lower()}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved Line Detection -> {save_path}")

def detect_circles(img_path, output_dir, img_name):
    """
    Bozuk para fotoğrafında daireleri bulur.
    Median Blur -> HoughCircles (Kendi içinde Canny kullanır)
    """
    img_color = cv2.imread(img_path)
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)

    # Daire tespiti median blur ile çok daha kararlı çalışır
    blurred = cv2.medianBlur(img_gray, 5)

    # Hough Circle Tespiti
    # param1: Canny üst eşik değeri, param2: Merkez bulma hassasiyeti (düşükse daha çok yanlış daire bulur)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
                               param1=100, param2=40, minRadius=30, maxRadius=120)

    result_img = img_color.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            # Dış çemberi çiz (Kırmızı)
            cv2.circle(result_img, (i[0], i[1]), i[2], (255, 0, 0), 4)
            # Merkezi işaretle (Mavi)
            cv2.circle(result_img, (i[0], i[1]), 2, (0, 0, 255), 5)

    # Görselleştir ve Kaydet
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle(f"Hough Circle Detection: {img_name}", fontsize=16, fontweight='bold')

    axes[0].imshow(blurred, cmap='gray')
    axes[0].set_title("Smoothed Input (Median Blur)")
    axes[0].axis('off')

    axes[1].imshow(result_img)
    axes[1].set_title(f"Detected Circles (Found: {circles.shape[1] if circles is not None else 0})")
    axes[1].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"hough_circles_{img_name.replace(' ', '_').lower()}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved Circle Detection -> {save_path}")

if __name__ == "__main__":
    DATASET_DIR = "dataset"
    OUTPUT_DIR = "outputs/Phase5_Hough"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("--- Starting Phase 5 (Hough Transforms) ---")
    images = get_representative_images()

    # 1. Çizgi Tespiti için Umbrella Night'ı seçiyoruz
    if "Umbrella Night" in images:
        img_path = os.path.join(DATASET_DIR, images["Umbrella Night"])
        detect_lines(img_path, OUTPUT_DIR, "Umbrella Night")

    # 2. Daire Tespiti için Canadian Coins'i seçiyoruz
    if "Canadian Coins (Piggybank)" in images:
        img_path = os.path.join(DATASET_DIR, images["Canadian Coins (Piggybank)"])
        detect_circles(img_path, OUTPUT_DIR, "Canadian Coins")

    print("Phase 5 complete! The pipeline is officially DONE. 🎉\n")