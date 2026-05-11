import cv2
import os

def load_image(image_path, as_gray=True):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Görsel bulunamadı: {image_path}\nLütfen 'dataset' klasörünü ve dosya adını kontrol edin.")

    img = cv2.imread(image_path)
    if as_gray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def get_representative_images():
    """
    Ödev için seçilen güncel 4 ana test görüntüsü:
    - Şemsiyeli Gece (Gürültü ve Yaya Geçidi Çizgileri)
    - Piggybank Paraları (Net Daireler)
    - Büyüteçli Paralar (Daire ve Pürüzlü Zemin Dokusu)
    - Alet Çantası (Karmaşık Sahne: Çizgi, Daire ve Doku bir arada)
    """
    return {
        "Umbrella Night": "new-york-streets..-By-Dylan-Engels-2.jpg",
        "Canadian Coins (Piggybank)": "piggybank-8Wwft7EYzFg-unsplash.jpg",
        "Coins with Magnifier": "close-up-coins-table.jpg",
        "Tool Array": "StockCake-Organized_Tool_Array-560832-standard.jpg"
    }