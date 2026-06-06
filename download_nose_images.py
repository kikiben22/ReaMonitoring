# TELECHARGEMENT IMAGES NOSE BLEEDING
# Telecharge des images depuis Bing pour augmenter le dataset
# pip install icrawler

import os, sys

OUI_DIR = r"C:\Users\DELL\Desktop\detection\data\NOSE BLEEDING\Oui assignement"
NON_DIR = r"C:\Users\DELL\Desktop\detection\data\NOSE BLEEDING\Non assignement"

N_OUI = 150   # images saignement a telecharger
N_NON = 150   # images nez normal a telecharger

os.makedirs(OUI_DIR, exist_ok=True)
os.makedirs(NON_DIR, exist_ok=True)

try:
    from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
except ImportError:
    print("Installation icrawler...")
    os.system("pip install icrawler")
    from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

def download(keyword, save_dir, max_num):
    print(f"\n[DOWNLOAD] '{keyword}' -> {max_num} images -> {save_dir}")
    crawler = BingImageCrawler(
        storage={"root_dir": save_dir},
        feeder_threads=1,
        parser_threads=1,
        downloader_threads=4,
    )
    crawler.crawl(
        keyword=keyword,
        max_num=max_num,
        min_size=(80, 80),
        file_idx_offset="auto",
    )

print("="*55)
print("TELECHARGEMENT DATASET NOSE BLEEDING")
print("="*55)

# Images AVEC saignement
download("nose bleeding epistaxis patient",          OUI_DIR, N_OUI // 3)
download("epistaxis nosebleed medical",              OUI_DIR, N_OUI // 3)
download("saignement de nez patient",                OUI_DIR, N_OUI // 3)

# Images SANS saignement (nez normal)
download("normal nose face close up",                NON_DIR, N_NON // 3)
download("patient face hospital no bleeding",        NON_DIR, N_NON // 3)
download("visage patient soins intensifs normal",    NON_DIR, N_NON // 3)

# Compter
oui_count = len([f for f in os.listdir(OUI_DIR) if f.lower().endswith(('.jpg','.jpeg','.png','.jfif'))])
non_count = len([f for f in os.listdir(NON_DIR) if f.lower().endswith(('.jpg','.jpeg','.png','.jfif'))])

print(f"\n{'='*55}")
print(f"TOTAL apres telechargement :")
print(f"  oui (saignement) : {oui_count} images")
print(f"  non (normal)     : {non_count} images")
print(f"\nMaintenant lance : python train_nose_model.py")
