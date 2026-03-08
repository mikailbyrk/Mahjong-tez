import pandas as pd
import os
import shutil

# --- DOSYA YOLLARI (Kendi bilgisayarına göre kontrol et) ---
# İndirdiğin zip'ten çıkan CSV ve resim klasörünün adları
csv_yolu = 'data.csv'       
resim_klasoru = 'images'    

# Resimlerin taşınacağı yeni ve düzenli ana klasör
hedef_klasor = 'dataset/train' 

# 1. Ana hedef klasörü oluştur
os.makedirs(hedef_klasor, exist_ok=True)

# 2. CSV dosyasını oku
# Not: Eğer CSV'nde sütun isimleri farklıysa 'image-name' ve 'label-name' kısımlarını değiştir.
df = pd.read_csv(csv_yolu)

basarili_sayisi = 0

# 3. Her bir resim için döngüye gir ve yerine yerleştir
for index, row in df.iterrows():
    dosya_adi = str(row['image-name'])
    sinif_adi = str(row['label-name']).strip() # Örn: "bamboo-1"
    
    # Hedefte bu sınıf için klasör yoksa oluştur (Örn: dataset/train/bamboo-1)
    sinif_klasoru = os.path.join(hedef_klasor, sinif_adi)
    os.makedirs(sinif_klasoru, exist_ok=True)
    
    # Dosyayı eski yerinden yeni klasörüne kopyala
    eski_yol = os.path.join(resim_klasoru, dosya_adi)
    yeni_yol = os.path.join(sinif_klasoru, dosya_adi)
    
    if os.path.exists(eski_yol):
        shutil.copy(eski_yol, yeni_yol)
        basarili_sayisi += 1
    else:
        print(f"Uyarı: {dosya_adi} bulunamadı!")

print(f"\nİşlem Tamam! {basarili_sayisi} adet resim başarıyla {hedef_klasor} içine sınıflandırıldı.")