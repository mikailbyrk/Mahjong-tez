import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import random

# ==========================================
# 1. MODELİN İSKELETİ
# ==========================================
class MahjongCNN(nn.Module):
    def __init__(self, sinif_sayisi=42):
        super(MahjongCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 16 * 16, 512)
        self.fc2 = nn.Linear(512, sinif_sayisi)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==========================================
# 2. SINIFLARI YÜKLEME VE OTOMATİK RESİM SEÇME
# ==========================================
DATA_YOLU = './dataset/train'
siniflar = sorted(os.listdir(DATA_YOLU))

# Klasörlerin içinden rastgele bir sınıf seç
rastgele_sinif = random.choice(siniflar)
rastgele_sinif_yolu = os.path.join(DATA_YOLU, rastgele_sinif)

# O sınıfın içindeki resimlerden ilkini seç
resimler = os.listdir(rastgele_sinif_yolu)
secilen_resim = resimler[0] # İlk resmi al
test_resmi_yolu = os.path.join(rastgele_sinif_yolu, secilen_resim)

print(f"\nOtomatik olarak şu resim seçildi ve test ediliyor: {test_resmi_yolu}")

# ==========================================
# 3. BEYNİ YÜKLEME AŞAMASI
# ==========================================
cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MahjongCNN(sinif_sayisi=len(siniflar)).to(cihaz)
model.load_state_dict(torch.load('mahjong_modeli.pth', map_location=cihaz, weights_only=True))
model.eval() 

# ==========================================
# 4. RESMİ İŞLEME VE TAHMİN
# ==========================================
resim = Image.open(test_resmi_yolu).convert('RGB')
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

resim_tensor = transform(resim).unsqueeze(0).to(cihaz)

with torch.no_grad():
    ciktilar = model(resim_tensor)
    _, tahmin_edilen_indeks = torch.max(ciktilar, 1)

gercek_cevap = rastgele_sinif
yapay_zeka_tahmini = siniflar[tahmin_edilen_indeks.item()]

print("-" * 50)
print(f"GERÇEKTE OLAN TAŞ:   {gercek_cevap}")
print(f"YAPAY ZEKANIN TAHMİNİ: {yapay_zeka_tahmini}")
print("-" * 50)

if gercek_cevap == yapay_zeka_tahmini:
    print("✅ SONUÇ: DOĞRU BİLDİ!")
else:
    print("❌ SONUÇ: YANLIŞ BİLDİ.")