import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision 
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ==========================================
# PARÇA 1: MOTOR (CNN MİMARİSİ)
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
# PARÇA 2: YAKIT (VERİ YÜKLEYİCİ)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Eğitim şu cihazda yapılıyor: {device}")

# Burada başındaki torchvision kelimesini kaldırdık ve sadece transforms bıraktık
transform_kurallari = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

DATA_YOLU = './dataset/train' 
mahjong_dataset = datasets.ImageFolder(root=DATA_YOLU, transform=transform_kurallari)
veri_yukleyici = DataLoader(mahjong_dataset, batch_size=32, shuffle=True)

# ==========================================
# PARÇA 3: KONTAK ANAHTARI (EĞİTİM DÖNGÜSÜ)
# ==========================================
model = MahjongCNN(sinif_sayisi=42).to(device)
hata_fonksiyonu = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCH_SAYISI = 5 

print("Eğitim Başlıyor...\n" + "-"*30)

for epoch in range(EPOCH_SAYISI):
    toplam_hata = 0.0
    for batch_idx, (resimler, etiketler) in enumerate(veri_yukleyici):
        resimler, etiketler = resimler.to(device), etiketler.to(device)
        
        optimizer.zero_grad()
        tahminler = model(resimler)
        hata = hata_fonksiyonu(tahminler, etiketler)
        hata.backward()
        optimizer.step()
        
        toplam_hata += hata.item()
        
        if batch_idx % 10 == 0:
            print(f"Epoch: {epoch+1}/{EPOCH_SAYISI} | Batch: {batch_idx} | Anlık Hata (Loss): {hata.item():.4f}")

    print(f"--- Epoch {epoch+1} Tamamlandı. Ortalama Hata: {toplam_hata/len(veri_yukleyici):.4f} ---\n")

print("Eğitim Bitti! Model taşları tanımayı öğrendi.")
# Öğrenilen ağırlıkları (beyni) bilgisayara kaydet
torch.save(model.state_dict(), 'mahjong_modeli.pth')
print("Modelin beyni 'mahjong_modeli.pth' adıyla başarıyla kaydedildi!")