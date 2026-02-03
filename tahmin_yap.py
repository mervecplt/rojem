import os
import torch
import numpy as np
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

# Model ve işlemciyi yükle
model_path = "transformers_vit_model"  # Eğittiğiniz modelin kaydedildiği klasör
model = ViTForImageClassification.from_pretrained(model_path)
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# Modeli değerlendirme moduna al
model.eval()

# Tahmin yapmak için fonksiyon
def tahmin_yap(resim_yolu):
    # Resmi yükle ve ön işleme
    image = Image.open(resim_yolu).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    
    # Tahmin yap
    with torch.no_grad():
        outputs = model(**inputs)
        tahminler = torch.softmax(outputs.logits, dim=1)
        sinif_id = torch.argmax(tahminler, dim=1).item()
        guven_skoru = tahminler[0][sinif_id].item()
    
    # Sonuçları döndür
    sinif_adi = "Çürük" if sinif_id == 0 else "Çürük Yok"
    return sinif_adi, guven_skoru

# Test görüntülerinde tahmin yapma
test_dir = 'C:/Users/vatan/Desktop/dis1/test'  # Test klasörünün yolu

# Sonuçları tutacak listeler
dogru_tahminler = 0
toplam_tahmin = 0

# Test için çürük görüntüleri
curukleri_test_et = os.path.join(test_dir, 'caries')
for dosya in os.listdir(curukleri_test_et):
    resim_yolu = os.path.join(curukleri_test_et, dosya)
    sinif, guven = tahmin_yap(resim_yolu)
    
    print(f"Dosya: {dosya}, Tahmin: {sinif}, Güven: {guven:.2f}")
    
    if sinif == "Çürük":
        dogru_tahminler += 1
    toplam_tahmin += 1

# Test için çürük olmayan görüntüleri
curukleri_olmayan_test_et = os.path.join(test_dir, 'no_caries')
for dosya in os.listdir(curukleri_olmayan_test_et):
    resim_yolu = os.path.join(curukleri_olmayan_test_et, dosya)
    sinif, guven = tahmin_yap(resim_yolu)
    
    print(f"Dosya: {dosya}, Tahmin: {sinif}, Güven: {guven:.2f}")
    
    if sinif == "Çürük Yok":
        dogru_tahminler += 1
    toplam_tahmin += 1

# Toplam doğruluk oranını hesapla
dogruluk = dogru_tahminler / toplam_tahmin
print(f"\nToplam doğruluk: {dogruluk:.2f} ({dogru_tahminler}/{toplam_tahmin})")