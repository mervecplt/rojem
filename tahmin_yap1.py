import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import seaborn as sns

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
        curum_skoru = tahminler[0][0].item()  # Çürük olma olasılığı (0. sınıf)
    
    # Sonuçları döndür
    sinif_adi = "Çürük" if sinif_id == 0 else "Çürük Yok"
    return sinif_id, curum_skoru, sinif_adi, guven_skoru

# Test görüntülerinde tahmin yapma
test_dir = 'C:/Users/vatan/Desktop/dis1/test'  # Test klasörünün yolu

# Sonuçları tutacak listeler
y_true = []  # Gerçek etiketler
y_pred = []  # Tahmin edilen etiketler
y_scores = []  # Çürük sınıfı için olasılık skorları
dosya_adlari = []  # Dosya adları
tahmin_sonuclari = []  # Detaylı sonuçları tutacak liste

# Test için çürük görüntüleri
curukleri_test_et = os.path.join(test_dir, 'caries')
for dosya in os.listdir(curukleri_test_et):
    resim_yolu = os.path.join(curukleri_test_et, dosya)
    sinif_id, curum_skoru, sinif_adi, guven_skoru = tahmin_yap(resim_yolu)
    
    y_true.append(0)  # 0: Çürük sınıfı
    y_pred.append(sinif_id)
    y_scores.append(curum_skoru)
    dosya_adlari.append(dosya)
    
    # Tahmin sonuçlarını kaydet
    tahmin_sonuclari.append({
        'dosya': dosya,
        'gercek_sinif': 'Çürük',
        'tahmin_sinif': sinif_adi,
        'guven_skoru': guven_skoru
    })
    
    print(f"Dosya: {dosya}, Tahmin: {sinif_adi}, Güven: {guven_skoru:.2f}")

# Test için çürük olmayan görüntüleri
curukleri_olmayan_test_et = os.path.join(test_dir, 'no_caries')
for dosya in os.listdir(curukleri_olmayan_test_et):
    resim_yolu = os.path.join(curukleri_olmayan_test_et, dosya)
    sinif_id, curum_skoru, sinif_adi, guven_skoru = tahmin_yap(resim_yolu)
    
    y_true.append(1)  # 1: Çürük Yok sınıfı
    y_pred.append(sinif_id)
    y_scores.append(curum_skoru)
    dosya_adlari.append(dosya)
    
    # Tahmin sonuçlarını kaydet
    tahmin_sonuclari.append({
        'dosya': dosya,
        'gercek_sinif': 'Çürük Yok',
        'tahmin_sinif': sinif_adi,
        'guven_skoru': guven_skoru
    })
    
    print(f"Dosya: {dosya}, Tahmin: {sinif_adi}, Güven: {guven_skoru:.2f}")

# Doğruluk hesapla
dogru_tahminler = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
toplam_tahmin = len(y_true)
dogruluk = dogru_tahminler / toplam_tahmin
print(f"\nToplam doğruluk: {dogruluk:.2f} ({dogru_tahminler}/{toplam_tahmin})")

# Sınıf etiketleri
sinif_etiketleri = ['Çürük', 'Çürük Yok']

# 1. Karışıklık Matrisi (Confusion Matrix)
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=sinif_etiketleri, 
            yticklabels=sinif_etiketleri)
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek')
plt.title('Karışıklık Matrisi')
plt.savefig('confusion_matrix.png')
plt.show()

# 2. Sınıflandırma Raporu
rapor = classification_report(y_true, y_pred, target_names=sinif_etiketleri)
print("\nSınıflandırma Raporu:")
print(rapor)

# 3. ROC Eğrisi
# Çürük sınıfı için y_true'yu binary yapıyoruz (0: Çürük, diğerleri: Çürük Yok)
y_true_binary = [1 if label == 1 else 0 for label in y_true]
# y_scores'u çürük olmama skoru olarak ayarlıyoruz (1 - çürük skoru)
y_scores_adjusted = [1 - score for score in y_scores]

fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores_adjusted)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Eğrisi (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı')
plt.ylabel('Doğru Pozitif Oranı')
plt.title('ROC Eğrisi')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')
plt.show()

# 4. Precision-Recall Eğrisi
precision, recall, _ = precision_recall_curve(y_true_binary, y_scores_adjusted)
pr_auc = auc(recall, precision)

plt.figure(figsize=(10, 8))
plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall Eğrisi (AUC = {pr_auc:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Eğrisi')
plt.legend(loc="best")
plt.savefig('precision_recall_curve.png')
plt.show()

# 5. Yanlış sınıflandırılan örnekleri görüntüleme
yanlis_siniflandirilan = [(dosya, true, sinif_etiketleri[pred]) 
                       for dosya, true, pred in zip(dosya_adlari, y_true, y_pred) 
                       if true != pred]

print("\nYanlış Sınıflandırılan Örnekler:")
for dosya, true, pred in yanlis_siniflandirilan[:10]:  # İlk 10 örneği göster
    print(f"Dosya: {dosya}, Gerçek: {sinif_etiketleri[true]}, Tahmin: {pred}")

# Detaylı tahmin sonuçlarını CSV olarak kaydet
try:
    import pandas as pd
    sonuc_df = pd.DataFrame(tahmin_sonuclari)
    sonuc_df.to_csv('tahmin_sonuclari.csv', index=False)
    print("\nTahmin sonuçları 'tahmin_sonuclari.csv' dosyasına kaydedildi.")
except ImportError:
    print("\nPandas kütüphanesi bulunamadı, CSV kaydedilmedi.")

print("\nGörselleştirmeler kaydedildi: confusion_matrix.png, roc_curve.png, precision_recall_curve.png")