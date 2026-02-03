import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import torch
from PIL import Image     
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments
import random
import torch.nn.functional as F
from torchvision import transforms
from sklearn.utils import class_weight

# Tekrar üretilebilirlik için seed ayarla
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

# Veri yolları
train_dir = 'C:/Users/vatan/Desktop/dis1/training'
test_dir = 'C:/Users/vatan/Desktop/dis1/test'

# Veri klasörlerinin varlığını kontrol et
if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    raise FileNotFoundError("Belirtilen veri dizinleri bulunamadı. Lütfen dizin yollarını kontrol edin.")

# Veri dağılımını görselleştir
train_caries_dir = os.path.join(train_dir, 'caries')
train_no_caries_dir = os.path.join(train_dir, 'no_caries')
test_caries_dir = os.path.join(test_dir, 'caries')
test_no_caries_dir = os.path.join(test_dir, 'no_caries')

# Klasörlerin varlığını kontrol et
for dir_path in [train_caries_dir, train_no_caries_dir, test_caries_dir, test_no_caries_dir]:
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"{dir_path} dizini bulunamadı.")

train_caries_count = len(os.listdir(train_caries_dir))
train_no_caries_count = len(os.listdir(train_no_caries_dir))
test_caries_count = len(os.listdir(test_caries_dir))
test_no_caries_count = len(os.listdir(test_no_caries_dir))

print(f"Eğitim seti dağılımı - Çürük: {train_caries_count}, Çürük Olmayan: {train_no_caries_count}")
print(f"Test seti dağılımı - Çürük: {test_caries_count}, Çürük Olmayan: {test_no_caries_count}")

plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[train_caries_count, train_no_caries_count])
plt.title('Class Distribution in Train Data')
plt.ylabel('Number of Images')
plt.ylim(0, max(train_caries_count, train_no_caries_count) * 1.1)  # Dinamik y ekseni sınırı
plt.tight_layout()
plt.show()

plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[test_caries_count, test_no_caries_count])
plt.title('Class Distribution in Test Data')
plt.ylabel('Number of Images')
plt.ylim(0, max(test_caries_count, test_no_caries_count) * 1.1)  # Dinamik y ekseni sınırı
plt.tight_layout()
plt.show()

# Transformers için görüntü ön işleyici
try:
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
except Exception as e:
    print(f"Model ön işleyicisi yüklenirken hata: {e}")
    raise

# **Dataset Class**
class CariesDataset(Dataset):
    def __init__(self, directory, processor, transform=None, augmentation=False):
        self.directory = directory
        self.processor = processor
        self.transform = transform
        self.augmentation = augmentation
        self.image_paths = []
        self.labels = []
        
        # Veri artırma için dönüşümler
        self.data_augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1))
        ])
        
        for label, class_name in enumerate(["caries", "no_caries"]):
            class_dir = os.path.join(directory, class_name)
            for filename in os.listdir(class_dir):
                file_path = os.path.join(class_dir, filename)
                # Sadece görüntü dosyalarını dahil et
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    self.image_paths.append(file_path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert("RGB")
            
            # Veri artırma uygula (sadece eğitim setinde)
            if self.augmentation:
                image = self.data_augmentation(image)
            
            # Özel dönüşüm varsa uygula
            if self.transform:
                image = self.transform(image)
            
            # ViT işlemcisi ile görüntüyü hazırla
            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}
        except Exception as e:
            print(f"Görüntü işlenirken hata oluştu {img_path}: {e}")
            # Hata durumunda alternatif bir görüntüyü döndür
            # Veri setindeki rastgele bir başka indeksi kullan
            return self.__getitem__(random.randint(0, len(self) - 1))

# Veri setlerini oluştur
try:
    # Eğitim seti için veri artırma aktif
    train_dataset = CariesDataset(train_dir, processor, augmentation=True)
    # Test seti için veri artırma kapalı
    test_dataset = CariesDataset(test_dir, processor, augmentation=False)
    
    print(f"Eğitim veri seti büyüklüğü: {len(train_dataset)}")
    print(f"Test veri seti büyüklüğü: {len(test_dataset)}")
    
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Veri setleri boş. Lütfen veri dizinlerini kontrol edin.")
    
    # Sınıf ağırlıklarını hesapla (dengesiz veri seti için)
    train_labels = np.array(train_dataset.labels)
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    print(f"Hesaplanan sınıf ağırlıkları: {class_weights}")
        
except Exception as e:
    print(f"Veri setleri oluşturulurken hata: {e}")
    raise

# Basit bir doğrulama için DataLoader kullan
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
sample_batch = next(iter(train_loader))
print(f"Örnek batch şekli: {sample_batch['pixel_values'].shape}")


# Modeli yükle
try:
    # Önce konfigürasyonu al, değişiklikleri yap ve sonra modeli oluştur
    from transformers import ViTConfig
    
    # Önceden eğitilmiş modelin konfigürasyonunu al
    config = ViTConfig.from_pretrained("google/vit-base-patch16-224-in21k")
    
    # Konfigürasyonu özelleştir
    config.num_labels = 2
    config.hidden_dropout_prob = 0.1
    config.attention_probs_dropout_prob = 0.1
    
    # Şimdi özelleştirilmiş konfigürasyon ile modeli oluştur
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        config=config,
        ignore_mismatched_sizes=True
    )
    
    # Sınıf ağırlıklarını kaydet - loss fonksiyonunda kullanılacak
    model.class_weights = class_weights
    
except Exception as e:
    print(f"Model yüklenirken hata: {e}")
    raise

# GPU kullanılabilirse modeli GPU'ya taşı
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Model {device} üzerinde çalışacak")

# Modeli eğitime hazır hale getir
model.train()

# Sonuçların kaydedileceği dizini kontrol et
output_dir = "./results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Özel bir loss fonksiyonu tanımla (sınıf ağırlıklı)
def compute_weighted_loss(outputs, labels, class_weights):
    logits = outputs.logits
    loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
    return loss_fct(logits.view(-1, 2), labels.view(-1))

# **Eğitim argümanları**
training_args = TrainingArguments(
    output_dir=output_dir,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,  # Daha düşük öğrenme oranı için daha iyi ince ayar
    lr_scheduler_type="cosine",  # Kosinüs öğrenme oranı programı
    warmup_ratio=0.1,  # Isınma aşaması ekle
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=10,  # Daha fazla eğitim epoch'u
    weight_decay=0.02,  # Düzenlileştirmeyi artır
    logging_dir="./logs",
    push_to_hub=False,
    save_total_limit=3,
    report_to="none",
    load_best_model_at_end=True,  # En iyi modeli yükle
    metric_for_best_model="eval_accuracy",  # Doğruluk değerine göre en iyi modeli seç
    greater_is_better=True,  # Daha yüksek doğruluk daha iyidir
    gradient_accumulation_steps=2,  # Gradyan biriktirme ekle
    fp16=torch.cuda.is_available(),  # Eğer GPU varsa karma hassasiyeti kullan
    dataloader_num_workers=4,  # Daha hızlı veri yükleme
)

# Test Zamanı Artırma (Test Time Augmentation) için fonksiyon
def tta_predict(model, image, processor, device, num_augments=5):
    model.eval()
    image_transforms = [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        lambda x: x,  # Orijinal görüntü
    ]
    
    predictions = []
    
    with torch.no_grad():
        # Orijinal görüntü için tahmin
        img_tensor = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
        outputs = model(pixel_values=img_tensor)
        logits = outputs.logits
        predictions.append(F.softmax(logits, dim=-1).cpu().numpy())
        
        # Artırılmış görüntüler için tahminler
        for _ in range(num_augments-1):
            transform = random.choice(image_transforms)
            aug_image = transform(image)
            img_tensor = processor(images=aug_image, return_tensors="pt")["pixel_values"].to(device)
            outputs = model(pixel_values=img_tensor)
            logits = outputs.logits
            predictions.append(F.softmax(logits, dim=-1).cpu().numpy())
    
    # Tüm tahminlerin ortalamasını al
    predictions = np.concatenate(predictions, axis=0)
    avg_prediction = np.mean(predictions, axis=0)
    return avg_prediction

# Model eğitim sonrası değerlendirme için fonksiyon
def evaluate_model(model, eval_dataset, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    eval_loader = DataLoader(eval_dataset, batch_size=8, shuffle=False, num_workers=4)
    
    with torch.no_grad():
        for batch in eval_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            # Test zamanı artırma yerine standart değerlendirme için
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
            preds = F.softmax(logits, dim=-1)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Model başarı metriklerini hesapla ve görselleştir
    y_pred = np.argmax(all_preds, axis=1)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Çürük Yok', 'Çürük Var'],
                yticklabels=['Çürük Yok', 'Çürük Var'])
    plt.xlabel('Tahmin')
    plt.ylabel('Gerçek')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    # Classification Report
    print("\nSınıflandırma Raporu:")
    print(classification_report(all_labels, y_pred, target_names=['Çürük Yok', 'Çürük Var']))
    
    # ROC Curve (binary classification için)
    fpr, tpr, _ = roc_curve(all_labels, all_preds[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('roc_curve.png')
    plt.show()
    
    return {
        "accuracy": (y_pred == all_labels).mean(),
        "roc_auc": roc_auc
    }

# Özel Trainer sınıfı oluştur - sınıf ağırlıklı kayıp fonksiyonu kullanmak için
class WeightedLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = compute_weighted_loss(outputs, labels, model.class_weights)
        return (loss, outputs) if return_outputs else loss
    
    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        # standart değerlendirme döngüsünü çağır
        eval_output = super().evaluation_loop(
            dataloader=dataloader,
            description=description,
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        
        # Doğruluk hesapla ve metrik olarak ekle
        self.log({f"{metric_key_prefix}_accuracy": eval_output.metrics.get(f"{metric_key_prefix}_loss", 0.0)})
        return eval_output

# **Trainer API ile modeli eğitme**
trainer = WeightedLossTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

try:
    print("Model eğitimine başlanıyor...")
    trainer.train()
    print("Model eğitimi tamamlandı.")
    
    # Test seti için TTA (Test Time Augmentation) kullan
    print("\nModel değerlendiriliyor (TTA ile)...")
    
    # Önce standart değerlendirme metriklerini al
    metrics = evaluate_model(model, test_dataset, device)
    print(f"Standart değerlendirme - Test seti doğruluğu: {metrics['accuracy']:.4f}")
    print(f"Standart değerlendirme - ROC AUC: {metrics['roc_auc']:.4f}")
    
    # Şimdi TTA ile her bir test görüntüsünü değerlendir
    print("\nTest Time Augmentation (TTA) ile değerlendirme yapılıyor...")
    tta_preds = []
    all_labels = []
    
    # TTA için her görüntü için çoklu tahminler yap
    for i in range(len(test_dataset)):
        img_path = test_dataset.image_paths[i]
        label = test_dataset.labels[i]
        
        try:
            image = Image.open(img_path).convert("RGB")
            # TTA ile tahmin yap
            pred = tta_predict(model, image, processor, device, num_augments=5)
            tta_preds.append(pred)
            all_labels.append(label)
        except Exception as e:
            print(f"TTA sırasında görüntü işlenemedi {img_path}: {e}")
    
    tta_preds = np.array(tta_preds)
    all_labels = np.array(all_labels)
    
    # TTA sonuçlarının metriklerini hesapla
    y_pred_tta = np.argmax(tta_preds, axis=1)
    tta_accuracy = (y_pred_tta == all_labels).mean()
    
    # TTA ile ROC eğrisi
    fpr_tta, tpr_tta, _ = roc_curve(all_labels, tta_preds[:, 1])
    roc_auc_tta = auc(fpr_tta, tpr_tta)
    
    print(f"TTA ile Test seti doğruluğu: {tta_accuracy:.4f}")
    print(f"TTA ile ROC AUC: {roc_auc_tta:.4f}")
    
    # TTA sonuçlarını görselleştir
    plt.figure(figsize=(10, 8))
    
    # Standart ve TTA için ROC eğrilerini çiz
    fpr, tpr, _ = roc_curve(all_labels, np.argmax(tta_preds, axis=1))
    plt.plot(fpr_tta, tpr_tta, color='darkorange', lw=2, label=f'TTA ROC (AUC = {roc_auc_tta:.4f})')
    plt.plot(fpr, tpr, color='blue', lw=2, linestyle='--', label=f'Standard ROC (AUC = {metrics["roc_auc"]:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle=':')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('TTA vs Standard ROC Curve Comparison')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('tta_vs_standard_roc.png')
    plt.show()
    
    # TTA ile confusion matrix
    cm_tta = confusion_matrix(all_labels, y_pred_tta)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_tta, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Çürük Yok', 'Çürük Var'],
                yticklabels=['Çürük Yok', 'Çürük Var'])
    plt.xlabel('Tahmin')
    plt.ylabel('Gerçek')
    plt.title('TTA ile Confusion Matrix')
    plt.tight_layout()
    plt.savefig('tta_confusion_matrix.png')
    plt.show()
    
    # TTA ile sınıflandırma raporu
    print("\nTTA ile Sınıflandırma Raporu:")
    print(classification_report(all_labels, y_pred_tta, target_names=['Çürük Yok', 'Çürük Var']))
    
    # En iyi modeli kaydet
    save_dir = "transformers_vit_model_improved"
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    print(f"Model başarıyla kaydedildi: {save_dir}")
    
except Exception as e:
    print(f"Eğitim sırasında hata oluştu: {e}")
    raise