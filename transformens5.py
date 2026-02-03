import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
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

# Sınıf ağırlıklarını hesapla
train_counts = np.array([train_no_caries_count, train_caries_count])
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(np.array([0, 1])),  # 0: no_caries, 1: caries
    y=np.array([0] * train_no_caries_count + [1] * train_caries_count)
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
print(f"Hesaplanan sınıf ağırlıkları: {class_weights}")

# Transformers için görüntü ön işleyici
try:
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
except Exception as e:
    print(f"Model ön işleyicisi yüklenirken hata: {e}")
    raise

# Veri artırma dönüşümleri
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.RandomResizedCrop(size=(224, 224), scale=(0.85, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
])

# **Dataset Class**
class CariesDataset(Dataset):
    def __init__(self, directory, processor, is_training=False):
        self.directory = directory
        self.processor = processor
        self.is_training = is_training
        self.image_paths = []
        self.labels = []
        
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
            
            # Eğitim verilerine veri artırma uygula
            if self.is_training:
                image = train_transforms(image)
                
            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}
        except Exception as e:
            print(f"Görüntü işlenirken hata oluştu {img_path}: {e}")
            # Hata durumunda alternatif bir görüntüyü döndür
            # Veri setindeki rastgele bir başka indeksi kullan
            return self.__getitem__(random.randint(0, len(self) - 1))

# Veri setlerini oluştur
try:
    train_dataset = CariesDataset(train_dir, processor, is_training=True)
    test_dataset = CariesDataset(test_dir, processor, is_training=False)
    
    print(f"Eğitim veri seti büyüklüğü: {len(train_dataset)}")
    print(f"Test veri seti büyüklüğü: {len(test_dataset)}")
    
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Veri setleri boş. Lütfen veri dizinlerini kontrol edin.")
        
except Exception as e:
    print(f"Veri setleri oluşturulurken hata: {e}")
    raise

# Basit bir doğrulama için DataLoader kullan
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
sample_batch = next(iter(train_loader))
print(f"Örnek batch şekli: {sample_batch['pixel_values'].shape}")

# Modeli yükle
try:
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        num_labels=2,
        ignore_mismatched_sizes=True
    )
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

# Sınıf ağırlıklarını kullanarak kayıp fonksiyonu tanımla
class WeightedLossTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.args.device) if class_weights is not None else None
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
            
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# **Eğitim argümanları**
training_args = TrainingArguments(
    output_dir=output_dir,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,  # Daha düşük öğrenme oranı
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=10,  # Epoch sayısını artır
    weight_decay=0.01,
    logging_dir="./logs",
    push_to_hub=False,
    save_total_limit=2,
    report_to="none",
    load_best_model_at_end=True,  # En iyi modeli yükle
    metric_for_best_model="eval_loss",  # En iyi modeli seçme kriteri
    fp16=torch.cuda.is_available(),  # FP16 kullanımı (eğer GPU destekliyorsa)
    warmup_ratio=0.1,  # Isınma aşaması
)

# Model eğitim sonrası değerlendirme için fonksiyon
def evaluate_model(model, eval_dataset, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    eval_loader = DataLoader(eval_dataset, batch_size=8)
    
    with torch.no_grad():
        for batch in eval_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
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
    
    # Precision-Recall Eğrisi (özellikle dengesiz veri için önemli)
    precision, recall, _ = precision_recall_curve(all_labels, all_preds[:, 1])
    average_precision = average_precision_score(all_labels, all_preds[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, 
             label=f'Precision-Recall curve (AP = {average_precision:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig('precision_recall_curve.png')
    plt.show()
    
    return {
        "accuracy": (y_pred == all_labels).mean(),
        "roc_auc": roc_auc,
        "average_precision": average_precision
    }

# **Trainer API ile modeli eğitme**
trainer = WeightedLossTrainer(
    class_weights=class_weights_tensor,
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

try:
    print("Model eğitimine başlanıyor...")
    trainer.train()
    print("Model eğitimi tamamlandı.")
    
    # Modeli değerlendir
    print("\nModel değerlendiriliyor...")
    metrics = evaluate_model(model, test_dataset, device)
    print(f"Test seti doğruluğu: {metrics['accuracy']:.4f}")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")
    
    # Modeli kaydet
    save_dir = "transformers_vit_model"
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    print(f"Model başarıyla kaydedildi: {save_dir}")
    
except Exception as e:
    print(f"Eğitim sırasında hata oluştu: {e}")
    raise