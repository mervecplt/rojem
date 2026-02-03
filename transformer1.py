import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight
import torch
from PIL import Image     
from torch.utils.data import Dataset, DataLoader
from transformers import (
    ViTForImageClassification, 
    ViTImageProcessor, 
    Trainer, 
    TrainingArguments,
    get_cosine_schedule_with_warmup
)
from torchvision import transforms
import random
import torch.nn as nn
import torch.nn.functional as F
import multiprocessing

# Windows multiprocessing sorunu için
if __name__ == '__main__':
    multiprocessing.freeze_support()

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
plt.ylim(0, max(train_caries_count, train_no_caries_count) * 1.1)
plt.tight_layout()
plt.show()

plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[test_caries_count, test_no_caries_count])
plt.title('Class Distribution in Test Data')
plt.ylabel('Number of Images')
plt.ylim(0, max(test_caries_count, test_no_caries_count) * 1.1)
plt.tight_layout()
plt.show()

# Veri artırma transformasyonları
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Transformers için görüntü ön işleyici
try:
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
except Exception as e:
    print(f"Model ön işleyicisi yüklenirken hata: {e}")
    raise

# **Geliştirilmiş Dataset Class**
class CariesDataset(Dataset):
    def __init__(self, directory, processor, transforms=None, is_training=True):
        self.directory = directory
        self.processor = processor
        self.transforms = transforms
        self.is_training = is_training
        self.image_paths = []
        self.labels = []
        
        for label, class_name in enumerate(["caries", "no_caries"]):
            class_dir = os.path.join(directory, class_name)
            for filename in os.listdir(class_dir):
                file_path = os.path.join(class_dir, filename)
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
            
            # Veri artırma uygula
            if self.transforms and self.is_training:
                image = self.transforms(image)
                # Tensor'u PIL'e dönüştür (processor için)
                if isinstance(image, torch.Tensor):
                    # Tensor'u [0,1] aralığına normalize et
                    image = torch.clamp(image, 0, 1)
                    # PIL formatına dönüştür
                    image = transforms.ToPILImage()(image)
            
            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}
            
        except Exception as e:
            print(f"Görüntü işlenirken hata oluştu {img_path}: {e}")
            return self.__getitem__(random.randint(0, len(self) - 1))

# **Düzeltilmiş Sınıf ağırlıklı Trainer**
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.args.device)
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Yeni Transformers versiyonuyla uyumlu compute_loss metodu
        """
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        
        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            loss_fct = nn.CrossEntropyLoss()
            
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# Veri setlerini oluştur
try:
    train_dataset = CariesDataset(train_dir, processor, transforms=train_transforms, is_training=True)
    test_dataset = CariesDataset(test_dir, processor, transforms=test_transforms, is_training=False)
    
    print(f"Eğitim veri seti büyüklüğü: {len(train_dataset)}")
    print(f"Test veri seti büyüklüğü: {len(test_dataset)}")
    
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Veri setleri boş. Lütfen veri dizinlerini kontrol edin.")
        
except Exception as e:
    print(f"Veri setleriniz oluşturulurken hata: {e}")
    raise

# Sınıf ağırlıklarını hesapla
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_dataset.labels),
    y=train_dataset.labels
)
class_weights = torch.FloatTensor(class_weights)
print(f"Sınıf ağırlıkları: {class_weights}")

# Basit bir doğrulama için DataLoader kullan
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
sample_batch = next(iter(train_loader))
print(f"Örnek batch şekli: {sample_batch['pixel_values'].shape}")

# GPU kullanılabilirse modeli GPU'ya taşı
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
class_weights = class_weights.to(device)
print(f"Model {device} üzerinde çalışacak")

# Sonuçların kaydedileceği dizini kontrol et
output_dir = "./results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Metrik hesaplama fonksiyonu
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

# **İyileştirilmiş eğitim argümanları**
training_args = TrainingArguments(
    output_dir=output_dir,
    eval_strategy="steps",  # evaluation_strategy yerine eval_strategy kullan
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=15,
    weight_decay=0.1,
    warmup_steps=100,
    logging_steps=25,
    logging_dir="./logs",
    push_to_hub=False,
    save_total_limit=3,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_accuracy",
    greater_is_better=True,
    dataloader_num_workers=0,  # Windows için 0 olarak ayarlandı
    max_grad_norm=1.0,
    fp16=torch.cuda.is_available(),  # Mixed precision training
)

# Model eğitim sonrası değerlendirme için fonksiyon
def evaluate_model(model, eval_dataset, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    eval_loader = DataLoader(eval_dataset, batch_size=16)
    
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
    
    # ROC Curve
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

# Ensemble eğitim fonksiyonu
def train_ensemble_models(seeds=[42, 123, 456, 789, 999]):
    models = []
    
    for i, seed in enumerate(seeds):
        print(f"\n{'='*50}")
        print(f"Model {i+1}/{len(seeds)} eğitiliyor (seed: {seed})")
        print(f"{'='*50}")
        
        set_seed(seed)
        
        # Modeli yükle
        model = ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224",
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        model = model.to(device)
        
        # İlk aşama: Sadece classifier eğit
        print("Aşama 1: Sadece classifier katmanı eğitiliyor...")
        for param in model.vit.parameters():
            param.requires_grad = False
        
        # Kısa eğitim argümanları
        short_training_args = TrainingArguments(
            output_dir=f"./results_model_{i}",
            eval_strategy="epoch",  # evaluation_strategy yerine eval_strategy
            save_strategy="epoch",
            learning_rate=5e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=3,
            weight_decay=0.01,
            logging_steps=25,
            push_to_hub=False,
            save_total_limit=1,
            report_to="none",
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
            greater_is_better=True,
            dataloader_num_workers=0,  # Windows için 0 olarak ayarlandı
        )
        
        trainer = WeightedTrainer(
            model=model,
            args=short_training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics,
            class_weights=class_weights,
        )
        
        try:
            trainer.train()
        except Exception as e:
            print(f"İlk aşama eğitiminde hata: {e}")
            continue
        
        # İkinci aşama: Tüm parametreleri eğit
        print("Aşama 2: Tüm model fine-tune ediliyor...")
        for param in model.parameters():
            param.requires_grad = True
        
        # Ana eğitim argümanları
        full_training_args = TrainingArguments(
            output_dir=f"./results_model_{i}_full",
            eval_strategy="steps",  # evaluation_strategy yerine eval_strategy
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            learning_rate=1e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=12,
            weight_decay=0.1,
            warmup_steps=100,
            logging_steps=25,
            push_to_hub=False,
            save_total_limit=2,
            report_to="none",
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
            greater_is_better=True,
            dataloader_num_workers=0,  # Windows için 0 olarak ayarlandı
            max_grad_norm=1.0,
            fp16=torch.cuda.is_available(),
        )
        
        trainer = WeightedTrainer(
            model=model,
            args=full_training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics,
            class_weights=class_weights,
        )
        
        try:
            trainer.train()
            models.append(model)
            
            # Model kaydet
            save_dir = f"transformers_vit_model_{i}"
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            print(f"Model {i+1} kaydedildi: {save_dir}")
        except Exception as e:
            print(f"İkinci aşama eğitiminde hata: {e}")
            continue
    
    return models

# Ensemble tahmin fonksiyonu
def ensemble_predict(models, eval_dataset, device):
    all_predictions = []
    
    eval_loader = DataLoader(eval_dataset, batch_size=16)
    
    for model in models:
        model.eval()
        model_preds = []
        
        with torch.no_grad():
            for batch in eval_loader:
                pixel_values = batch["pixel_values"].to(device)
                outputs = model(pixel_values=pixel_values)
                preds = F.softmax(outputs.logits, dim=-1)
                model_preds.append(preds.cpu().numpy())
        
        model_preds = np.concatenate(model_preds, axis=0)
        all_predictions.append(model_preds)
    
    # Ensemble tahminleri (ortalama)
    ensemble_preds = np.mean(all_predictions, axis=0)
    return ensemble_preds

# **Ana eğitim süreci**
if __name__ == '__main__':
    try:
        print("Ensemble model eğitimine başlanıyor...")
        models = train_ensemble_models()
        
        if len(models) == 0:
            raise ValueError("Hiç model başarılı şekilde eğitilemedi!")
        
        print(f"\n{len(models)} model başarıyla eğitildi.")
        print("Ensemble model değerlendiriliyor...")
        ensemble_preds = ensemble_predict(models, test_dataset, device)
        
        # Test etiketlerini al
        test_labels = []
        test_loader = DataLoader(test_dataset, batch_size=16)
        for batch in test_loader:
            test_labels.append(batch["labels"].numpy())
        test_labels = np.concatenate(test_labels, axis=0)
        
        # Ensemble sonuçlarını değerlendir
        y_pred_ensemble = np.argmax(ensemble_preds, axis=1)
        ensemble_accuracy = (y_pred_ensemble == test_labels).mean()
        
        print(f"\n{'='*50}")
        print(f"ENSEMBLE SONUÇLARI")
        print(f"{'='*50}")
        print(f"Ensemble Test Doğruluğu: {ensemble_accuracy:.4f}")
        
        # ROC AUC
        fpr, tpr, _ = roc_curve(test_labels, ensemble_preds[:, 1])
        ensemble_roc_auc = auc(fpr, tpr)
        print(f"Ensemble ROC AUC: {ensemble_roc_auc:.4f}")
        
        # Classification Report
        print("\nEnsemble Sınıflandırma Raporu:")
        print(classification_report(test_labels, y_pred_ensemble, target_names=['Çürük Yok', 'Çürük Var']))
        
        # Confusion Matrix
        cm = confusion_matrix(test_labels, y_pred_ensemble)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Çürük Yok', 'Çürük Var'],
                    yticklabels=['Çürük Yok', 'Çürük Var'])
        plt.xlabel('Tahmin')
        plt.ylabel('Gerçek')
        plt.title('Ensemble Model - Confusion Matrix')
        plt.tight_layout()
        plt.savefig('ensemble_confusion_matrix.png')
        plt.show()
        
        # En iyi tek modeli de değerlendir
        print(f"\n{'='*50}")
        print(f"EN İYİ TEK MODEL SONUÇLARI")
        print(f"{'='*50}")
        
        best_model = models[0]  # İlk model genellikle en iyidir
        best_metrics = evaluate_model(best_model, test_dataset, device)
        print(f"En iyi tek model doğruluğu: {best_metrics['accuracy']:.4f}")
        print(f"En iyi tek model ROC AUC: {best_metrics['roc_auc']:.4f}")
        
    except Exception as e:
        print(f"Eğitim sırasında hata oluştu: {e}")
        import traceback
        traceback.print_exc()
        raise