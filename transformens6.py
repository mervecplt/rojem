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
from sklearn.model_selection import StratifiedKFold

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
    # ViT-Base yerine daha büyük bir model kullanın - ViT-Large
    processor = ViTImageProcessor.from_pretrained("google/vit-large-patch16-224-in21k")
except Exception as e:
    print(f"ViT-Large için model ön işleyicisi yüklenirken hata: {e}")
    # Yedek olarak ViT-Base'e geri dön
    try:
        processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
        print("ViT-Base model ön işleyicisi başarıyla yüklendi")
    except Exception as e2:
        print(f"Model ön işleyicisi yüklenirken hata: {e2}")
        raise

# GELİŞTİRİLMİŞ veri artırma (Daha güçlü, daha çeşitli dönüşümler)
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),  # Rotasyon derecesi artırıldı
    transforms.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),  # Daha agresif kırpma
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),  # Renk varyasyonları artırıldı
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # Afin dönüşümleri eklendi
    transforms.RandomAutocontrast(p=0.2),  # Otomatik kontrast ayarı eklendi
    transforms.RandomEqualize(p=0.1),  # Eşitleme eklendi
])

# Görüntüleri normalize etme fonksiyonu - performansı artırabilir
normalize_transform = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],  # ImageNet normalizasyon değerleri
    std=[0.229, 0.224, 0.225]
)

# **Geliştirilmiş Dataset Class - Daha güçlü hata işleme ve veri doğrulama**
class CariesDataset(Dataset):
    def __init__(self, directory, processor, is_training=False):
        self.directory = directory
        self.processor = processor
        self.is_training = is_training
        self.image_paths = []
        self.labels = []
        self.valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        
        # Sınıf adlarını tespit et (dizin adlarına göre)
        self.class_names = [d for d in os.listdir(directory) 
                           if os.path.isdir(os.path.join(directory, d))]
        
        if not self.class_names:
            raise ValueError(f"'{directory}' içinde sınıf dizinleri bulunamadı.")
            
        print(f"Tespit edilen sınıflar: {self.class_names}")
        
        # Her sınıf için görüntüleri topla
        for label, class_name in enumerate(sorted(self.class_names)):  # Alfabetik sıralama için sorted eklendi
            class_dir = os.path.join(directory, class_name)
            files = os.listdir(class_dir)
            
            # Sadece geçerli görüntü dosyalarını dahil et
            valid_files = [f for f in files if os.path.splitext(f.lower())[1] in self.valid_extensions]
            
            if not valid_files:
                print(f"Uyarı: '{class_name}' sınıfında geçerli görüntü dosyası bulunamadı.")
                continue
                
            for filename in valid_files:
                file_path = os.path.join(class_dir, filename)
                self.image_paths.append(file_path)
                self.labels.append(label)
        
        # Her sınıftan kaç örnek var?
        class_counts = {}
        for label in self.labels:
            class_name = self.class_names[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
        print(f"Dataset sınıf dağılımı: {class_counts}")
        
        if not self.image_paths:
            raise ValueError(f"'{directory}' içinde geçerli görüntü dosyası bulunamadı.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Görüntüyü yükle ve RGB formatına dönüştür
            image = Image.open(img_path).convert("RGB")
            
            # Eğitim verilerine veri artırma uygula
            if self.is_training:
                image = train_transforms(image)
            
            # ViT için görüntüyü işle
            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            
            # Manuel normalizasyon uygula (ViT işlemcisi uygulamazsa)
            if self.is_training and random.random() < 0.5:  # Eğitim sırasında rastgele uygula
                processed_image = normalize_transform(processed_image)
                
            return {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}
            
        except Exception as e:
            print(f"Görüntü işlenirken hata oluştu {img_path}: {e}")
            # Hata durumunda alternatif bir görüntüyü döndür
            # Veri setinde en az 5 görüntü olduğundan emin ol
            alt_idx = (idx + 1) % len(self)
            print(f"Alternatif görüntü kullanılıyor: {alt_idx}")
            return self.__getitem__(alt_idx)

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

# Modeli yükle - Daha güçlü bir model kullanın
try:
    model = ViTForImageClassification.from_pretrained(
        "google/vit-large-patch16-224-in21k",  # ViT-Base yerine ViT-Large kullanımı
        num_labels=2,
        ignore_mismatched_sizes=True
    )
except Exception as e:
    print(f"ViT-Large model yüklenirken hata: {e}")
    # Yedek olarak ViT-Base'e geri dön
    try:
        model = ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        print("ViT-Base model başarıyla yüklendi")
    except Exception as e2:
        print(f"Model yüklenirken hata: {e2}")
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

# Geliştirilmiş kayıp fonksiyonu - Focal Loss bileşeni ekleyin
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Sınıf ağırlıklarını kullanarak geliştirilmiş kayıp fonksiyonu tanımla
class EnhancedLossTrainer(Trainer):
    def __init__(self, class_weights=None, gamma=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.args.device) if class_weights is not None else None
        self.gamma = gamma
        
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Focal Loss kullan
        if self.class_weights is not None:
            focal_loss = FocalLoss(alpha=self.class_weights, gamma=self.gamma)
            loss = focal_loss(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        else:
            focal_loss = FocalLoss(gamma=self.gamma)
            loss = focal_loss(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        return (loss, outputs) if return_outputs else loss

# **Geliştirilmiş Eğitim argümanları**
training_args = TrainingArguments(
    output_dir=output_dir,
    evaluation_strategy="steps",  # Her adımda değerlendirme yap
    eval_steps=100,  # Her 100 adımda bir değerlendir
    save_strategy="steps",
    save_steps=100,
    learning_rate=5e-6,  # Daha düşük öğrenme oranı
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=15,  # Daha fazla epoch
    weight_decay=0.02,  # Daha güçlü regularizasyon 
    logging_dir="./logs",
    logging_steps=50,  # Daha sık loglama
    push_to_hub=False,
    save_total_limit=3,
    report_to="none",
    load_best_model_at_end=True,  # En iyi modeli yükle
    metric_for_best_model="eval_loss",  # En iyi modeli seçme kriteri
    greater_is_better=False,  # Loss için False
    fp16=torch.cuda.is_available(),  # FP16 kullanımı (eğer GPU destekliyorsa)
    warmup_ratio=0.2,  # Daha uzun ısınma aşaması
    gradient_accumulation_steps=2,  # Gradyan biriktirme
    dataloader_num_workers=4,  # Çoklu iş parçacığı
    lr_scheduler_type="cosine",  # Kosinüs LR azaltma
)

# Model eğitim sonrası değerlendirme için geliştirilmiş fonksiyon
def evaluate_model(model, eval_dataset, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    eval_loader = DataLoader(eval_dataset, batch_size=16, num_workers=4)
    
    with torch.no_grad():
        for batch in eval_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Model başarı metriklerini hesapla ve görselleştir
    y_pred = all_preds
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Çürük Yok', 'Çürük Var'],
                yticklabels=['Çürük Yok', 'Çürük Var'])
    plt.xlabel('Tahmin')
    plt.ylabel('Gerçek')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()
    
    # Classification Report
    print("\nSınıflandırma Raporu:")
    report = classification_report(all_labels, y_pred, target_names=['Çürük Yok', 'Çürük Var'])
    print(report)
    
    # ROC Curve (binary classification için)
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300)
    plt.show()
    
    # Precision-Recall Eğrisi (özellikle dengesiz veri için önemli)
    precision, recall, _ = precision_recall_curve(all_labels, all_probs[:, 1])
    average_precision = average_precision_score(all_labels, all_probs[:, 1])
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=2, 
             label=f'Precision-Recall curve (AP = {average_precision:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('precision_recall_curve.png', dpi=300)
    plt.show()
    
    # Sınıflandırma raporunu dosyaya kaydet
    with open('classification_report.txt', 'w') as f:
        f.write(report)
    
    # Önemli metrikleri kaydet
    metrics = {
        "accuracy": (y_pred == all_labels).mean(),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "confusion_matrix": cm.tolist()
    }
    
    return metrics

# K-fold Cross-validation uygula
def k_fold_cross_validation(model_fn, processor, train_dir, k=5):
    # Tüm verileri topla
    dataset = CariesDataset(train_dir, processor, is_training=True)
    
    # Verileri karıştır ve k parçaya böl
    all_indices = list(range(len(dataset)))
    all_labels = [dataset[i]["labels"].item() for i in range(len(dataset))]
    
    # Stratified K-Fold kullanarak sınıf dengesini koru
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(all_indices, all_labels)):
        print(f"\n{'='*50}\nFold {fold+1}/{k} başlatılıyor\n{'='*50}")
        
        # Model oluştur
        model = model_fn()
        
        # Train ve validation alt kümelerini oluştur
        train_subsampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_subsampler = torch.utils.data.SubsetRandomSampler(val_idx)
        
        train_loader = DataLoader(dataset, batch_size=8, sampler=train_subsampler, num_workers=4)
        val_loader = DataLoader(dataset, batch_size=16, sampler=val_subsampler, num_workers=4)
        
        # Eğitim için veri setlerini hazırla
        train_subset = torch.utils.data.Subset(dataset, train_idx)
        val_subset = torch.utils.data.Subset(dataset, val_idx)
        
        # Eğitim argümanları
        fold_output_dir = f"{output_dir}/fold_{fold+1}"
        if not os.path.exists(fold_output_dir):
            os.makedirs(fold_output_dir)
            
        fold_args = TrainingArguments(
            output_dir=fold_output_dir,
            evaluation_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            learning_rate=5e-6,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            num_train_epochs=10,  # Her fold için daha az epoch
            weight_decay=0.02,
            logging_dir=f"./logs/fold_{fold+1}",
            push_to_hub=False,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=torch.cuda.is_available(),
            warmup_ratio=0.1,
            gradient_accumulation_steps=2,
            report_to="none",
        )
        
        # Trainer oluştur
        trainer = EnhancedLossTrainer(
            class_weights=class_weights_tensor,
            gamma=2.0,  # Focal Loss gamma parametresi
            model=model,
            args=fold_args,
            train_dataset=train_subset,
            eval_dataset=val_subset,
        )
        
        # Eğit
        trainer.train()
        
        # Değerlendir
        metrics = evaluate_model(model, val_subset, device)
        
        print(f"Fold {fold+1} sonuçları:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        print(f"  Average Precision: {metrics['average_precision']:.4f}")
        
        fold_results.append(metrics)
        
        # En iyi modeli kaydet
        if fold == 0 or metrics['roc_auc'] > max(r['roc_auc'] for r in fold_results[:-1]):
            print(f"Fold {fold+1} en iyi fold olarak kaydediliyor...")
            best_model_dir = f"{output_dir}/best_fold"
            if not os.path.exists(best_model_dir):
                os.makedirs(best_model_dir)
            model.save_pretrained(best_model_dir)
            processor.save_pretrained(best_model_dir)
    
    # Tüm fold sonuçlarını göster
    print("\nTüm fold sonuçları:")
    avg_acc = np.mean([r['accuracy'] for r in fold_results])
    avg_roc = np.mean([r['roc_auc'] for r in fold_results])
    avg_prec = np.mean([r['average_precision'] for r in fold_results])
    
    print(f"Ortalama Accuracy: {avg_acc:.4f}")
    print(f"Ortalama ROC AUC: {avg_roc:.4f}")
    print(f"Ortalama Average Precision: {avg_prec:.4f}")
    
    return fold_results

# **Öğrenme Oranı Bulma - Optimal öğrenme oranını belirlemek için**
def find_learning_rate(model, train_dataset, device, start_lr=1e-7, end_lr=1e-3, num_steps=100):
    # Modeli eğitim moduna getir
    model.train()
    
    # Optimize edici
    optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr)
    
    # Öğrenme oranı zamanlayıcı
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 
                                                         gamma=np.exp(np.log(end_lr/start_lr)/num_steps))
    
    # Veri yükleyici
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    # Kayıp fonksiyonu
    loss_fn = FocalLoss(alpha=class_weights_tensor.to(device), gamma=2.0)
    
    # Sonuçları takip etmek için listeler
    learning_rates = []
    losses = []
    
    print("Öğrenme oranı taraması başlatılıyor...")
    
    # Her batch için
    for i, batch in enumerate(train_loader):
        if i >= num_steps:
            break
            
        # Batch'i device'a taşı
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        
        # Gradyanları sıfırla
        optimizer.zero_grad()
        
        # İleri geçiş
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits
        
        # Kaybı hesapla
        loss = loss_fn(logits, labels)
        
        # Geriye yayılım
        loss.backward()
        
        # Gradyanları kırp (patlayan gradyanları önlemek için)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        # Öğrenme oranını ve kaybı kaydet
        current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)
        losses.append(loss.item())
        
        # Parametreleri güncelle
        optimizer.step()
        
        # Öğrenme oranını güncelle
        lr_scheduler.step()
        
        print(f"Adım {i+1}/{num_steps}: LR = {current_lr:.7f}, Loss = {loss.item():.4f}")
    
    # Sonuçları görselleştir
    plt.figure(figsize=(10, 6))
    plt.semilogx(learning_rates, losses)
    plt.xlabel('Learning Rate')
    plt.ylabel('Loss')
    plt.title('Learning Rate vs Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('learning_rate_finder.png', dpi=300)
    plt.show()
 
 # Modeli yeniden oluşturan fonksiyon (k-fold için gerekli)
def build_model():
    try:
        return ViTForImageClassification.from_pretrained(
            "google/vit-large-patch16-224-in21k",
            num_labels=2,
            ignore_mismatched_sizes=True
        ).to(device)
    except:
        return ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            num_labels=2,
            ignore_mismatched_sizes=True
        ).to(device)

# EnhancedLossTrainer içinde compute_loss'u Trainer API'ye uygun hale getir
class EnhancedLossTrainer(Trainer):
    def __init__(self, class_weights=None, gamma=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.args.device) if class_weights is not None else None
        self.gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is not None:
            focal_loss = FocalLoss(alpha=self.class_weights, gamma=self.gamma)
            loss = focal_loss(logits.view(-1, model.config.num_labels), labels.view(-1))
        else:
            focal_loss = FocalLoss(gamma=self.gamma)
            loss = focal_loss(logits.view(-1, model.config.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss

# K-Fold eğitimini başlat
fold_results = k_fold_cross_validation(
    model_fn=build_model,
    processor=processor,
    train_dir=train_dir,
    k=5
)

# En iyi modeli yükle ve test verisi üzerinde değerlendir
best_model_dir = f"{output_dir}/best_fold"
best_model = ViTForImageClassification.from_pretrained(best_model_dir).to(device)
best_processor = ViTImageProcessor.from_pretrained(best_model_dir)

# Test verisini yeniden oluştur (işlemcinin tutarlılığı için)
test_dataset = CariesDataset(test_dir, best_processor, is_training=False)

# Değerlendirme
test_metrics = evaluate_model(best_model, test_dataset, device)

print("\nTest Seti Sonuçları:")
print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
print(f"  ROC AUC: {test_metrics['roc_auc']:.4f}")
print(f"  Average Precision: {test_metrics['average_precision']:.4f}")
