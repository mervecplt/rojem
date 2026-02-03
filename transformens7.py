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

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_seed()

train_dir = 'C:/Users/vatan/Desktop/dis1/training'
test_dir = 'C:/Users/vatan/Desktop/dis1/test'

if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    raise FileNotFoundError("Belirtilen veri dizinleri bulunamadı. Lütfen dizin yollarını kontrol edin.")

train_caries_dir = os.path.join(train_dir, 'caries')
train_no_caries_dir = os.path.join(train_dir, 'no_caries')
test_caries_dir = os.path.join(test_dir, 'caries')
test_no_caries_dir = os.path.join(test_dir, 'no_caries')

for dir_path in [train_caries_dir, train_no_caries_dir, test_caries_dir, test_no_caries_dir]:
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"{dir_path} dizini bulunamadı.")

train_caries_count = len(os.listdir(train_caries_dir))
train_no_caries_count = len(os.listdir(train_no_caries_dir))
test_caries_count = len(os.listdir(test_caries_dir))
test_no_caries_count = len(os.listdir(test_no_caries_dir))

print(f"Eğitim seti dağılımı - Çürük: {train_caries_count}, Çürük Olmayan: {train_no_caries_count}")
print(f"Test seti dağılımı - Çürük: {test_caries_count}, Çürük Olmayan: {test_no_caries_count}")

train_counts = np.array([train_no_caries_count, train_caries_count])
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(np.array([0, 1])),
    y=np.array([0] * train_no_caries_count + [1] * train_caries_count)
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
print(f"Hesaplanan sınıf ağırlıkları: {class_weights}")

try:
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    print("ViT-Base model ön işleyicisi başarıyla yüklendi")
except Exception as e:
    print(f"Model ön işleyicisi yüklenirken hata: {e}")
    raise

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
])

normalize_transform = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

class CariesDataset(Dataset):
    def __init__(self, directory, processor, is_training=False):
        self.directory = directory
        self.processor = processor
        self.is_training = is_training
        self.image_paths = []
        self.labels = []
        self.valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        self.cache = {}

        self.class_names = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]

        if not self.class_names:
            raise ValueError(f"'{directory}' içinde sınıf dizinleri bulunamadı.")

        print(f"Tespit edilen sınıflar: {self.class_names}")

        for label, class_name in enumerate(sorted(self.class_names)):
            class_dir = os.path.join(directory, class_name)
            files = os.listdir(class_dir)
            valid_files = [f for f in files if os.path.splitext(f.lower())[1] in self.valid_extensions]

            if not valid_files:
                print(f"Uyarı: '{class_name}' sınıfında geçerli görüntü dosyası bulunamadı.")
                continue

            for filename in valid_files:
                file_path = os.path.join(class_dir, filename)
                self.image_paths.append(file_path)
                self.labels.append(label)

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

        if img_path in self.cache:
            return self.cache[img_path]

        try:
            image = Image.open(img_path).convert("RGB")

            if self.is_training:
                image = train_transforms(image)
            else:
                image = transforms.Resize((224, 224))(image)

            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

            if self.is_training and random.random() < 0.5:
                processed_image = normalize_transform(processed_image)

            result = {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}

            if not self.is_training:
                self.cache[img_path] = result

            return result

        except Exception as e:
            print(f"Görüntü işlenirken hata oluştu {img_path}: {e}")
            alt_idx = (idx + 1) % len(self)
            return self.__getitem__(alt_idx)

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

try:
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        num_labels=2,
        ignore_mismatched_sizes=True
    )
    print("ViT-Base model başarıyla yüklendi")
except Exception as e:
    print(f"Model yüklenirken hata: {e}")
    raise

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Model {device} üzerinde çalışacak")

model.train()

output_dir = "./results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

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
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum() if self.reduction == 'sum' else focal_loss

class EnhancedLossTrainer(Trainer):
    def __init__(self, class_weights=None, gamma=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.args.device) if class_weights is not None else None
        self.gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        focal_loss = FocalLoss(alpha=self.class_weights, gamma=self.gamma)
        loss = focal_loss(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def evaluate_model(model, eval_dataset, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    eval_loader = DataLoader(eval_dataset, batch_size=32, num_workers=4)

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

    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    metrics = {
        "accuracy": (all_preds == all_labels).mean(),
        "roc_auc": auc(*roc_curve(all_labels, all_probs[:, 1])[:2]),
        "average_precision": average_precision_score(all_labels, all_probs[:, 1]),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist()
    }

    print("\nSınıflandırma Raporu:")
    print(classification_report(all_labels, all_preds, target_names=['Çürük Yok', 'Çürük Var']))
    return metrics

def train_single_model(model, train_dataset, test_dataset, device):
    print("\n" + "="*50)
    print("Tek model eğitimi başlatılıyor")
    print("="*50)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        learning_rate=1e-4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=5,
        weight_decay=0.01,
        logging_dir="./logs",
        push_to_hub=False,
        save_total_limit=2,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        warmup_ratio=0.1,
        gradient_accumulation_steps=1,
        dataloader_num_workers=4,
        lr_scheduler_type="linear",
    )

    val_size = int(0.2 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    trainer = EnhancedLossTrainer(
        class_weights=class_weights_tensor,
        gamma=2.0,
        model=model,
        args=training_args,
        train_dataset=train_subset,
        eval_dataset=val_subset,
    )

    trainer.train()
    val_metrics = evaluate_model(model, val_subset, device)
    test_metrics = evaluate_model(model, test_dataset, device)

    print("Eğitim tamamlandı!")
    print(f"Doğrulama Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")

    model.save_pretrained(os.path.join(output_dir, "best_model"))
    processor.save_pretrained(os.path.join(output_dir, "best_model"))

    return model, val_metrics, test_metrics

def main():
    best_model, val_metrics, test_metrics = train_single_model(model, train_dataset, test_dataset, device)
    print("\nDoğrulama Accuracy:", val_metrics['accuracy'])
    print("Test Accuracy:", test_metrics['accuracy'])

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
