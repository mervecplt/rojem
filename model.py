
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import torch
from PIL import Image     
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments
import random
import torch.nn.functional as F

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

train_dir = 'C:/Users/vatan/Desktop/dis1/training'
test_dir = 'C:/Users/vatan/Desktop/dis1/test'

if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    raise FileNotFoundError("Belirtilen veri dizinleri bulunamadı.")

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

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

class CariesDataset(Dataset):
    def __init__(self, directory, processor):
        self.directory = directory
        self.processor = processor
        self.image_paths = []
        self.labels = []
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0))
        ])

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
            image = self.augment(image)
            processed_image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return {"pixel_values": processed_image, "labels": torch.tensor(label, dtype=torch.long)}
        except Exception:
            return self.__getitem__(random.randint(0, len(self) - 1))

train_dataset = CariesDataset(train_dir, processor)
test_dataset = CariesDataset(test_dir, processor)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
sample_batch = next(iter(train_loader))
print(f"Örnek batch şekli: {sample_batch['pixel_values'].shape}")

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=2,
    ignore_mismatched_sizes=True
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)

training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir="./logs",
    push_to_hub=False,
    save_total_limit=2,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    lr_scheduler_type="cosine",
    warmup_ratio=0.1
)

def compute_metrics(pred):
    logits, labels = pred
    preds = np.argmax(logits, axis=1)
    acc = (preds == labels).mean()
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)


# Modeli eğit
print("Model eğitiliyor...")
trainer.train()

# Modeli değerlendir
print("Model değerlendiriliyor...")
metrics = trainer.evaluate()
print(f"Test Doğruluğu: {metrics['eval_accuracy']:.4f}")
