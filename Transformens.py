
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import torch
from PIL import Image     
from torch.utils.data import Dataset
from transformers import ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments

# Veri yolları
train_dir = 'C:/Users/vatan/Desktop/dis1/training'
test_dir = 'C:/Users/vatan/Desktop/dis1/test'

# Veri dağılımını görselleştir
train_caries_count = len(os.listdir(os.path.join(train_dir, 'caries')))
train_no_caries_count = len(os.listdir(os.path.join(train_dir, 'no_caries')))
test_caries_count = len(os.listdir(os.path.join(test_dir, 'caries')))
test_no_caries_count = len(os.listdir(os.path.join(test_dir, 'no_caries')))

plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[train_caries_count, train_no_caries_count])
plt.title('Class Distribution in Train Data')
plt.ylabel('Number of Images')
plt.ylim(0, 700) 
plt.show()

plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[test_caries_count, test_no_caries_count])
plt.title('Class Distribution in Test Data')
plt.ylabel('Number of Images')
plt.ylim(0, 100) 
plt.show()

# Transformers için görüntü ön işleyici
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# **Dataset Class**
class CariesDataset(Dataset):
    def __init__(self, directory, processor):
        self.directory = directory
        self.processor = processor
        self.image_paths = []
        self.labels = []
        
        for label, class_name in enumerate(["caries", "no_caries"]):
            class_dir = os.path.join(directory, class_name)
            for filename in os.listdir(class_dir):
                self.image_paths.append(os.path.join(class_dir, filename))
                self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert("RGB")
        image = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        
        return {"pixel_values": image, "labels": torch.tensor(label, dtype=torch.long)}

# Veri setlerini oluştur
train_dataset = CariesDataset(train_dir, processor)
test_dataset = CariesDataset(test_dir, processor)

# Modeli yükle
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=2,
    ignore_mismatched_sizes=True
)

# Modeli eğitime hazır hale getir
model.train()

# **Eğitim argümanları**
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir="./logs",
    push_to_hub=False,
    save_total_limit=2,
    report_to="none"
)

# **Trainer API ile modeli eğitme**
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

trainer.train()

# Modeli kaydet
model.save_pretrained("transformers_vit_model")
print("Model başarıyla kaydedildi: transformers_vit_model")
