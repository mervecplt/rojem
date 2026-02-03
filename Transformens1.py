import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from scipy.special import softmax

# **Test veri yolunu belirleyin**
test_dir = "C:/Users/vatan/Desktop/dis1/test"

# **Görüntü işleyici (Image Processor)**
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# **Dataset Class (test verisi için)**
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
        
        return {"pixel_values": image, "labels": torch.tensor(label)}

# ✅ **Test veri setini oluştur**
test_dataset = CariesDataset(test_dir, processor)

# ✅ **Modeli tekrar yükleyin**
model = ViTForImageClassification.from_pretrained("transformers_vit_model")
model.eval()  # Modeli değerlendirme moduna al

# ✅ **Trainer nesnesini oluşturun**
training_args = TrainingArguments(
    output_dir="./results",
    per_device_eval_batch_size=8
)

trainer = Trainer(
    model=model,
    args=training_args
)

# ✅ **Test verisi ile tahmin yap**
predictions = trainer.predict(test_dataset)  # 🔹 test_dataset artık tanımlı
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = np.array([data["labels"].item() for data in test_dataset])

# **Confusion Matrix**
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Caries", "Caries"],
            yticklabels=["No Caries", "Caries"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# **Detaylı Rapor**
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=["Caries", "No Caries"]))

# **AUC - ROC Eğrisi**
y_prob = softmax(predictions.predictions, axis=1)[:, 1]  # Caries sınıfının olasılığı
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic")
plt.legend(loc="lower right")
plt.show()
