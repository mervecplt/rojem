from transformers import AutoModelForImageClassification
import torch
from PIL import Image
from torchvision import transforms

# Modeli yükle
model_path = './transformers_vit_model'
model = AutoModelForImageClassification.from_pretrained(model_path)
model.eval()

# Görseli yükle
image_path = 'C:\Users\vatan\Desktop\dis1\test\no_caries\0004_jpg.rf.6434bfce7667ea786e5f251dc0d8b8b1_segment_8.png'  # Buraya görselin tam yolunu yaz
image = Image.open(image_path).convert("RGB")

# Görseli işle (ViT için uygun hale getir)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
image_tensor = transform(image).unsqueeze(0)

# Tahmin yap
with torch.no_grad():
    outputs = model(image_tensor)
    predicted_class = torch.argmax(outputs.logits, dim=-1).item()

# Sınıf adını yazdır (varsa)
if hasattr(model.config, "id2label"):
    print(f"Tahmin edilen sınıf: {model.config.id2label[predicted_class]}")
else:
    print(f"Tahmin edilen sınıf index'i: {predicted_class}")
