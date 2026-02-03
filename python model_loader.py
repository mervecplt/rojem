from transformers import AutoModelForImageClassification, AutoFeatureExtractor
import torch
from PIL import Image
from torchvision import transforms

# Model ve Feature Extractor'ı yükleyin
model_path = './transformers_vit_model'  # Eğitilmiş modelin yolu
model = AutoModelForImageClassification.from_pretrained(model_path)
extractor = AutoFeatureExtractor.from_pretrained(model_path)

# Resmi yükleyin
image_path = 'path_to_your_image.jpg'  # Test etmek istediğiniz görselin yolu
image = Image.open(image_path).convert("RGB")  # Renkli olmasına dikkat et

# Görseli FeatureExtractor ile modele uygun biçimde hazırlayın
inputs = extractor(images=image, return_tensors="pt")

# Model ile tahmin yapın
model.eval()
with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1)

# Tahminin sonucu
print(f'Tahmin edilen sınıf: {predictions.item()}')
