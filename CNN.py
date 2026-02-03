import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# ✅ Önceden eğitilmiş bir CNN modeli yükle (sadece özellik çıkarmak için)
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
feature_extractor = Model(inputs=base_model.input, outputs=base_model.output)

# ✅ Özellikleri çıkarmak için fonksiyon
def extract_features(directory):
    features = []
    labels = []
    
    for label, class_name in enumerate(["caries", "no_caries"]):  # Çürük ve çürüksüz klasörleri
        class_dir = os.path.join(directory, class_name)
        
        for file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, file)
            img = load_img(img_path, target_size=(224, 224))  # Görüntüyü 224x224 boyutuna getir
            img_array = img_to_array(img) / 255.0  # Normalize et
            img_array = np.expand_dims(img_array, axis=0)  # Batch boyutuna çevir
            
            feature = feature_extractor.predict(img_array)  # CNN'den özellik çıkar
            features.append(feature.flatten())  # Özellikleri vektör olarak kaydet
            labels.append(label)  # Çürük (1) veya çürüksüz (0)
    
    return np.array(features), np.array(labels)

# ✅ Eğitim ve test veri setlerinden özellik çıkar ve kaydet
train_features, train_labels = extract_features("C:/Users/vatan/Desktop/dis1/training")
test_features, test_labels = extract_features("C:/Users/vatan/Desktop/dis1/test")

# ✅ Özellikleri dosyaya kaydet
np.save("train_features.npy", train_features)
np.save("train_labels.npy", train_labels)
np.save("test_features.npy", test_features)
np.save("test_labels.npy", test_labels)

print("📌 Özellikler başarıyla çıkarıldı ve kaydedildi!")
