import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Modeli yükle
model_path = "model_epoch_08.h5"
model = load_model(model_path)

# Kamera aç
cap = cv2.VideoCapture(0)

# 📌 Tahminleri kaydetmek için liste
predictions_list = []
first_detection = False  # İlk tahmini kontrol et
label = ""  # Boş başlat

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Görüntüyü modele uygun hale getir
    img_size = (224, 224)
    resized_frame = cv2.resize(frame, img_size)
    img_array = img_to_array(resized_frame) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # İlk tahmin yapılmamışsa, bir kaç kare bekleyip tahmin yapmaya başla
    if not first_detection:
        for _ in range(5):  # 5 kare sonra tahmine başla
            cap.read()
        first_detection = True  # Artık tahmin yapmaya başlasın

    # Model ile tahmin yap
    prediction = model.predict(img_array)[0][0]
    predictions_list.append(prediction)  # 📌 Tahminleri listeye kaydet
    print(f"Model Raw Prediction: {prediction}")  # 📌 Ham tahmini yazdır

    # ✅ Daha esnek eşik değeri kullan (denemek için farklı değerler gir)
    if prediction > 0.68:  # Daha yüksek eşik belirleyelim
        label = "Caries"
    else:
        label = "No Caries"

    # Tahmini ekrana yazdır
    cv2.putText(frame, f"Prediction: {label}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Kameradan alınan görüntüyü göster
    cv2.imshow("Live Prediction", frame)

    # 'q' tuşuna basıldığında çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()

# 📊 Model tahminlerini analiz et
plt.hist(predictions_list, bins=50, color='blue', alpha=0.7)
plt.title("Model Prediction Distribution")
plt.xlabel("Prediction Values")
plt.ylabel("Frequency")
plt.show()

model = Sequential([
    Input(shape=(224, 224, 3)),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    Flatten(),
    Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])