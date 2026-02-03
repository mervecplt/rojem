import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam



# Veri yolları
train_dir = 'C:/Users/vatan/Desktop/dis1/training'
test_dir = 'C:/Users/vatan/Desktop/dis1/test'

# Count the number of images in each class
train_caries_count = len(os.listdir(os.path.join(train_dir, 'caries')))
train_no_caries_count = len(os.listdir(os.path.join(train_dir, 'no_caries')))
test_caries_count = len(os.listdir(os.path.join(test_dir, 'caries')))
test_no_caries_count = len(os.listdir(os.path.join(test_dir, 'no_caries')))

# Create a bar plot to visualize class distribution
plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[train_caries_count, train_no_caries_count])
plt.title('Class Distribution in Train Data')
plt.ylabel('Number of Images')
plt.ylim(0, 700) 

# Add data labels to the bars
for i, count in enumerate([train_caries_count, train_no_caries_count]):
    plt.text(i, count, str(count), ha='center', va='bottom', fontsize=12)

plt.show()

# Create a bar plot to visualize class distribution
plt.figure(figsize=(4, 3))
sns.barplot(x=['Caries', 'No Caries'], y=[test_caries_count, test_no_caries_count])
plt.title('Class Distribution in Test Data')
plt.ylabel('Number of Images')
plt.ylim(0, 100) 

# Add data labels to the bars
for i, count in enumerate([test_caries_count, test_no_caries_count]):
    plt.text(i, count, str(count), ha='center', va='bottom', fontsize=12)

plt.show()

# Define the target image size
target_size = (224, 224)

#Load caries images as a NumPy array
caries_image_paths = [os.path.join(train_dir, 'caries', filename) for filename in os.listdir(os.path.join(train_dir, 'caries'))]
caries_images = []
for img_path in caries_image_paths:
    img = load_img(img_path, target_size=target_size)
    img_array = img_to_array(img)
    caries_images.append(img_array)  # Listeye ekleme işlemi burada kalmalı

caries_images = np.array(caries_images)  # Döngüden sonra NumPy dizisine çeviriyoruz

# Load no caries images as a NumPy array
no_caries_image_paths = [os.path.join(train_dir, 'no_caries', filename) for filename in os.listdir(os.path.join(train_dir, 'no_caries'))]
no_caries_images = []  # Önce liste olarak başlatıyoruz

for img_path in no_caries_image_paths:
    img = load_img(img_path, target_size=target_size)
    img_array = img_to_array(img)
    no_caries_images.append(img_array)  # NumPy dizisine çevirmiyoruz, önce liste olarak ekliyoruz

no_caries_images = np.array(no_caries_images)  # Döngü bitince NumPy dizisine çeviriyoruz



# Plot histograms of pixel intensities
plt.figure(figsize=(10, 6))
plt.hist(caries_images.flatten(), bins=50, color='blue', alpha=0.5, label='Caries')
plt.hist(no_caries_images.flatten(), bins=50, color='orange', alpha=0.5, label='No Caries')
plt.legend()
plt.show()

def display_samples(class_name, directory):
    plt.figure(figsize=(12, 6))
    for i in range(4):
        image_path = os.path.join(directory, class_name, os.listdir(os.path.join(directory, class_name))[i])
        img = Image.open(image_path)
        plt.subplot(1, 4, i + 1)
        plt.imshow(img)
        plt.title(class_name)
        plt.axis('off')
    plt.show()

display_samples('caries', train_dir)
display_samples('no_caries', train_dir)

# Data augmentation (Sadece Train için)
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.15  # ✅ Validation seti ekledik (Train'in %15'ini validation olarak kullan)
)



test_datagen = ImageDataGenerator(rescale=1.0/255)  # Test için augmentation YOK

# Eğitim verisi (Train)
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='training'  # ✅ Eğitim verisini kullan
)

# Validation verisi
validation_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'  # ✅ Validation verisini kullan
)

# Test verisi
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)


def display_augmented_images(class_name, directory, generator):
    plt.figure(figsize=(12, 6))
    for i in range(4):
        original_image_path = os.path.join(directory, class_name, os.listdir(os.path.join(directory, class_name))[i])
        original_img = Image.open(original_image_path)
        
        # Convert PIL Image to NumPy array
        original_array = np.array(original_img)
        
        # Apply random transformation to the NumPy array
        augmented_array = generator.random_transform(original_array)
        
        augmented_img = Image.fromarray(augmented_array)
        plt.subplot(2, 4, i + 1)
        plt.imshow(original_img)
        plt.title(f'Original {class_name}')
        plt.axis('off')
        
        plt.subplot(2, 4, i + 5)
        plt.imshow(augmented_img)
        plt.title(f'Augmented {class_name}')
        plt.axis('off')
    
    plt.show()

# Display augmented images for 'caries' class
display_augmented_images('caries', train_dir, train_datagen)

# Display augmented images for 'no_caries' class
display_augmented_images('no_caries', train_dir, train_datagen)


# VGG19 modelini yükle (pretrained, include_top=False çünkü kendi sınıflandırıcımızı ekleyeceğiz)
base_model = VGG19(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Mevcut ağı dondur (önceden eğitilmiş katmanlar değişmesin)
base_model.trainable = False  # Eğer ince ayar yapmak istersen bunu True yapabilirsin

# Modeli oluştur
x = Flatten()(base_model.output)  # VGG19'un çıktısını düzleştiriyoruz
x = Dense(256, activation='relu')(x)  # Tam bağlı katman ekliyoruz
x = Dropout(0.5)(x)  # Overfitting'i azaltmak için dropout ekliyoruz
x = Dense(1, activation='sigmoid')(x)  # Çıkış katmanı (binary classification için sigmoid)

# Yeni modeli oluştur
model = Model(inputs=base_model.input, outputs=x)

# Modeli derle
model.compile(
    optimizer=Adam(learning_rate=0.0005),  # Öğrenme oranını düşük tutarak daha iyi öğrenme sağlıyoruz
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Modeli ekrana yazdır
model.summary()

# ✅ ModelCheckpoint callback oluştur (Her epoch'u kaydedecek)
checkpoint_callback = ModelCheckpoint(
    filepath="model_epoch_{epoch:02d}.h5",  # 📌 model_epoch_01.h5, model_epoch_02.h5 ...
    save_best_only=False,  # 🔹 En iyi modeli değil, her epoch'u kaydet
    save_weights_only=False,  # 🔹 Modelin tüm halini kaydet
    verbose=1  # 🔹 Kaydedildiğine dair bilgi versin
)

# ✅ EarlyStopping (Overfitting'i önlemek için)
early_stopping = EarlyStopping(
    monitor='val_loss',  # Doğrulama kaybını izle
    patience=5,  # Eğer 5 epoch boyunca iyileşme olmazsa durdur
    restore_best_weights=True  # En iyi ağırlıkları geri yükle
)

# ✅ Modeli Eğit
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator),
    epochs=10,
    validation_data=validation_generator,
    validation_steps=len(validation_generator),
    callbacks=[early_stopping, checkpoint_callback]  # ✅ ModelCheckpoint eklendi!
)


# Model Değerlendirme
test_loss, test_acc = model.evaluate(test_generator, steps=len(test_generator))
print(f"\nTest Accuracy: {test_acc:.4f}")

# Tahminler
# Tahminler
predictions = model.predict(test_generator)

# Sigmoid çıktıları 0.5 eşik değeriyle 0 veya 1 olarak ayarla
y_pred_fixed = (predictions > 0.5).astype(int)  

# Gerçek etiketleri al
y_true = test_generator.classes

# Kontrol için ekrana yazdır
print("Gerçek Etiketler (y_true):", y_true[:10])
print("Düzeltilmiş Tahminler (y_pred_fixed):", y_pred_fixed[:10])




# Confusion Matrix
conf_matrix = confusion_matrix(y_true, y_pred_fixed,labels=[1, 0])
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Caries', 'Caries'],
            yticklabels=['No Caries', 'Caries'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Detaylı Rapor
# Detaylı Rapor
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred_fixed, target_names=['Caries', 'No Caries']))


# AUC - ROC Eğrisi
fpr, tpr, _ = roc_curve(y_true, predictions)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc='lower right')
plt.show()

# Eğitim ve Doğrulama Doğruluğu
plt.figure(figsize=(12, 4))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.show()

# Eğitim ve Doğrulama Kaybı
plt.figure(figsize=(12, 4))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.show()

# Load a few test images and predict their labels
num_images_to_predict = 16  # Change this to the number of images you want to predict

# Get a few test images and their true labels
test_images, true_labels = next(test_generator)

# Predict labels for the test images
predicted_labels = model.predict(test_images)

# Convert predicted labels to binary (0 or 1)
predicted_labels = np.round(predicted_labels)

# Define class names
class_names = ['caries', 'no_caries']

# Define the number of rows and columns for subplots
num_rows = 4
num_cols = (num_images_to_predict + num_rows - 1) // num_rows

# Display the test images along with their predicted labels
plt.figure(figsize=(15, 10))
for i in range(num_images_to_predict):
    plt.subplot(num_rows, num_cols, i + 1)
    plt.imshow(test_images[i])
    plt.title(f"True: {class_names[int(true_labels[i])]}, Predicted: {class_names[int(predicted_labels[i])]}")
    plt.axis('off')

plt.subplots_adjust(wspace=0.5, hspace=0.5)  # Adjust the spacing between subplots
plt.show()


# Modeli Kaydetme
model.save("improved_original_model.h5")
print("\nModel saved as 'improved_original_model.h5'")
