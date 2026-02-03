from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# ✅ Önceden çıkarılan özellikleri yükle
train_features = np.load("train_features.npy")
train_labels = np.load("train_labels.npy")
test_features = np.load("test_features.npy")
test_labels = np.load("test_labels.npy")

# ✅ Karar Ağacı Modelini Tanımla
decision_tree = DecisionTreeClassifier(criterion="gini", max_depth=10, random_state=42)

# ✅ Modeli Eğit
decision_tree.fit(train_features, train_labels)

# ✅ Test Seti Üzerinde Tahmin Yap
predictions = decision_tree.predict(test_features)

# ✅ Modelin Doğruluğunu Değerlendir
accuracy = accuracy_score(test_labels, predictions)
print(f"📊 Karar Ağacı Doğruluk: {accuracy:.4f}")

# ✅ Detaylı Rapor
print("\nClassification Report:")
print(classification_report(test_labels, predictions, target_names=['Caries', 'No Caries']))
