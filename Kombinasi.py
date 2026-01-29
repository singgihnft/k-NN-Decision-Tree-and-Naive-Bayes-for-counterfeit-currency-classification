
# ============================================
# Combined Script: KNN, Decision Tree, Naive Bayes
# Dataset: fake_bills.csv
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score

# 1. Load dataset
data = pd.read_csv(r"D:\Documents\BERKAS\PROJECT\Data Mining\DataSet\Fake Bills\Fake_bills.csv", delimiter=';')

# 2. Preprocessing
data = data.replace(' ', np.nan)
data = data.apply(pd.to_numeric, errors='coerce')
for col in data.columns:
    if col != 'is_genuine':
        data[col] = data[col].fillna(data[col].median())

data['is_genuine'] = data['is_genuine'].map({True: 1, False: 0})

X = data.drop('is_genuine', axis=1)
y = data['is_genuine']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

# ============================================
# KNN Model
# ============================================
print("\n=== KNN Model ===")
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

y_pred_knn = knn.predict(X_test_scaled)
y_proba_knn = knn.predict_proba(X_test_scaled)[:, 1]

# Test metrics
print(f"Test Accuracy (KNN, k={k}): {accuracy_score(y_test, y_pred_knn):.4f}")
auc_knn = roc_auc_score(y_test, y_proba_knn)
print(f"Test AUC: {auc_knn:.4f}")

# Cross-validation metrics
cv_acc_knn = cross_val_score(knn, X_scaled, y, cv=5, scoring='accuracy')
cv_auc_knn = cross_val_score(knn, X_scaled, y, cv=5, scoring='roc_auc')
print(f"Mean CV Accuracy (5-fold): {cv_acc_knn.mean():.4f}")
print(f"Mean CV AUC (5-fold): {cv_auc_knn.mean():.4f}")

# Confusion Matrix
cm_knn = confusion_matrix(y_test, y_pred_knn)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_knn, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "Genuine"], yticklabels=["Fake", "Genuine"])
plt.title(f"Confusion Matrix - KNN (k={k})")
plt.show()

# ROC Curve
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_proba_knn)
plt.figure(figsize=(6, 4))
plt.plot(fpr_knn, tpr_knn, label=f"AUC = {auc_knn:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title(f"ROC Curve - KNN (k={k})")
plt.legend()
plt.show()

# ============================================
# Decision Tree Model
# ============================================
print("\n=== Decision Tree Model ===")
tree = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=1)
tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)
y_proba_tree = tree.predict_proba(X_test)[:, 1]

# Test metrics
print(f"Test Accuracy (Decision Tree): {accuracy_score(y_test, y_pred_tree):.4f}")
auc_tree = roc_auc_score(y_test, y_proba_tree)
print(f"Test AUC: {auc_tree:.4f}")

# Cross-validation metrics
cv_acc_tree = cross_val_score(tree, X, y, cv=5, scoring='accuracy')
cv_auc_tree = cross_val_score(tree, X, y, cv=5, scoring='roc_auc')
print(f"Mean CV Accuracy (5-fold): {cv_acc_tree.mean():.4f}")
print(f"Mean CV AUC (5-fold): {cv_auc_tree.mean():.4f}")

# Confusion Matrix
cm_tree = confusion_matrix(y_test, y_pred_tree)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_tree, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "Genuine"], yticklabels=["Fake", "Genuine"])
plt.title("Confusion Matrix - Decision Tree")
plt.show()

# ROC Curve
fpr_tree, tpr_tree, _ = roc_curve(y_test, y_proba_tree)
plt.figure(figsize=(6, 4))
plt.plot(fpr_tree, tpr_tree, label=f"AUC = {auc_tree:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("ROC Curve - Decision Tree")
plt.legend()
plt.show()

# Visualize Decision Tree
plt.figure(figsize=(15, 8))
plot_tree(tree, feature_names=X.columns, class_names=["Fake", "Genuine"], filled=True)
plt.title("Decision Tree Structure")
plt.show()

# ============================================
# Naive Bayes Model
# ============================================
print("\n=== Naive Bayes Model ===")
nb = GaussianNB()
nb.fit(X_train, y_train)

y_pred_nb = nb.predict(X_test)
y_proba_nb = nb.predict_proba(X_test)[:, 1]

# Test metrics
print(f"Test Accuracy (Naive Bayes): {accuracy_score(y_test, y_pred_nb):.4f}")
auc_nb = roc_auc_score(y_test, y_proba_nb)
print(f"Test AUC: {auc_nb:.4f}")

# Cross-validation metrics
cv_acc_nb = cross_val_score(nb, X, y, cv=5, scoring='accuracy')
cv_auc_nb = cross_val_score(nb, X, y, cv=5, scoring='roc_auc')
print(f"Mean CV Accuracy (5-fold): {cv_acc_nb.mean():.4f}")
print(f"Mean CV AUC (5-fold): {cv_auc_nb.mean():.4f}")

# Confusion Matrix
cm_nb = confusion_matrix(y_test, y_pred_nb)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_nb, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "Genuine"], yticklabels=["Fake", "Genuine"])
plt.title("Confusion Matrix - Naive Bayes")
plt.show()

# ROC Curve
fpr_nb, tpr_nb, _ = roc_curve(y_test, y_proba_nb)
plt.figure(figsize=(6, 4))
plt.plot(fpr_nb, tpr_nb, label=f"AUC = {auc_nb:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("ROC Curve - Naive Bayes")
plt.legend()
plt.show()

