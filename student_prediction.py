
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Step 1: Load dataset
df = pd.read_csv(r"C:\Users\Dell\OneDrive\문서\StudentPrediction\student-mat.csv", sep=';')

print("Dataset Shape:", df.shape)
print(df.head())

# Step 2: Preprocessing

# Convert G3 to Pass/Fail (1 = Pass, 0 = Fail)
df['pass_fail'] = np.where(df['G3'] >= 10, 1, 0)

# Drop original grade columns
df = df.drop(columns=['G1', 'G2', 'G3'])

# One-hot encoding for categorical variables
categorical_cols = df.select_dtypes(include='object').columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Handle missing values (if any)
if df.isnull().sum().sum() > 0:
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Step 3: Split dataset
X = df.drop('pass_fail', axis=1)
y = df['pass_fail']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y   # Important for classification
)

# Step 4: Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Cross-validation
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)
print("Cross-validation scores:", cv_scores)
print("Mean CV score:", round(cv_scores.mean(), 2))

# Step 5: Predictions
y_pred = rf_model.predict(X_test)

# Step 6: Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", round(accuracy, 2))
print("Precision:", round(precision, 2))
print("Recall:", round(recall, 2))
print("F1-score:", round(f1, 2))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fail', 'Pass'])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
importances = rf_model.feature_importances_
features = X.columns
indices = np.argsort(importances)

plt.figure(figsize=(10, 8))
plt.title("Feature Importances")
plt.barh(range(len(indices)), importances[indices], align='center')
plt.yticks(range(len(indices)), [features[i] for i in indices])
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()

# Class Distribution
class_counts = y.value_counts()

plt.figure()
class_counts.plot(kind='bar')
plt.xlabel("Class (0 = Fail, 1 = Pass)")
plt.ylabel("Number of Students")
plt.title("Class Distribution (Pass vs Fail)")
plt.xticks(rotation=0)
plt.show()

# Correlation Matrix (Numerical Features Only)
numeric_data = df.select_dtypes(include=['int64', 'float64'])
correlation_matrix = numeric_data.corr()

plt.figure(figsize=(12, 10))
plt.imshow(correlation_matrix)
plt.colorbar()
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=90)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()