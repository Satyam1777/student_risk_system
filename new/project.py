import pandas as pd
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Data Load
df = pd.read_csv('students_dropout_academic_success.csv')
df.rename(columns={'target': 'Target'}, inplace=True)

# 2. Preprocessing
df['Dropout_Risk'] = df['Target'].apply(lambda x: 1 if x == 'Dropout' else 0)
X = df.drop(columns=['Target', 'Dropout_Risk'])
y = df['Dropout_Risk']

# === Feature Names Save karna (Django ke liye) ===
feature_names = X.columns.tolist()
with open("feature_names.json", "w") as f:
    json.dump(feature_names, f)
print("✅ Feature names saved as 'feature_names.json'")

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training (Balanced Class Weight ke saath)
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 5. Evaluation
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# === ADDED: Confusion Matrix Visualization ===
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Dropout Prediction)')
plt.savefig('confusion_matrix.png')
print("✅ Confusion Matrix saved as 'confusion_matrix.png'")

# 6. Feature Importance
importances = model.feature_importances_
feature_imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
feature_imp_df = feature_imp_df.sort_values(by='Importance', ascending=False).head(10)

print("\n🔥 Top 10 Factors influencing Dropout:")
print(feature_imp_df)

plt.figure(figsize=(10,6))
# Warning fix: Added hue and legend=False
sns.barplot(x='Importance', y='Feature', data=feature_imp_df, palette='viridis', hue='Feature', legend=False)
plt.title("Top 10 Features affecting Student Dropout")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("✅ Feature Importance Graph saved as 'feature_importance.png'")

# 7. Model Save
joblib.dump(model, 'dropout_model.pkl')
print("✅ Model saved as 'dropout_model.pkl'")