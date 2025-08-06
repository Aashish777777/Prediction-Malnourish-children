import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("data/malnutrition_data (1).csv")

# Convert label to binary
df['Malnourished'] = df['nutrition_status'].apply(lambda x: 0 if x.strip().lower() == 'normal' else 1)
df = df.drop(columns=['nutrition_status'])

# Define features and target
X = df.drop(columns=['Malnourished'])
y = df['Malnourished']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict & Evaluate
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n🧾 Classification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model, 'models/rf_model.pkl')
print("💾 Model saved at models/rf_model.pkl")
