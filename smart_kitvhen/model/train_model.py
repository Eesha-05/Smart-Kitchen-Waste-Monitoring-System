import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "smart_kitchen_restaurant_dataset_2025.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "waste_model.pkl")

data = pd.read_csv(DATA_PATH)

# Detect waste column
waste_column = [col for col in data.columns if "waste" in col.lower()][0]

X = data[['quantity_sold','temperature','rainfall','event_flag','weekend']]
y = data[waste_column]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

joblib.dump(model, MODEL_PATH)

print("✅ Model trained successfully!")
print("Model R² Score:", round(r2, 5))