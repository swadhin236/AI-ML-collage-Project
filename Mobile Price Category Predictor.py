import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 1. DATASET (simple dummy data)
data = {
    'ram': [2, 4, 6, 8, 12, 3, 6, 8, 4, 12],
    'storage': [32, 64, 128, 128, 256, 32, 128, 256, 64, 256],
    'battery': [3000, 4000, 4500, 5000, 6000, 3200, 4800, 5500, 4000, 6500],
    'camera': [8, 12, 48, 64, 108, 10, 50, 64, 16, 108],
    'price_category': [0, 1, 1, 2, 2, 0, 1, 2, 1, 2]
}

df = pd.DataFrame(data)

X = df[['ram', 'storage', 'battery', 'camera']]
y = df['price_category']

# 2. SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. MODEL
model = LogisticRegression(max_iter=200)
model.fit(X_scaled, y)

# 4. USER INPUT
print("===== Mobile Price Category Predictor =====")

ram = float(input("Enter RAM (GB): "))
storage = float(input("Enter Storage (GB): "))
battery = float(input("Enter Battery (mAh): "))
camera = float(input("Enter Camera (MP): "))

# Transform
user_data = scaler.transform([[ram, storage, battery, camera]])

# Prediction
pred = model.predict(user_data)[0]

# 5. OUTPUT
print("\n===== RESULT =====")

if pred == 0:
    print("Predicted Category: Budget Phone 📉")
elif pred == 1:
    print("Predicted Category: Mid-Range Phone 📊")
else:
    print("Predicted Category: Premium Phone 📈")