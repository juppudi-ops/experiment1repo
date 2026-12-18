import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Sample flood dataset
data = {
    'Rainfall': [20, 50, 100, 150, 200, 250, 30, 180, 220, 80,
                 40, 160, 300, 60, 280, 120, 90, 240, 10, 190],

    'WaterLevel': [2, 3, 5, 7, 9, 10, 2, 8, 9, 4,
                   3, 7, 11, 3, 10, 6, 4, 9, 1, 8],

    'SoilMoisture': [20, 30, 50, 70, 90, 95, 25, 80, 90, 45,
                     35, 75, 98, 40, 95, 65, 50, 92, 15, 85],

    'Flood': [0, 0, 0, 1, 1, 1, 0, 1, 1, 0,
              0, 1, 1, 0, 1, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Rainfall', 'WaterLevel', 'SoilMoisture']]
y = df['Flood']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model accuracy
predictions = model.predict(X_test)

print("Model Accuracy:",
      accuracy_score(y_test, predictions) * 100, "%")

# Get user input
print("\nFLOOD PREDICTION SYSTEM")

rainfall = float(input("Enter Rainfall (mm): "))
water_level = float(input("Enter Water Level (m): "))
soil_moisture = float(input("Enter Soil Moisture (%): "))

# Predict flood
new_data = pd.DataFrame(
    [[rainfall, water_level, soil_moisture]],
    columns=['Rainfall', 'WaterLevel', 'SoilMoisture']
)

result = model.predict(new_data)

if result[0] == 1:
    print("\nFlood Risk Detected!")
    print("\n Preventive measures to be taken")
else:
    print("\nNo Flood Risk Detected!")
