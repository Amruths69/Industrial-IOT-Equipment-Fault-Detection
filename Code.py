
# ============================================================
# INDUSTRIAL IoT EQUIPMENT FAULT PREDICTION
# Machine Learning using Random Forest Classifier
# ============================================================

# 1. IMPORT REQUIRED LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 2. LOAD THE DATASET

df = pd.read_csv('/kaggle/input/your-dataset-folder/ai4i2020.csv')

print("Dataset Loaded Successfully!")

# Display first five records
print(df.head())

# Dataset information
print(df.info())

# Statistical description
print(df.describe())


# 3. SEPARATE INPUT (X) AND OUTPUT (y)

# Input features
X = df[[
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]'
]]

# Target output
y = df['Machine failure']


# 4. SPLIT DATASET INTO TRAINING AND TESTING DATA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 5. CREATE RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)


# 6. TRAIN THE MODEL

model.fit(X_train, y_train)

print("Model Training Completed!")


# 7. PREDICT USING TEST DATA

y_pred = model.predict(X_test)


# 8. EVALUATE MODEL PERFORMANCE

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 9. CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Normal', 'Fault'],
    yticklabels=['Normal', 'Fault']
)

plt.xlabel("Predicted Output")
plt.ylabel("Actual Output")
plt.title("Equipment Fault Prediction - Confusion Matrix")
plt.show()


# 10. MANUAL SENSOR INPUT

print("\nEnter Industrial Equipment Sensor Readings")

air_temp = float(input("Air Temperature (K): "))
process_temp = float(input("Process Temperature (K): "))
speed = float(input("Rotational Speed (rpm): "))
torque = float(input("Torque (Nm): "))
wear = float(input("Tool Wear (min): "))


# Convert manual inputs into DataFrame

new_data = pd.DataFrame([[
    air_temp,
    process_temp,
    speed,
    torque,
    wear
]], columns=X.columns)


# 11. PREDICT EQUIPMENT CONDITION

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("\nFAULT DETECTED!")
    print("Equipment may require inspection.")
else:
    print("\nEQUIPMENT OPERATING NORMALLY")


# 12. DISPLAY FAULT PROBABILITY

probability = model.predict_proba(new_data)

print(
    "\nPredicted Fault Probability:",
    round(probability[0][1] * 100, 2),
    "%"
)


# ============================================================
# END OF PROJECT
# ============================================================
