import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import math
import joblib

# Load the saved model
model_path = r'./data4classification/random_forest_classifier.pkl'
rf_classifier = joblib.load(model_path)
print("Model loaded successfully.")

# Define the hue calculation function
def calculate_hue_angle(a, b):
    hue_angle_rad = math.atan2(b, a)
    hue_angle_deg = math.degrees(hue_angle_rad)
    if hue_angle_deg < 0:
        hue_angle_deg += 360
    return hue_angle_deg

# Load new data (replace with your actual file path)
new_data_path = r'./data4classification/analysis.csv'
new_data = pd.read_csv(new_data_path)

# Ensure that the 'Hue' column is present by calculating it if necessary
if 'Hue' not in new_data.columns:
    new_data['Hue'] = new_data.apply(lambda row: calculate_hue_angle(row['A'], row['B']), axis=1)

# Select the features needed for prediction
X_new = new_data[['L', 'A', 'B',  'Hue']]

# Use the loaded model to make predictions on the new data
new_data['Predicted_Score'] = rf_classifier.predict(X_new)

# Save the modified DataFrame with predictions back to the same file
new_data.to_csv(new_data_path, index=False)
print(f"Predictions added to the original data and saved back to '{new_data_path}'.")

# Extract rows and columns 
data = pd.read_csv(new_data_path)
data['Row'] = data['Well'].str[0]  # Extract letter for row
data['Column'] = data['Well'].str[1:].astype(int)  # Extract number for column

# Pivot the data to create a grid for the heatmap
well_plate_layout = data.pivot(index="Row", columns="Column", values="Predicted_Score")

# Sort rows and columns to ensure correct layout
well_plate_layout = well_plate_layout.reindex(sorted(well_plate_layout.index), axis=0)
well_plate_layout = well_plate_layout.reindex(sorted(well_plate_layout.columns), axis=1)

# Plotting the heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(well_plate_layout, annot=True, cmap="Blues_r", cbar=True, linewidths=0.5, linecolor='gray')
plt.title("Predicted Score Heatmap in Well Plate Layout")
plt.xlabel("Column")
plt.ylabel("Row")
plt.yticks(rotation=0)  # Keep row labels horizontal or adjust as desired
plt.show()
