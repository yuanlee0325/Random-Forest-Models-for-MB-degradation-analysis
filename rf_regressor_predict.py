from sklearn.preprocessing import StandardScaler 
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import math
import joblib


# Load the pre-trained model
model_path = r'./data4calibration/random_forest_regressor_basic.pkl'
rf_regressor_basic = joblib.load(model_path)
print("Model loaded successfully.")

# Load the data with the predicted score done by rf_classifier
data_path = r'./data4classification/analysis.csv'
blank_path = r'./20241028_blank_plate/111/analysis_blankplate.csv'
data = pd.read_csv(data_path)
blank = pd.read_csv(blank_path)
print("Data columns:", data.columns.tolist())
print("Blank plate columns:", blank.columns.tolist())

if 'delta_L' not in blank.columns:
    raise KeyError("The blank plate file must contain a 'delta_L' column")
# Merge delta_L by matching wells
data = pd.merge(data, blank[['Well', 'delta_L']], on='Well', how='left')
# Compute L_corrected = L - delta_L
if 'L' not in data.columns:
    raise KeyError("The main data file must contain an 'L' column.")
data['L_corrected'] = data['L'] - data['delta_L']
# Compute E 
data['E'] = np.sqrt((data['L_corrected']-50)**2 + data['A']**2 + data['B']**2)


# Select the features needed for prediction
X_features = data[['L_corrected', 'A', 'B', 'Hue', 'E']]

# Apply threshold: Only rows with 'Predicted_Score' == 1 will be analyzed
data['Predicted_Conc.'] = np.where(data['Predicted_Score'] == 1, rf_regressor_basic.predict(X_features), np.nan)

# Save the modified DataFrame with predictions 
output_path = r'./data4calibration/analysis_predicted_concentration.csv'
data.to_csv(output_path, index=False)
print(f"Predictions saved to '{output_path}'")

# Extract rows and columns based on well position
data['Row'] = data['Well'].str[0]  # Extract letter for row
data['Column'] = data['Well'].str[1:].astype(int)  # Extract number for column

# Pivot the data to create a grid for the heatmap based on predicted concentration
well_plate_layout = data.pivot(index="Row", columns="Column", values="Predicted_Conc.")

# Sort rows and columns to ensure correct layout
well_plate_layout = well_plate_layout.reindex(sorted(well_plate_layout.index), axis=0)
well_plate_layout = well_plate_layout.reindex(sorted(well_plate_layout.columns), axis=1)

# Plotting the heatmap
plt.figure(figsize=(10, 8))
ax = sns.heatmap(well_plate_layout, annot=True, cmap="Blues", cbar=True, linewidths=0.5, linecolor='gray', fmt=".2f", annot_kws={"size": 8})

# Add N/A text for NaN values in the grid
for i in range(well_plate_layout.shape[0]):
    for j in range(well_plate_layout.shape[1]):
        value = well_plate_layout.iloc[i, j]
        if pd.isna(value):
            ax.text(j + 0.5, i + 0.5, 'N/A', ha='center', va='center', color='lightcoral', fontsize=8)

plt.title("Predicted Concentration Heatmap in Well Plate Layout")
plt.xlabel("Column")
plt.ylabel("Row")
plt.yticks(rotation=0)  # Keep row labels horizontal or adjust as desired
plt.show()
