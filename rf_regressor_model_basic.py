from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math
import joblib


# Load and preprocess data
file_path = r'./data4calibration/data4calibration.xlsx'
calibration_df = pd.read_excel(file_path, sheet_name='sheet1')

# Calculate Hue from CIELab (standard definition h = arctan(b/a))
def calculate_hue_angle(a, b):
    hue_angle_rad = math.atan2(b, a)
    hue_angle_deg = math.degrees(hue_angle_rad)
    if hue_angle_deg < 0:
        hue_angle_deg += 360
    return hue_angle_deg

calibration_df['Hue'] = calibration_df.apply(lambda row: calculate_hue_angle(row['A'], row['B']), axis=1)

# Filter out concentrations above 10 mM
filtered_df = calibration_df[calibration_df['Conc.'] <= 10.0]

# Define features and target
X = filtered_df[['L_corrected', 'A', 'B', 'Hue', 'E']]
y = filtered_df['Conc.']

# Split filtered data into training, validation, and test sets (60/20/20)
X_train_full, X_temp, y_train_full, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
rf_regressor_model = RandomForestRegressor(random_state=42)

# Cross-validation
cv_scores = cross_val_score(rf_regressor_model, X_train_full, y_train_full, cv=5, scoring='r2')
print(f"Cross-Validation Mean R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# Train model
rf_regressor_model.fit(X_train_full, y_train_full)


# Training
y_train_pred = rf_regressor_model.predict(X_train_full)
train_r2 = r2_score(y_train_full, y_train_pred)
train_mse = mean_squared_error(y_train_full, y_train_pred)
print(f"Train R²: {train_r2:.3f}, MSE: {train_mse:.3f}")

# Validation
y_val_pred = rf_regressor_model.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_mse = mean_squared_error(y_val, y_val_pred)
print(f"Validation Set → R²: {val_r2:.3f}, MSE: {val_mse:.3f}")

# Test
y_test_pred = rf_regressor_model.predict(X_test)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
print(f"Test Set → R²: {test_r2:.3f}, MSE: {test_mse:.3f}")

# Feature importance
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_regressor_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
print("\nFeature Importances:\n", importance_df)

# Save model
model_path = r'./data4calibration/random_forest_regressor_basic.pkl'
joblib.dump(rf_regressor_model, model_path)
print(f"\nModel saved to '{model_path}'")

# Plot feature importance
plt.figure(figsize=(8, 6))
plt.bar(importance_df['Feature'], importance_df['Importance'], color='skyblue')
plt.xlabel('Feature')
plt.ylabel('Importance')
plt.title('Feature Importances in Basic Random Forest Model')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Predicted vs Actual Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_pred, color='blue', label='Predicted vs Actual')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.text(0.05, 0.95, f'MSE: {test_mse:.2f}\nR²: {test_r2:.2f}', transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='lightgrey'))
plt.xlabel('Actual Concentration')
plt.ylabel('Predicted Concentration')
plt.title('Random Forest Model: Predicted vs Actual Concentrations (Basic)')
plt.legend()
plt.show()
