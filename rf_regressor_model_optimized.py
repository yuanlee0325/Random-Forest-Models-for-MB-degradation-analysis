from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import randint
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math
import joblib

# Load the dataset into a dataframe
file_path = r'./data4calibration/data4calibration.xlsx'
calibration_df = pd.read_excel(file_path, sheet_name='sheet1')

# Calculate the hue value for the CIELab colour model
def calculate_hue_angle(a,b):
    hue_angle_rad = math.atan2(a,b)
    hue_angle_deg = math.degrees(hue_angle_rad)

    # Ensure hue angle is in the range [0,360]
    if hue_angle_deg <0:
        hue_angle_deg += 360
    return hue_angle_deg

calibration_df['Hue'] = calibration_df.apply(lambda row: calculate_hue_angle(row['A'], row['B']), axis=1)

# Filter out rows with concentration higher than 10 mM
filtered_df = calibration_df[calibration_df['Conc.'] <= 10.0]

# Define the new feature set and target using the filtered dataset
X = filtered_df[['L_corrected','A', 'B', 'Hue', 'E']]
y = filtered_df['Conc.']

# Split filtered data into training and testing sets
X_train_full, X_temp, y_train_full, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# RandomizedSearchCV for hyperparameter tuning
params_distributions = {
    'n_estimators': randint(100, 500),
    'max_depth': randint(10, 50),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'max_features': ['auto', 'sqrt', 'log2'],
    'bootstrap': [True, False]
}

rf_regressor_model = RandomForestRegressor(random_state=42)

random_search  = RandomizedSearchCV(
    estimator=rf_regressor_model,
    param_distributions=params_distributions,
    n_iter=50,
    scoring='r2',
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)
print('Running RandomizedSearchCV for hyperparameter optimization ...')
random_search.fit(X_train_full, y_train_full)
print("\nBest Hyperparameters:")
print(random_search.best_params_)
print(f"Best Cross-Validation R²: {random_search.best_score_:.3f}")

# Use the best estimator
best_rf_model = random_search.best_estimator_

# Training performance
y_train_pred = best_rf_model.predict(X_train_full)
train_r2 = r2_score(y_train_full, y_train_pred)
train_mse = mean_squared_error(y_train_full, y_train_pred)
print(f"Train R²: {train_r2:.3f}, MSE: {train_mse:.3f}")


# Evaluate optimized model on validation & test sets
# Validation
y_val_pred = best_rf_model.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_mse = mean_squared_error(y_val, y_val_pred)
print(f"\nValidation Set → R²: {val_r2:.3f}, MSE: {val_mse:.3f}")

# Test
y_test_pred = best_rf_model.predict(X_test)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
print(f"Test Set → R²: {test_r2:.3f}, MSE: {test_mse:.3f}")

# Extract feature importances
feature_names = X.columns
importances = best_rf_model.feature_importances_
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})
# Sort features by importance
importance_df = importance_df.sort_values(by='Importance', ascending=False)
print("\nFeature Importances:\n", importance_df)

# Save the optimized model
model_path = r'./data4calibration/random_forest_regressor_optimized.pkl'
joblib.dump(rf_regressor_model, model_path)
print("Model saved to 'random_forest_regressor_model.pkl'")

# Plot feature importance 
plt.figure(figsize=(8, 6))
plt.bar(importance_df['Feature'], importance_df['Importance'], color='skyblue')
plt.xlabel('Feature')
plt.ylabel('Importance')
plt.title('Feature Importances in Random Forest Model')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plotting the prediction results
plt.figure(figsize=(8, 6))
# Scatter plot of Actual vs Predicted concentrations
plt.scatter(y_test, y_test_pred, color='blue', label='Predicted vs Actual')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction Line')
plt.text(0.05, 0.95, f'MSE: {test_mse:.2f}\nR²: {test_r2:.2f}', transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='lightgrey'))
plt.xlabel('Actual Concentration')
plt.ylabel('Predicted Concentration')
plt.title('Random Forest Model: Predicted vs Actual Concentrations')
plt.legend()
plt.show()

from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    best_rf_model, X_train_full, y_train_full,
    cv=5, scoring='r2', n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_mean, 'o-', label='Training R²')
plt.plot(train_sizes, val_mean, 'o-', label='Validation R²')
plt.xlabel('Training Set Size')
plt.ylabel('R² Score')
plt.title('Learning Curve (Random Forest)')
plt.legend()
plt.grid(True)
plt.show()