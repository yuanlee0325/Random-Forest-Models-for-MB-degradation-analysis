from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import confusion_matrix
from openpyxl import load_workbook
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math
import joblib

# Load the dataset
file_path = r'./data4classification/data4classification.xlsx'
data = pd.read_excel(file_path)

# Calculate the hue value for the CIELab colour model
def calculate_hue_angle(a,b):
    hue_angle_rad = math.atan2(a,b)
    hue_angle_deg = math.degrees(hue_angle_rad)

    # Ensure hue angle is in the range [0,360]
    if hue_angle_deg <0:
        hue_angle_deg += 360
    return hue_angle_deg

data['Hue'] = data.apply(lambda row: calculate_hue_angle(row['A'], row['B']), axis=1)

# Save the updated DataFrame to the same sheet, overwriting the existing content
with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
    data.to_excel(writer, sheet_name='Sheet1', index=False)
print("Hue values added to the existing sheet in the Excel file.")   

# Define features and target
X_lab_hue = data[[ 'L', 'A', 'B', 'Hue']]
y_lab_hue = data['score']

# Split data into 60% train, 20% validation, 20% test
X_train_full, X_temp, y_train_full, y_temp = train_test_split(X_lab_hue, y_lab_hue, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Initialize Random Forest Classifier
rf_classifier_lab_hue = RandomForestClassifier(random_state=42)

# Cross-validation on the training set (60%)
cv_scores_rf_lab_hue = cross_val_score(rf_classifier_lab_hue, X_train_full, y_train_full, cv=5, scoring='accuracy')
cv_mean_accuracy = cv_scores_rf_lab_hue.mean()
cv_std_accuracy = cv_scores_rf_lab_hue.std()
print(f'Cross-Validation Mean Accuracy: {cv_mean_accuracy:.4f} ± {cv_std_accuracy:.4f}')

# Train the model on the training set (60%)
rf_classifier_lab_hue.fit(X_train_full, y_train_full)

# Evaluate on the test set (20%)
y_test_pred = rf_classifier_lab_hue.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f'Test Accuracy: {test_accuracy:.4f}')
print(classification_report(y_test, y_test_pred))

# RandomizedSearchCV
param_dist = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [None, 10, 20, 30, 40, 50],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
random_search = RandomizedSearchCV(rf_classifier_lab_hue, param_distributions=param_dist, n_iter=50, cv=5, random_state=42)
random_search.fit(X_train_full, y_train_full)

# Use the best model
best_rf = random_search.best_estimator_
print("Best model parameters:", random_search.best_params_)

# Evaluate feature importance from the tuned model
feature_importances = pd.Series(best_rf.feature_importances_, index=X_lab_hue.columns).sort_values(ascending=False)
print("Feature Importances:", feature_importances)

# Save the tuned model
model_path = r'./data4classification/random_forest_classifier.pkl'
joblib.dump(best_rf, model_path)
print("Optimized model saved to 'random_forest_lab_hue_model.pkl'")

# Evaluate on the test set (20%)
y_test_pred = best_rf.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f'Test Accuracy (Optimized Model): {test_accuracy:.4f}')
print(classification_report(y_test, y_test_pred))

# Compute the confusion matrix
conf_matrix = confusion_matrix(y_test, y_test_pred, normalize='true')

# Plot the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix*100, annot=True, fmt='.1f', cmap='Blues', cbar=False,
            xticklabels=['Abnormal', 'Normal'], yticklabels=['Abnormal', 'Normal'], annot_kws={'size': 18})
plt.xlabel('Predicted Label', fontdict={'size':18}, labelpad=10)
plt.ylabel('True Label', fontdict={'size':18}, labelpad=10)
plt.title('Normalized Confusion Matrix Heatmap', fontsize=18, pad=15)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.tight_layout()
plt.show()