import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split, KFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, make_scorer
import joblib  # for saving the model

# Load real data from CSV

df = pd.read_csv("predictions_with_age.csv")

# Extract features and target
X = df[["voice_age", "face_age", "gait_age"]].values
y = df["ground_truth"].values

# Split train/test (for final evaluation, not for meta-model training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define parameter grid
param_grid = {
    'n_estimators': [20, 35, 50, 100, 150],
    'max_depth': [1,2,3,4, 5, 6, 7, 8]
}

# Define the base XGBoost regressor
base_model = xgb.XGBRegressor(
    learning_rate=0.1,
    objective='reg:squarederror',
    random_state=42
)

# Use MAE as the scoring metric (negated because sklearn expects higher=better)
scorer = make_scorer(mean_absolute_error, greater_is_better=False)

# Setup cross-validation strategy
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Run grid search
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring=scorer,
    cv=cv,
    n_jobs=-1
)


grid_search.fit(X_train, y_train)

# Print results
print("Best Parameters:", grid_search.best_params_)
print(f"Best CV MAE: {-grid_search.best_score_:.4f}")

# Use the best model
meta_model = grid_search.best_estimator_


# Predict on test set
y_pred = meta_model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Test MAE: {mae:.4f}")
print(f"Test R²: {r2:.4f}")

final_xgb = xgb.XGBRegressor(**grid_search.best_params_)
final_xgb.fit(X, y)
joblib.dump(final_xgb, "agePrediction_xgBoost.joblib")

# Plot predicted vs actual
plt.figure(figsize=(6, 6))
plt.scatter(y_test, X_test[:, 0], label="Face Model", alpha=0.5, color='green')
plt.scatter(y_test, X_test[:, 1], label="Voice Model", alpha=0.5, color='blue')
plt.scatter(y_test, X_test[:, 2], label="Gait Model", alpha=0.5, color='orange')
plt.scatter(y_test, y_pred, label="XGB Prediction", alpha=0.7, color='pink')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel("True Age")
plt.ylabel("Predicted Age")
plt.title("Stacked Model: Predicted vs True Age")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

