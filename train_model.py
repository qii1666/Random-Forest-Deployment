"""
train_model.py
--------------
Trains the Random Forest model for Seoul Bike Rental Demand Prediction.
Replicates the methodology from Section 5.2 of the report.

Run once before launching the Streamlit app:
    python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv("SeoulBikeData.csv", encoding="latin-1")
print(f"Raw shape: {df.shape}")

# ------------------------------------------------------------------
# 2. Data cleaning (matches Section 4 of the report)
# ------------------------------------------------------------------
# Remove non-functioning days (bike rentals are structurally zero)
df = df[df["Functioning Day"] == "Yes"].copy()
df = df.drop(columns=["Functioning Day"])

# Drop Dew point temperature (highly correlated with Temperature, r=0.91)
df = df.drop(columns=["Dew point temperature(°C)"])

# Parse date
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
df = df.sort_values(["Date", "Hour"]).reset_index(drop=True)

print(f"After cleaning: {df.shape}")

# ------------------------------------------------------------------
# 3. Feature engineering (matches Section 5.2.2 of the report)
# ------------------------------------------------------------------
print("Engineering features...")

# Temporal features
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

# Cyclical encoding
df["DayOfWeek_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
df["DayOfWeek_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)
df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

# Hour range (one-hot)
def hour_range(h):
    if 6 <= h <= 9:   return "Morning_Peak"
    if 10 <= h <= 16: return "Afternoon"
    if 17 <= h <= 20: return "Evening_Peak"
    return "Night"

df["HourRange"] = df["Hour"].apply(hour_range)
hr_dummies = pd.get_dummies(df["HourRange"], prefix="HourRange").astype(int)
df = pd.concat([df, hr_dummies], axis=1)

# Holiday binary
df["Holiday"] = (df["Holiday"] == "Holiday").astype(int)

# Seasons one-hot (kept for potential use; here we'll use separate columns if needed)
season_dummies = pd.get_dummies(df["Seasons"], prefix="Season").astype(int)
df = pd.concat([df, season_dummies], axis=1)

# Lag features
for lag in [1, 2, 3, 24, 48]:
    df[f"lag_{lag}h"] = df["Rented Bike Count"].shift(lag)

# Rolling features (use shift(1) to avoid leakage)
shifted = df["Rented Bike Count"].shift(1)
for w in [3, 6, 12, 24]:
    df[f"rolling_mean_{w}h"] = shifted.rolling(window=w, min_periods=1).mean()
    df[f"rolling_std_{w}h"] = shifted.rolling(window=w, min_periods=1).std().fillna(0)

# Drop rows with NaN created by lag (first 48 hours)
df = df.dropna().reset_index(drop=True)
print(f"After feature engineering: {df.shape}")

# ------------------------------------------------------------------
# 4. Select final 30 features (matches Section 5.2.2)
# ------------------------------------------------------------------
feature_cols = [
    "Temperature(°C)", "Humidity(%)", "Wind speed (m/s)", "Visibility (10m)",
    "Solar Radiation (MJ/m2)", "Rainfall(mm)", "Snowfall (cm)",
    "Holiday", "IsWeekend",
    "DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos",
    "HourRange_Morning_Peak", "HourRange_Afternoon",
    "HourRange_Evening_Peak", "HourRange_Night",
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h",
    "rolling_mean_3h", "rolling_std_3h",
    "rolling_mean_6h", "rolling_std_6h",
    "rolling_mean_12h", "rolling_std_12h",
    "rolling_mean_24h", "rolling_std_24h",
]

# Ensure all expected columns exist
for col in feature_cols:
    if col not in df.columns:
        df[col] = 0

X = df[feature_cols].copy()
y = df["Rented Bike Count"].copy()
print(f"Feature matrix: {X.shape}")

# ------------------------------------------------------------------
# 5. Train-test split (80:20) — matches Section 5.2.3
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ------------------------------------------------------------------
# 6. Scale features (kept for pipeline consistency)
# ------------------------------------------------------------------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------------
# 7. Train Random Forest (best params from Section 5.2.4)
# ------------------------------------------------------------------
print("Training Random Forest (this may take a minute)...")
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train_scaled, y_train)

# ------------------------------------------------------------------
# 8. Evaluate
# ------------------------------------------------------------------
y_pred = rf.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== MODEL PERFORMANCE (TEST SET) ===")
print(f"R² Score : {r2:.4f}")
print(f"RMSE     : {rmse:.2f} bikes")
print(f"MAE      : {mae:.2f} bikes")

# ------------------------------------------------------------------
# 9. Save model, scaler, and metadata
# ------------------------------------------------------------------
joblib.dump(rf, "rf_bike_model.pkl")
joblib.dump(scaler, "rf_scaler.pkl")
joblib.dump(feature_cols, "rf_feature_cols.pkl")

# Save a small sample of recent history for seeding lag/rolling features
recent_history = df[["Date", "Hour", "Rented Bike Count"]].tail(100).reset_index(drop=True)
recent_history.to_csv("recent_history.csv", index=False)

# Save training statistics for the app
metadata = {
    "r2": float(r2),
    "rmse": float(rmse),
    "mae": float(mae),
    "mean_demand": float(y.mean()),
    "median_demand": float(y.median()),
    "max_demand": float(y.max()),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "feature_cols": feature_cols,
}
joblib.dump(metadata, "rf_metadata.pkl")

print("\n✓ Saved: rf_bike_model.pkl, rf_scaler.pkl, rf_feature_cols.pkl, rf_metadata.pkl")
print("✓ Saved: recent_history.csv (for lag/rolling seed values)")
print("\nNow run: streamlit run app.py")
