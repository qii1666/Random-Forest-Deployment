🚲 Seoul Bike Rental Demand Predictor — Streamlit App
A web application that deploys the Random Forest model from the project report to predict hourly bike rental demand in Seoul.
📂 Folder contents
```
deployment/
├── SeoulBikeData.csv       <- Your dataset (place here)
├── train_model.py          <- Trains and saves the Random Forest model
├── app.py                  <- Streamlit web app
├── requirements.txt        <- Python dependencies
└── README.md               <- This file
```
After running `train_model.py`, the following files will also appear:
`rf_bike_model.pkl` — trained Random Forest
`rf_scaler.pkl` — MinMax scaler
`rf_feature_cols.pkl` — list of 30 feature column names
`rf_metadata.pkl` — model metrics and dataset stats
`recent_history.csv` — last 100 hourly observations (seeds lag/rolling features)
---
🚀 Setup (one time)
1. Install Python 3.9 or newer.
2. Open a terminal in the `deployment/` folder and create a virtual environment (recommended):
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Train the model (run once):
```bash
python train_model.py
```
You should see output similar to:
```
=== MODEL PERFORMANCE (TEST SET) ===
R² Score : 0.94xx
RMSE     : 1xx bikes
MAE      : xx bikes
✓ Saved: rf_bike_model.pkl, rf_scaler.pkl, ...
```
---
▶️ Run the app
```bash
streamlit run app.py
```
The app will open automatically in your browser at `http://localhost:8501`.
---
🖥️ Features
The app has three tabs:
1. 🔮 Single Prediction
Enter a specific date, hour, and weather conditions → get a predicted bike count with a confidence band (±MAE) and an operational recommendation.
2. 📅 24-Hour Forecast
Pick a start date and weather conditions → see a line chart of predicted demand for every hour of that day, plus peak hour, total, and minimum demand.
3. 📂 Batch Prediction (CSV)
Upload a CSV with the same columns as the Seoul Bike dataset → get predictions for every row, downloadable as a new CSV.
The sidebar shows model info (R², RMSE, MAE, training size).
---
📌 Notes
The model was trained with `random_state=42` for reproducibility.
Lag and rolling features are seeded from the last 48 hours of the dataset when making predictions for new hypothetical dates. This is a practical workaround for the cold-start limitation discussed in Section 6.7 of the report.
Negative predictions are automatically clipped to zero.
In Tab 2 (24-hour forecast), the solar radiation value you set is treated as the peak (noon) value — the app applies a realistic sine curve so radiation is zero at night and maximum at midday.
---
❗ Troubleshooting
"Model files not found" error
→ Run `python train_model.py` first, in the same folder.
"ModuleNotFoundError: No module named 'streamlit'"
→ Make sure you activated the virtual environment and ran `pip install -r requirements.txt`.
Dataset encoding error
→ The script uses `encoding='latin-1'` because the dataset contains a °C character.
App is slow on first run
→ Streamlit caches the model after the first load. Subsequent predictions are instant.
