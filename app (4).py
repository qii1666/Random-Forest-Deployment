"""
app.py
------
Streamlit deployment app for Seoul Bike Rental Demand Prediction
using the Random Forest model.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

# ============================================================
# Page config
# ============================================================
st.set_page_config(
    page_title="Seoul Bike Demand Predictor",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Load model and assets (cached)
# ============================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("rf_bike_model.pkl")
    scaler = joblib.load("rf_scaler.pkl")
    feature_cols = joblib.load("rf_feature_cols.pkl")
    metadata = joblib.load("rf_metadata.pkl")
    history = pd.read_csv("recent_history.csv")
    return model, scaler, feature_cols, metadata, history

try:
    model, scaler, feature_cols, metadata, history = load_artifacts()
except FileNotFoundError:
    st.error("❌ Model files not found. Please run `python train_model.py` first.")
    st.stop()

# ============================================================
# Helper: build feature row from user inputs
# ============================================================
def hour_range_label(h):
    if 6 <= h <= 9:   return "Morning_Peak"
    if 10 <= h <= 16: return "Afternoon"
    if 17 <= h <= 20: return "Evening_Peak"
    return "Night"

def build_feature_row(inputs, recent_counts):
    """Build a single-row DataFrame matching the training feature schema."""
    d = inputs["date"]
    h = inputs["hour"]
    dow = d.weekday()

    row = {c: 0 for c in feature_cols}

    # Weather
    row["Temperature(°C)"]         = inputs["temperature"]
    row["Humidity(%)"]             = inputs["humidity"]
    row["Wind speed (m/s)"]        = inputs["wind_speed"]
    row["Visibility (10m)"]        = inputs["visibility"]
    row["Solar Radiation (MJ/m2)"] = inputs["solar_radiation"]
    row["Rainfall(mm)"]            = inputs["rainfall"]
    row["Snowfall (cm)"]           = inputs["snowfall"]

    # Calendar
    row["Holiday"]   = int(inputs["is_holiday"])
    row["IsWeekend"] = int(dow >= 5)

    # Cyclical
    row["DayOfWeek_sin"] = np.sin(2 * np.pi * dow / 7)
    row["DayOfWeek_cos"] = np.cos(2 * np.pi * dow / 7)
    row["Month_sin"]     = np.sin(2 * np.pi * d.month / 12)
    row["Month_cos"]     = np.cos(2 * np.pi * d.month / 12)

    # Hour range one-hot
    hr = hour_range_label(h)
    row[f"HourRange_{hr}"] = 1

    # Lag and rolling features — computed from recent_counts (most recent last)
    rc = list(recent_counts)
    def lag(n):
        return rc[-n] if len(rc) >= n else (rc[0] if rc else 0)

    row["lag_1h"]  = lag(1)
    row["lag_2h"]  = lag(2)
    row["lag_3h"]  = lag(3)
    row["lag_24h"] = lag(24)
    row["lag_48h"] = lag(48)

    def roll_mean(w):
        window = rc[-w:] if len(rc) >= w else rc
        return np.mean(window) if window else 0

    def roll_std(w):
        window = rc[-w:] if len(rc) >= w else rc
        return np.std(window) if len(window) > 1 else 0

    for w in [3, 6, 12, 24]:
        row[f"rolling_mean_{w}h"] = roll_mean(w)
        row[f"rolling_std_{w}h"]  = roll_std(w)

    return pd.DataFrame([row], columns=feature_cols)


def predict(df_row):
    scaled = scaler.transform(df_row)
    pred = model.predict(scaled)[0]
    return max(0, round(pred))   # clip to zero & round to whole bikes


# ============================================================
# Header
# ============================================================
st.title("🚲 Seoul Bike Rental Demand Predictor")
st.markdown(
    "Predict **hourly bike rental demand** using a Random Forest model trained on "
    "the 2017–2018 Seoul Bike Sharing dataset."
)

# ============================================================
# Sidebar — model info
# ============================================================
with st.sidebar:
    st.header("📊 Model Info")
    st.metric("Model", "Random Forest")
    st.metric("Trees", "100")
    st.metric("Max Depth", "20")

    st.divider()
    st.subheader("Performance")
    st.metric("R² Score",  f"{metadata['r2']:.4f}")
    st.metric("RMSE",      f"{metadata['rmse']:.2f} bikes")
    st.metric("MAE",       f"{metadata['mae']:.2f} bikes")

    st.divider()
    st.subheader("Training Data")
    st.caption(f"Train: {metadata['n_train']:,} rows")
    st.caption(f"Test : {metadata['n_test']:,} rows")
    st.caption(f"Mean hourly demand: {metadata['mean_demand']:.0f} bikes")

    st.divider()
    st.caption("Built with Streamlit · Random Forest (scikit-learn)")


# ============================================================
# Tabs
# ============================================================
tab1, tab2, tab3 = st.tabs([
    "🔮 Single Prediction",
    "📅 24-Hour Forecast",
    "📂 Batch Prediction (CSV)",
])

# ---------------------------------------------------------------
# TAB 1 — Single hour prediction
# ---------------------------------------------------------------
with tab1:
    st.subheader("Predict demand for a specific hour")
    st.caption("Enter conditions below. The model will use recent demand history from the dataset to compute lag and rolling features.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📅 Date & Time**")
        pred_date = st.date_input("Date", value=datetime(2018, 6, 15))
        pred_hour = st.slider("Hour of day", 0, 23, 8)
        is_holiday = st.checkbox("Is it a public holiday?", value=False)

    with col2:
        st.markdown("**🌡️ Weather**")
        temperature = st.slider("Temperature (°C)", -20.0, 40.0, 20.0, 0.5)
        humidity = st.slider("Humidity (%)", 0, 100, 60)
        wind_speed = st.slider("Wind speed (m/s)", 0.0, 10.0, 2.0, 0.1)
        visibility = st.slider("Visibility (10m)", 0, 2000, 1500, 50)

    with col3:
        st.markdown("**☀️ Sky & Precipitation**")
        solar_radiation = st.slider("Solar Radiation (MJ/m²)", 0.0, 4.0, 1.0, 0.05)
        rainfall = st.slider("Rainfall (mm)", 0.0, 40.0, 0.0, 0.1)
        snowfall = st.slider("Snowfall (cm)", 0.0, 10.0, 0.0, 0.1)

    st.divider()

    if st.button("🔮 Predict Demand", type="primary", use_container_width=True):
        inputs = dict(
            date=pred_date, hour=pred_hour,
            temperature=temperature, humidity=humidity,
            wind_speed=wind_speed, visibility=visibility,
            solar_radiation=solar_radiation,
            rainfall=rainfall, snowfall=snowfall,
            is_holiday=is_holiday,
        )
        # Use last 48 rows of history as seed
        recent_counts = history["Rented Bike Count"].tail(48).tolist()
        row = build_feature_row(inputs, recent_counts)
        pred = predict(row)

        # Confidence band using model MAE
        lower = max(0, pred - round(metadata["mae"]))
        upper = pred + round(metadata["mae"])

        colA, colB, colC = st.columns(3)
        colA.metric("Predicted Demand", f"{pred} bikes")
        colB.metric("Likely Range (±MAE)", f"{lower} – {upper}")

        # Interpretation badge
        avg = metadata["mean_demand"]
        if pred < avg * 0.5:
            level, emoji = "Low demand", "🟢"
        elif pred < avg * 1.2:
            level, emoji = "Normal demand", "🟡"
        elif pred < avg * 2.0:
            level, emoji = "High demand", "🟠"
        else:
            level, emoji = "Peak demand", "🔴"
        colC.metric("Demand Level", f"{emoji} {level}")

        # Operational suggestion
        st.markdown("### 💡 Operational Insight")
        if rainfall > 10:
            st.warning("⚠️ Heavy rainfall is expected — demand typically drops ~88.5%. Scale back deployment by 70–80%.")
        elif snowfall > 2:
            st.warning("❄️ Significant snowfall — demand typically drops ~76.8%. Redirect staff to maintenance.")
        elif solar_radiation > 2.5:
            st.success("☀️ High solar radiation — demand typically rises ~39.1%. Consider 'Sunny Day Special' promotion.")
        elif pred > avg * 1.5:
            st.info(f"📈 High predicted demand ({pred} bikes). Ensure full fleet deployment and extra staff on standby.")
        else:
            st.info(f"✅ Normal operations expected ({pred} bikes/hour).")


# ---------------------------------------------------------------
# TAB 2 — 24-hour forecast
# ---------------------------------------------------------------
with tab2:
    st.subheader("Forecast the next 24 hours")
    st.caption("Assumes stable weather throughout the 24-hour window.")

    col1, col2 = st.columns(2)
    with col1:
        forecast_date = st.date_input("Start date", value=datetime(2018, 6, 15), key="fc_date")
        fc_temp = st.slider("Temperature (°C)", -20.0, 40.0, 22.0, 0.5, key="fc_temp")
        fc_hum  = st.slider("Humidity (%)", 0, 100, 60, key="fc_hum")
        fc_wind = st.slider("Wind speed (m/s)", 0.0, 10.0, 2.0, 0.1, key="fc_wind")
    with col2:
        fc_vis  = st.slider("Visibility (10m)", 0, 2000, 1500, 50, key="fc_vis")
        fc_sol  = st.slider("Solar Radiation (MJ/m²) at noon", 0.0, 4.0, 2.0, 0.05, key="fc_sol")
        fc_rain = st.slider("Rainfall (mm)", 0.0, 40.0, 0.0, 0.1, key="fc_rain")
        fc_snow = st.slider("Snowfall (cm)", 0.0, 10.0, 0.0, 0.1, key="fc_snow")
        fc_holiday = st.checkbox("Public holiday?", value=False, key="fc_hol")

    if st.button("📅 Generate 24-Hour Forecast", type="primary", use_container_width=True):
        hours = list(range(24))
        preds = []
        # Seed rolling history with the dataset's recent values
        rolling_counts = history["Rented Bike Count"].tail(48).tolist()

        for h in hours:
            # Solar radiation follows a sun-curve shape; scale user input by daylight factor
            # Peak at noon (hour 12), zero at night
            if 6 <= h <= 18:
                daylight = np.sin(np.pi * (h - 6) / 12)
                sol_h = fc_sol * daylight
            else:
                sol_h = 0.0

            inputs = dict(
                date=forecast_date, hour=h,
                temperature=fc_temp, humidity=fc_hum,
                wind_speed=fc_wind, visibility=fc_vis,
                solar_radiation=sol_h,
                rainfall=fc_rain, snowfall=fc_snow,
                is_holiday=fc_holiday,
            )
            row = build_feature_row(inputs, rolling_counts)
            pred = predict(row)
            preds.append(pred)
            # Append prediction to rolling history so the next hour uses it
            rolling_counts.append(pred)

        # Display
        df_fc = pd.DataFrame({"Hour": hours, "Predicted Demand": preds})

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total (24h)",   f"{sum(preds):,} bikes")
        col2.metric("Peak Hour",     f"{df_fc.loc[df_fc['Predicted Demand'].idxmax(),'Hour']:02d}:00")
        col3.metric("Peak Demand",   f"{max(preds)} bikes")
        col4.metric("Lowest Demand", f"{min(preds)} bikes")

        # Line chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_fc["Hour"], y=df_fc["Predicted Demand"],
            mode="lines+markers", line=dict(color="#2E75B6", width=3),
            marker=dict(size=8), name="Predicted demand",
            fill="tozeroy", fillcolor="rgba(46,117,182,0.2)",
        ))
        fig.update_layout(
            title=f"Predicted Hourly Bike Demand — {forecast_date.strftime('%A, %d %b %Y')}",
            xaxis=dict(title="Hour of day", tickmode="linear", dtick=2),
            yaxis=dict(title="Predicted rentals"),
            hovermode="x unified", height=440,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Hourly table
        with st.expander("📋 View hourly predictions as table"):
            df_display = df_fc.copy()
            df_display["Hour"] = df_display["Hour"].apply(lambda x: f"{x:02d}:00")
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download forecast as CSV",
                df_display.to_csv(index=False).encode("utf-8"),
                f"forecast_{forecast_date}.csv", "text/csv",
            )


# ---------------------------------------------------------------
# TAB 3 — Batch prediction
# ---------------------------------------------------------------
with tab3:
    st.subheader("Batch prediction from CSV")
    st.caption(
        "Upload a CSV with the same columns as the original Seoul Bike dataset "
        "(Date, Hour, Temperature, Humidity, etc.). The app will compute lag/rolling "
        "features automatically and predict demand for every row."
    )

    uploaded = st.file_uploader("📤 Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as e:
            st.error(f"Could not read file: {e}")
            st.stop()

        st.write("**Input preview:**")
        st.dataframe(df_in.head(), use_container_width=True)

        required = ["Date", "Hour", "Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
                    "Visibility (10m)", "Solar Radiation (MJ/m2)", "Rainfall(mm)",
                    "Snowfall (cm)", "Seasons", "Holiday"]
        missing = [c for c in required if c not in df_in.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()

        if st.button("▶️ Run batch prediction", type="primary"):
            with st.spinner("Processing..."):
                # Sort by date/hour
                df_batch = df_in.copy()
                df_batch["Date"] = pd.to_datetime(df_batch["Date"], errors="coerce", dayfirst=True)
                df_batch = df_batch.sort_values(["Date", "Hour"]).reset_index(drop=True)

                # Seed rolling history
                rolling = history["Rented Bike Count"].tail(48).tolist()
                preds = []

                for _, r in df_batch.iterrows():
                    inputs = dict(
                        date=r["Date"].to_pydatetime().date() if pd.notna(r["Date"]) else datetime.today().date(),
                        hour=int(r["Hour"]),
                        temperature=float(r["Temperature(°C)"]),
                        humidity=float(r["Humidity(%)"]),
                        wind_speed=float(r["Wind speed (m/s)"]),
                        visibility=float(r["Visibility (10m)"]),
                        solar_radiation=float(r["Solar Radiation (MJ/m2)"]),
                        rainfall=float(r["Rainfall(mm)"]),
                        snowfall=float(r["Snowfall (cm)"]),
                        is_holiday=(str(r["Holiday"]).strip().lower() == "holiday"),
                    )
                    row = build_feature_row(inputs, rolling)
                    pred = predict(row)
                    preds.append(pred)
                    rolling.append(pred)

                df_batch["Predicted_Demand"] = preds

                st.success(f"✓ Predicted {len(preds):,} hours.")
                st.dataframe(
                    df_batch[["Date", "Hour", "Temperature(°C)", "Humidity(%)",
                              "Rainfall(mm)", "Predicted_Demand"]].head(100),
                    use_container_width=True,
                )

                # Summary
                c1, c2, c3 = st.columns(3)
                c1.metric("Total predicted",  f"{int(sum(preds)):,} bikes")
                c2.metric("Average per hour", f"{np.mean(preds):.0f} bikes")
                c3.metric("Peak hour",        f"{max(preds)} bikes")

                st.download_button(
                    "⬇️ Download full results CSV",
                    df_batch.to_csv(index=False).encode("utf-8"),
                    "predictions.csv", "text/csv",
                )


# ============================================================
# Footer
# ============================================================
st.divider()
st.caption(
    "⚠️ Model limitations: predictions rely on recent demand history (cold-start for new stations); "
    "weather and calendar features have minor influence compared to lag features; extreme peaks (>2,000 bikes) "
    "have wider error bands. See Section 6.7 of the report for full limitations."
)
