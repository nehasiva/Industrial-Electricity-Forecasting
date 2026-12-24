import streamlit as st

st.set_page_config(page_title="Electricity Forecasting", layout="wide")
st.title("Industrial Electricity Demand Forecasting")
st.write("Forecast electricity usage and identify peak load periods.")

import pandas as pd

data = pd.read_csv("data/Steel_industry_data.csv")

st.subheader("Dataset Preview")
st.write(f"Total records: {len(data)}")
st.dataframe(data.head())

st.subheader("Electricity Usage Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric("Average Usage", f"{data['Usage_kWh'].mean():.2f} kWh")

with col2:
    st.metric("Maximum Usage", f"{data['Usage_kWh'].max():.2f} kWh")

chart_data = data.tail(96)[["date", "Usage_kWh"]].copy()
chart_data["date"] = pd.to_datetime(
    chart_data["date"], format="%d/%m/%Y %H:%M"
)

st.subheader("Latest 24 Hours of Usage")
st.line_chart(chart_data.set_index("date"))

import joblib

model = joblib.load("models/electricity_forecasting_model.pkl")
last_time = chart_data["date"].iloc[-1]
next_time = last_time + pd.Timedelta(minutes=15)

features = {
    "Previous_1": data["Usage_kWh"].iloc[-1],
    "Previous_2": data["Usage_kWh"].iloc[-2],
    "Previous_4": data["Usage_kWh"].iloc[-4],
    "Hour": next_time.hour,
    "Month": next_time.month,
    "NSM": next_time.hour * 3600 + next_time.minute * 60,
    "WeekStatus_Weekday": int(next_time.day_of_week < 5),
    "WeekStatus_Weekend": int(next_time.day_of_week >= 5),
}

for day in ["Friday", "Monday", "Saturday", "Sunday",
            "Thursday", "Tuesday", "Wednesday"]:
    features[f"Day_of_week_{day}"] = int(next_time.day_name() == day)

inputs = pd.DataFrame([features], columns=model.feature_names_in_)
prediction = model.predict(inputs)[0]

st.subheader("Next 15-Minute Forecast")
st.metric("Predicted Usage", f"{prediction:.2f} kWh")
st.write(f"Forecast time: {next_time}")

peak_threshold = 80.96

if prediction >= peak_threshold:
    st.warning("Peak load predicted")
else:
    st.success("Normal load predicted")

st.caption(f"Peak threshold: {peak_threshold:.2f} kWh")

history = data["Usage_kWh"].tolist()
forecast = []

for i in range(96):
    time = next_time + pd.Timedelta(minutes=15 * i)

    row = {
        "Previous_1": history[-1],
        "Previous_2": history[-2],
        "Previous_4": history[-4],
        "Hour": time.hour,
        "Month": time.month,
        "NSM": time.hour * 3600 + time.minute * 60,
        "WeekStatus_Weekday": int(time.day_of_week < 5),
        "WeekStatus_Weekend": int(time.day_of_week >= 5),
    }

    for day in ["Friday", "Monday", "Saturday", "Sunday",
                "Thursday", "Tuesday", "Wednesday"]:
        row[f"Day_of_week_{day}"] = int(time.day_name() == day)

    inputs = pd.DataFrame([row], columns=model.feature_names_in_)
    value = float(model.predict(inputs)[0])
    history.append(value)
    forecast.append({"Time": time, "Predicted kWh": value})

forecast_df = pd.DataFrame(forecast)

st.subheader("Next 24 Hours Forecast")
st.line_chart(forecast_df.set_index("Time"))
peak_count = (forecast_df["Predicted kWh"] >= peak_threshold).sum()

st.subheader("Peak Load Summary")
st.metric("Predicted peak intervals", f"{peak_count} / {len(forecast_df)}")
if peak_count > 0:
    st.warning("Peak electricity demand is expected.")
else:
    st.success("No peak electricity demand is expected.")

    st.subheader("Next 24 Hours Forecast")
st.dataframe(forecast_df, use_container_width=True)

csv = forecast_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name="electricity_forecast.csv",
    mime="text/csv"
)