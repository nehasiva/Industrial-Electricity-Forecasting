import joblib
import pandas as pd

model = joblib.load("models/electricity_forecasting_model.pkl")
data = pd.read_csv("data/Steel_industry_data.csv")

latest = data.iloc[-1]
timestamp = pd.to_datetime(latest["date"], dayfirst=True)

features = {
    "Previous_1": data["Usage_kWh"].iloc[-1],
    "Previous_2": data["Usage_kWh"].iloc[-2],
    "Previous_4": data["Usage_kWh"].iloc[-4],
    "Hour": timestamp.hour,
    "Month": timestamp.month,
    "NSM": timestamp.hour * 3600 + timestamp.minute * 60,
    "WeekStatus_Weekday": int(timestamp.day_of_week < 5),
    "WeekStatus_Weekend": int(timestamp.day_of_week >= 5),
}

for day in ["Friday", "Monday", "Saturday", "Sunday",
            "Thursday", "Tuesday", "Wednesday"]:
    features[f"Day_of_week_{day}"] = int(timestamp.day_name() == day)

inputs = pd.DataFrame([features], columns=model.feature_names_in_)
prediction = model.predict(inputs)[0]
print(f"Test prediction: {prediction:.2f} kWh")