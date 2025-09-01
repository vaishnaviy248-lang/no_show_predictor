import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["appointment_datetime"] = pd.to_datetime(df["appointment_datetime"])
    df["booking_datetime"] = pd.to_datetime(df["booking_datetime"])
    df["lead_time_days"] = (df["appointment_datetime"] - df["booking_datetime"]).dt.days.clip(lower=0)
    df["dow"] = df["appointment_datetime"].dt.dayofweek
    df["hour"] = df["appointment_datetime"].dt.hour
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/raw/appointments.csv")
    df = build_features(df)
    df.to_csv("data/appointments_features.csv", index=False)
    print("✅ Features saved to data/appointments_features.csv")
