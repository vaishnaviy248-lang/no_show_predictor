import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_synthetic_appointments(n=1000, start_date="2025-01-01"):
    np.random.seed(42)
    start = datetime.fromisoformat(start_date)
    
    patients = [f"P{i:04d}" for i in range(200)]
    providers = [f"D{i:03d}" for i in range(10)]
    
    rows = []
    for i in range(n):
        booking_date = start + timedelta(days=np.random.randint(0, 60))
        appt_date = booking_date + timedelta(days=np.random.randint(0, 30))
        row = {
            "appointment_id": f"A{i:05d}",
            "patient_id": np.random.choice(patients),
            "provider_id": np.random.choice(providers),
            "booking_datetime": booking_date,
            "appointment_datetime": appt_date,
            "specialty": np.random.choice(["Cardio", "Ortho", "ENT", "Neuro"]),
            "attended": np.random.choice([0,1], p=[0.2,0.8])
        }
        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate_synthetic_appointments(2000)
    df.to_csv("data/raw/appointments.csv", index=False)
    print("✅ Synthetic data saved to data/raw/appointments.csv")
