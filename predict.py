import pandas as pd
import joblib

if __name__ == "__main__":
    df = pd.read_csv("data/appointments_features.csv")
    model = joblib.load("data/model.joblib")
    features = ["lead_time_days","dow","hour"]
    df["risk_score"] = model.predict_proba(df[features])[:,1]
    
    def action(score):
        if score >= 0.8: return "SMS + Waitlist"
        if score >= 0.6: return "SMS Reminder"
        return "None"
    
    df["action"] = df["risk_score"].apply(action)
    df[["appointment_id","patient_id","risk_score","action"]].to_csv("data/predictions.csv", index=False)
    print("✅ Predictions saved to data/predictions.csv")
