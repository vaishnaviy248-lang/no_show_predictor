import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import joblib

if __name__ == "__main__":
    df = pd.read_csv("data/appointments_features.csv")
    features = ["lead_time_days","dow","hour"]
    X, y = df[features], df["attended"]
    
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,shuffle=True,random_state=42)
    
    model = xgb.XGBClassifier(eval_metric="logloss")
    model.fit(X_train, y_train)
    
    preds = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, preds)
    print(f"✅ Model trained. Test AUC: {auc:.3f}")
    
    joblib.dump(model, "data/model.joblib")
