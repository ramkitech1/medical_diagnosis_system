import pickle
import pandas as pd

model = pickle.load(open("model/model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))


columns = ["age", "sex", "cp", "trestbps", "chol", "thalach"]

def predict(data):
    
    
    df = pd.DataFrame([data], columns=columns)

  
    df_scaled = scaler.transform(df)

    
    result = model.predict(df_scaled)

    return "High Risk of Disease" if result[0] == 1 else "Low Risk"