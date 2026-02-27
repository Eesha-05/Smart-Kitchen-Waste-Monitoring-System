import joblib
import pandas as pd
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "waste_model.pkl")

class WasteModel:
    
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
    
    def predict(self, quantity_sold, temperature, rainfall, event_flag, weekend):
        
        input_data = pd.DataFrame([[
            quantity_sold,
            temperature,
            rainfall,
            event_flag,
            weekend
        ]], columns=[
            'quantity_sold',
            'temperature',
            'rainfall',
            'event_flag',
            'weekend'
        ])
        
        prediction = self.model.predict(input_data)[0]
        return round(prediction, 2)