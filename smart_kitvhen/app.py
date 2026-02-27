from flask import Flask, render_template, request
import os
import joblib
import pandas as pd
import json

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "smart_kitchen_restaurant_dataset_2025.csv")

model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH)

waste_column = [col for col in data.columns if "waste" in col.lower()][0]

def recommend_order(sales, waste):
    safety_stock = sales * 0.1
    return max(0, int(sales + safety_stock - waste))

@app.route("/", methods=["GET","POST"])
def index():

    if request.method == "POST":

        sales = int(request.form["quantity_sold"])
        temp = int(request.form["temperature"])
        rain = int(request.form["rainfall"])
        event = int(request.form["event_flag"])
        weekend = int(request.form["weekend"])

        input_df = pd.DataFrame([[sales,temp,rain,event,weekend]],
                                columns=['quantity_sold','temperature','rainfall','event_flag','weekend'])

        predicted_waste = round(float(model.predict(input_df)[0]),2)
        recommended_qty = recommend_order(sales,predicted_waste)

        avg_waste = data[waste_column].mean()
        reduction_percent = round(((avg_waste - predicted_waste)/avg_waste)*100,2)

        waste_distribution = [predicted_waste, max(0, sales - predicted_waste)]
        event_impact = data.groupby("event_flag")[waste_column].mean().tolist()
        weekend_impact = data.groupby("weekend")[waste_column].mean().tolist()

        temp_group = data.groupby("temperature")[waste_column].mean().head(10)
        temp_labels = list(temp_group.index)
        temp_values = list(temp_group.values)

        return render_template(
            "dashboard.html",
            predicted_waste=predicted_waste,
            recommended_qty=recommended_qty,
            reduction_percent=reduction_percent,
            waste_distribution=json.dumps(waste_distribution),
            event_impact=json.dumps(event_impact),
            weekend_impact=json.dumps(weekend_impact),
            temp_labels=json.dumps(temp_labels),
            temp_values=json.dumps(temp_values)
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)