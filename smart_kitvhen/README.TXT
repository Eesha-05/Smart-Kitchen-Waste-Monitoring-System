# Restaurant Food Waste Prediction

## Project Description
This project predicts daily food waste in a restaurant by analyzing historical sales, weather patterns, and local events. It generates reports and recommends optimal overall order quantities to minimize waste and reduce costs. The model improves over time as more data is collected, helping restaurants make smarter inventory decisions.

## Features
- Predicts total daily food waste.
- Suggests optimal overall order quantities.
- Generates simple daily reports for restaurant managers.
- Continuously improves predictions with new data.

## How It Works
1. Collect historical sales data, weather data, and local event information.
2. Clean and preprocess the data.
3. Train a machine learning model to predict daily food waste.
4. Generate reports and recommendations based on the predictions.
5. Update the model over time with new data to improve accuracy.

## How to Run

1.Install dependencies

pip install -r requirements.txt

2.Prepare your data

Place your CSV files for sales, weather, and events in the data/ folder.

3.Run the prediction script

python app.py

View the output

The system will generate a report in reports/ showing predicted daily waste and recommended order quantities.

## Requirements

Python 3.8+

pandas

scikit-learn

matplotlib / seaborn (optional for visualizations)