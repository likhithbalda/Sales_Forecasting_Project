from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from datetime import datetime
import os

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("home.html")

@app.route('/predict', methods=['POST', 'GET'])
def result():
    # Collect form inputs
    item_weight = float(request.form['item_weight'])
    item_fat_content = float(request.form['item_fat_content1'])
    item_visibility = float(request.form['item_visibility'])
    item_type = float(request.form['item_type'])
    item_mrp = float(request.form['item_mrp'])
    outlet_establishment_year = float(request.form['outlet_establishment_year'])
    outlet_size = float(request.form['outlet_size'])
    outlet_location_type = float(request.form['outlet_location_type'])
    outlet_type = float(request.form['outlet_type'])

    X = np.array([[item_weight, item_fat_content, item_visibility, item_type, item_mrp,
                   outlet_establishment_year, outlet_size, outlet_location_type, outlet_type]])

    # Load scaler and model
    scaler_path = r'C:\new\BigMart-Sales-Prediction-With-Deployment\models\sc.sav'
    sc = joblib.load(scaler_path)
    X_std = sc.transform(X)

    model_path = r'C:\new\BigMart-Sales-Prediction-With-Deployment\models\lr.sav'
    model = joblib.load(model_path)

    Y_pred = model.predict(X_std)
    prediction = float(Y_pred[0])

    # Prepare data to write
    data = {
        'item_weight': [item_weight],
        'item_fat_content': [item_fat_content],
        'item_visibility': [item_visibility],
        'item_type': [item_type],
        'item_mrp': [item_mrp],
        'outlet_establishment_year': [outlet_establishment_year],
        'outlet_size': [outlet_size],
        'outlet_location_type': [outlet_location_type],
        'outlet_type': [outlet_type],
        'prediction': [prediction],
        'timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    }

    df = pd.DataFrame(data)
    excel_file = r'C:\new\BigMart-Sales-Prediction-With-Deployment\sales_pred.xlsx'
    sheet_name = 'User_Predictions'

    if os.path.exists(excel_file):
        book = load_workbook(excel_file)

        with pd.ExcelWriter(excel_file, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
            # Identify start row correctly
            if sheet_name in book.sheetnames:
                sheet = book[sheet_name]
                start_row = sheet.max_row
            else:
                start_row = 0

            df.to_excel(writer, sheet_name=sheet_name, index=False, header=start_row == 0, startrow=start_row)
    else:
    # If file doesn't exist, create it
        df.to_excel(excel_file, index=False, sheet_name=sheet_name)

    return jsonify({'Prediction': round(prediction, 2)})

if __name__ == "__main__":
    app.run(debug=True, port=9457)
