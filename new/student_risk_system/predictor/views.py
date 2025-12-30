import os
import joblib
import json
import pandas as pd
from django.shortcuts import render
from django.conf import settings


# Path Configuration & Model Initialization


# Define paths for the pre-trained model and feature metadata
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'predictor/dropout_model.pkl')
JSON_PATH = os.path.join(BASE_DIR, 'predictor/feature_names.json')


try:
    model = joblib.load(MODEL_PATH)
    with open(JSON_PATH, 'r') as f:
        feature_names = json.load(f)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")


#  Prediction Logic (View Function)


def predict_dropout(request):
    """
    Handles student data input, processes it, and returns the dropout risk prediction.
    """
    result = None
    probability = None
    risk_color = "text-success"  # Default class for safe status

    if request.method == 'POST':
        try:
      
            # Input Extraction
          
            # Extracting specific features from the form request.
            # Default values are provided to handle missing inputs gracefully.
            
            input_data = {
                'Age at enrollment': float(request.POST.get('Age at enrollment', 20)),
                'Curricular units 2nd sem (approved)': float(request.POST.get('units_approved', 0)),
                'Curricular units 2nd sem (grade)': float(request.POST.get('units_grade', 0)),
                'Tuition fees up to date': int(request.POST.get('tuition_fees', 1)),
                'Scholarship holder': int(request.POST.get('scholarship', 0)),
                'Debtor': int(request.POST.get('debtor', 0)),
                'Gender': int(request.POST.get('gender', 1)),
                'Displaced': int(request.POST.get('displaced', 0)),
            }

     
            #  Data Preparation
  
            # Initialize a DataFrame with all required model features set to 0
            df_input = pd.DataFrame(0, index=[0], columns=feature_names)

            # Map user input to the DataFrame columns
            for col, val in input_data.items():
                if col in df_input.columns:
                    df_input[col] = val


            #  Model Inference
 
            prediction = model.predict(df_input)[0]       # Returns 0 (Safe) or 1 (Dropout)
            prob = model.predict_proba(df_input)[0][1]    # Returns probability of class 1


            #  Result Formatting

            probability = round(prob * 100, 2)

            if prediction == 1:
                result = "High Risk of Dropout 🚨"
                risk_color = "text-danger"  # Red for high risk
            else:
                result = "Student is Safe (Graduate/Enrolled) ✅"
                risk_color = "text-success"  # Green for safe

        except Exception as e:
            result = f"Error processing request: {str(e)}"
            risk_color = "text-warning"

    # Render the template with results
    return render(request, 'predictor/home.html', {
        'result': result,
        'probability': probability,
        'risk_color': risk_color
    })