import joblib
import pandas as pd
import os

# 1. Setup Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'placement_model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')

def predict_placement(student_data):
    # 2. Load Model and Encoders
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError("Model or Encoders not found. Run train.py first.")
    
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)
    
    # 3. Prepare the Input Data
    # Convert dictionary to DataFrame
    df = pd.DataFrame([student_data])
    
    # Encode categorical columns using the saved encoders
    # This automatically converts "Yes" -> 1, "No" -> 0
    if 'Internship_Experience' in df.columns:
        le = encoders['Internship_Experience']
        # Handle potential unknown labels safely
        try:
            df['Internship_Experience'] = le.transform(df['Internship_Experience'])
        except ValueError:
             print("Warning: Unknown value for Internship_Experience. Defaulting to 0.")
             df['Internship_Experience'] = 0

   
    feature_order = [
        'IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 
        'Internship_Experience', 'Extra_Curricular_Score', 
        'Communication_Skills', 'Projects_Completed'
    ]
    
    # Select and reorder columns
    df = df[feature_order]

    # 4. Make Prediction
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    # 5. Output Result
    result = "PLACED" if prediction == 1 else "NOT PLACED"
    confidence = probability[1] if prediction == 1 else probability[0]
    
    return result, confidence

if __name__ == "__main__":
    # --- TEST CASE ---
  
    new_student = {
        'IQ': 115,
        'Prev_Sem_Result': 7.5,
        'CGPA': 7.2,
        'Academic_Performance': 8,
        'Internship_Experience': 'Yes',  
        'Extra_Curricular_Score': 5,
        'Communication_Skills': 8,
        'Projects_Completed': 2
    }

    print("Analyzing student profile...")
    status, conf = predict_placement(new_student)
    
    print("\n" + "="*30)
    print(f" Prediction: {status}")
    print(f" Confidence: {conf*100:.2f}%")
    print("="*30)