import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import os

# 1. Setup Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'college_student_placement_dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed_data.csv')

def preprocess_data():
    # 2. Load Data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please check your folder structure.")
    
    df = pd.read_csv(DATA_PATH)
    print("[SUCCESS] Raw data loaded successfully.")

    # 3. Clean Data
    # Drop unnecessary ID column
    if 'College_ID' in df.columns:
        df.drop(columns=['College_ID'], inplace=True)

    # 4. Encode Categorical Columns ('Placement' and 'Internship_Experience')
    encoders = {}
    categorical_cols = ['Placement', 'Internship_Experience']

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col]) # Converts 'Yes'/'No' to 1/0
        encoders[col] = le
    
    # 5. Save the Encoders
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(encoders, MODEL_PATH)
    print(f"[SUCCESS] Label Encoders saved to {MODEL_PATH}")

    # 6. Save Processed Data for Training
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[SUCCESS] Processed data saved to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    preprocess_data()