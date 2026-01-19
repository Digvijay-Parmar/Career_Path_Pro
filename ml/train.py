import pandas as pd
import xgboost as xgb
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Setup Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Load the PROCESSED data we created in step 1
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'placement_model.pkl')
PLOT_PATH = os.path.join(BASE_DIR, '..', 'outputs', 'feature_importance.png')

def train_model():
    # 2. Load Data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Processed data not found at {DATA_PATH}. Run preprocess.py first.")
    
    df = pd.read_csv(DATA_PATH)

    # 3. Split Data
    X = df.drop(columns=['Placement'])
    y = df['Placement']
    
    # Using 80-20 split as recommended in the guide [cite: 28]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Initialize and Train XGBoost
    # Hyperparameters selected based on the assignment guide [cite: 49]
    model = xgb.XGBClassifier(
        n_estimators=100,      # Number of trees (range 50-500)
        learning_rate=0.1,     # Step size (range 0.01-0.3)
        max_depth=3,           # Tree depth (range 3-10)
        eval_metric='logloss'
    )
    
    print("Training model...")
    model.fit(X_train, y_train)

    # 5. Evaluate Model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n[RESULTS] Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 6. Save the Model
    # Saving to ml/models/placement_model.pkl as required [cite: 36, 40]
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"[SUCCESS] Model saved to {MODEL_PATH}")

   # 7. Generate and Save Feature Importance Plot
    # We increase the figure size and use tight_layout to fix the cut-off text
    plt.figure(figsize=(12, 8)) # Increased size for better visibility
    xgb.plot_importance(model, importance_type='weight')
    plt.title('Feature Importance')
    
    # FIX: This line prevents the y-axis labels from being cut off
    plt.tight_layout()
    
    # Ensure 'outputs' directory exists before saving
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    plt.savefig(PLOT_PATH)
    print(f"[SUCCESS] Feature importance plot saved to {PLOT_PATH}")

if __name__ == "__main__":
    train_model()