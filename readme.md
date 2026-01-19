# Project Documentation: Student Placement Prediction

## 1. Project Overview
This project implements an end-to-end Machine Learning pipeline to predict student placement likelihood based on academic and extracurricular metrics. The system uses an **XGBoost Classifier** trained on a dataset of college student records.

## 2. Hyperparameter Choices
I chose the **XGBoost Classifier** because it efficiently handles the non-linear relationships (like strict thresholds) found in our dataset.

* **`n_estimators=100`**: Set to 100 boosting rounds. This provides enough iterations for the model to learn errors without taking too long to train. It falls within the typical range of 50-500.
* **`max_depth=3`**: A shallow depth was chosen to prevent overfitting. Since the dataset rules are simple (synthetic), a deeper tree is unnecessary. This is at the lower end of the recommended 3-10 range.
* **`learning_rate=0.1`**: A standard starting rate that ensures the model converges steadily without oscillating. It fits the 0.01-0.3 guideline.

## 3. Performance Metrics
The model was evaluated on a 20% held-out test set.

* **Accuracy:** 1.00 (100%)
* **Precision:** 1.00
* **Recall:** 1.00
* **F1-Score:** 1.00

> **Note:** The perfect scores strongly suggest the dataset is synthetic, governed by strict logic (e.g., "If IQ > X, then Placed") rather than complex human behavior.

## 4. Key Findings (Feature Importance)
The feature importance analysis (visualized in `outputs/feature_importance.png`) revealed:

* **IQ:** The most dominant factor in determining placement.
* **CGPA:** The second most critical academic metric.
* **Communication Skills:** Significant, but secondary to raw intelligence metrics in this specific dataset.

## 5. Implementation Details

* **Preprocessing:** Created `ml/preprocess.py` to clean data and save a `LabelEncoder`. This ensures "Yes/No" inputs are handled consistently during training and prediction.
* **Training:** Developed `ml/train.py` to train the model, evaluate metrics, and automatically save the model (`.pkl`) and importance plot.
* **Prediction:** Built `ml/predict.py` to load the saved artifacts and generate predictions for new student profiles.