import pandas as pd
import os 
df = pd.read_csv('../data/college_student_placement_dataset.csv')
df['Placement'] = df['Placement'].map({'Yes': 1, 'No': 0})
df[' Internship_Experience'] = df['Internship_Experience'].map({'Yes': 1, 'No': 0})
df.drop(columns=['College_ID'], inplace=True)
print(df.head())