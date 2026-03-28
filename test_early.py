import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("diabetic_data.csv")
df['readmitted'] = df['readmitted'].apply(lambda x: 1 if x == '<30' else 0)

X = df.drop('readmitted', axis=1)
y = df['readmitted']

for col in X.columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"Less than 30 Days Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
