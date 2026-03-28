import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

print("Loading dataset...")
df = pd.read_csv("diabetic_data.csv")
df.replace('?', np.nan, inplace=True)
# Keep everything except target
X = df.drop('readmitted', axis=1)
y = df['readmitted']

for col in X.columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

y = LabelEncoder().fit_transform(y.astype(str))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

model = xgb.XGBClassifier(n_estimators=300, max_depth=10, learning_rate=0.1, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
