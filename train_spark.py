import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

print("1. Initializing PySpark Cluster (Local Mode)...")
# This creates a local Spark instance using all available CPU cores
spark = SparkSession.builder \
    .appName("DiabeticReadmission_BigData") \
    .master("local[*]") \
    .getOrCreate()

print("2. Reading Data using Distributed Spark engine...")
# Spark reads the CSV using parallel processing
spark_df = spark.read.csv("diabetic_data.csv", header=True, inferSchema=True)
print(f"Data lines loaded via Spark: {spark_df.count()}")

print("3. Performing Distributed Data Cleaning in Spark...")
# Drop columns with bad data or IDs (Distributed execution)
columns_to_drop = ['weight', 'payer_code', 'medical_specialty', 'encounter_id', 'patient_nbr']
spark_df = spark_df.drop(*columns_to_drop)

# Replace '?' with nulls and drop them
# For high-scale big data, we use Spark SQL functions instead of Pandas
for column in spark_df.columns:
    spark_df = spark_df.withColumn(column, when(col(column) == '?', None).otherwise(col(column)))
spark_df = spark_df.dropna()

print("4. Fetching Data back to Driver Node (Pandas) for ML...")
# Once Big Data processing/filtering is done on Spark, 
# we bring ONLY the clean subset back to purely train the XGBoost model.
df = spark_df.toPandas()

# Stop the Spark cluster now that we have clean data
spark.stop()

# --- Everything below this line is exactly how we had it previously ---
print("5. Formatting ML Target...")
X = df.drop('readmitted', axis=1)
y = df['readmitted'].apply(lambda x: 1 if x == '<30' else 0)

print("6. Encoding features...")
label_encoders = {}
for column_name in X.columns:
    if str(X[column_name].dtype) == 'object' or 'str' in str(X[column_name].dtype):
        le = LabelEncoder()
        X[column_name] = le.fit_transform(X[column_name].astype(str))
        label_encoders[column_name] = le
    X[column_name] = pd.to_numeric(X[column_name], errors='coerce').fillna(0)

X.fillna(0, inplace=True)
y = LabelEncoder().fit_transform(y.astype(str))

print("7. Training XGBoost...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Algorithm Accuracy: {accuracy * 100:.2f}%")

print("8. Saving the model to disk...")
with open("diabetic_xgboost_model.pkl", "wb") as f:
    pickle.dump({"model": model, "label_encoders": label_encoders, "columns": X.columns.tolist()}, f)

print("Finished successfully! ML Dashboard will use this new Spark-processed model.")