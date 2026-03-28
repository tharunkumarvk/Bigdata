# Hadoop & Hive Integration Guide for Diabetic Readmission Project

Integrating Hadoop and Apache Hive into this project transforms it from a single-machine script into an enterprise-ready Big Data workflow. Here is the step-by-step architecture and implementation plan.

## The Big Data Architecture

Instead of Pandas reading a local CSV:
1. **HDFS (Hadoop Distributed File System)**: Acts as your scalable storage layer. The raw `.csv` data is dumped into HDFS.
2. **Apache Hive**: Sits on top of HDFS, acting as a Data Warehouse. You create tables in Hive to structure the CSV data and run distributed SQL queries to clean it.
3. **Python (PyHive/PySpark)**: Connects to the Hive server, executes an SQL query to grab only the *clean, relevant* subset of data, and pulls it into Python for the XGBoost ML training.

---

## Step 1: Store Data in Hadoop (HDFS)
First, the CSV must be loaded into the distributed file system. From your Hadoop terminal/command line:

```bash
# Create a directory in HDFS for the medical data
hdfs dfs -mkdir -p /user/healthcare/diabetes

# Upload the local CSV file into HDFS
hdfs dfs -put diabetic_data.csv /user/healthcare/diabetes/
```

---

## Step 2: Create a Hive Table
Open the Hive CLI or Beeline and create an external table that points to the CSV in HDFS. Hive will apply a schema to the raw text.

```sql
CREATE EXTERNAL TABLE IF NOT EXISTS diabetes_raw (
    encounter_id INT,
    patient_nbr INT,
    race STRING,
    gender STRING,
    age STRING,
    weight STRING,
    admission_type_id INT,
    discharge_disposition_id INT,
    admission_source_id INT,
    time_in_hospital INT,
    -- ... (other columns) ...
    readmitted STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/healthcare/diabetes/'
tblproperties ("skip.header.line.count"="1");
```

---

## Step 3: Python Integration (In your train.py)
To connect your existing Python environment to Hive, you'll need the `pyhive` module.

Install the required library in your Python environment:
```powershell
pip install pyhive thrift sasl
```

Now, replace the `pandas.read_csv()` part of your `train.py` with a Hive connection:

```python
import pandas as pd
from pyhive import hive

print("Connecting to Hive Data Warehouse...")
# Connect to your Hive Server 2 (Replace with your actual Hadoop IP/Port)
conn = hive.Connection(host="192.168.1.100", port=10000, username="hadoop")

# Write an SQL query that does the initial data filtering via Hive's MapReduce/Tez engine
# This offloads the heavy lifting from Pandas to the Hadoop cluster
query = """
    SELECT 
        race, gender, age, admission_type_id, discharge_disposition_id,
        time_in_hospital, num_lab_procedures, num_procedures,
        num_medications, number_outpatient, number_emergency,
        number_inpatient, number_diagnoses, max_glu_serum,
        A1Cresult, metformin, repaglinide, nateglinide,
        change, diabetesMed, readmitted
    FROM diabetes_raw
    WHERE gender != 'Unknown/Invalid' 
"""

print("Executing distributed query on Hadoop...")
# Pandas will execute the query on Hive, and ingest the clean result
df = pd.read_sql(query, conn)

print("Data loaded from Hive. Shape:", df.shape)

# ---> From here, the rest of your label encoding and XGBoost training code remains EXACTLY the same! <---
```

## Why do this? 
By doing this, your Python script no longer has to load a massive file into its RAM just to drop columns or filter bad rows. Hive distributes that SQL query across the Hadoop cluster, filtering the data using MapReduce/Tez, and returns only the lightweight, strictly necessary rows directly to your Python process for ML training.
