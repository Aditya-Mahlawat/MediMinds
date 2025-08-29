import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
import kagglehub
import os

# Download and load the synthetic medical dataset from Kaggle
try:
    print("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("imtkaggleteam/synthetic-medical-dataset")
    print(f"Dataset downloaded to: {path}")
    
    # List available files
    print("Available files:")
    for file in os.listdir(path):
        print(f"  - {file}")
    
    # Load the first CSV file found
    csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
    if csv_files:
        df = pd.read_csv(os.path.join(path, csv_files[0]))
        print(f"Loaded dataset: {csv_files[0]}")
        print(f"Dataset shape: {df.shape}")
    else:
        print("No CSV files found in the dataset")
        df = None
        
except Exception as e:
    print(f"Error downloading dataset: {e}")
    print("Creating sample data for demonstration...")
    # Create sample data for demonstration
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'PatientID': range(1, n_samples + 1),
        'Age': np.random.randint(18, 80, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'BloodPressure': np.random.randint(90, 180, n_samples),
        'HeartRate': np.random.randint(60, 100, n_samples),
        'Temperature': np.random.normal(98.6, 1, n_samples),
        'Diagnosis': np.random.choice(['Healthy', 'Hypertension', 'Diabetes', 'Heart Disease'], n_samples),
        'LastAppointment': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
        'AppointmentDate': pd.date_range('2024-01-01', periods=n_samples, freq='D'),
        'AppointmentTime': [f"{np.random.randint(8, 18):02d}:{np.random.randint(0, 60):02d}" for _ in range(n_samples)]
    })
    print("Sample data created for demonstration")

def preprocess_healthcare(df):
    df = df.copy()
    
    # ---- Handle missing values ----
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            df[col].fillna(df[col].median(), inplace=True)
        elif df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)

    # ---- Date Features ----
    if 'LastAppointment' in df.columns:
        df['LastAppointment'] = pd.to_datetime(df['LastAppointment'], errors='coerce')
        df['LastAppt_Year'] = df['LastAppointment'].dt.year
        df['LastAppt_Month'] = df['LastAppointment'].dt.month
        df['LastAppt_Weekday'] = df['LastAppointment'].dt.weekday

    if 'AppointmentDate' in df.columns:
        df['AppointmentDate'] = pd.to_datetime(df['AppointmentDate'], errors='coerce')
        df['Appt_Year'] = df['AppointmentDate'].dt.year
        df['Appt_Month'] = df['AppointmentDate'].dt.month
        df['Appt_Weekday'] = df['AppointmentDate'].dt.weekday

    if 'AppointmentTime' in df.columns:
        df['AppointmentTime'] = pd.to_datetime(df['AppointmentTime'], format='%H:%M', errors='coerce')
        df['Appt_Hour'] = df['AppointmentTime'].dt.hour

    # ---- Drop identifiers ----
    drop_cols = ['PatientID', 'PatientName','DoctorName','LastAppointment','AppointmentDate','AppointmentTime']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True, errors='ignore')
    
    # ---- Encode categoricals ----
    cat_cols = df.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    
    # ---- Normalize numeric ----
    num_cols = df.select_dtypes(include=['int64','float64']).columns
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df

# -------------------
# EDA Visualization
# -------------------
def healthcare_eda(df):
    print("Shape:", df.shape)
    print("\nMissing:\n", df.isnull().sum())
    print("\nData Types:\n", df.dtypes)

    # Correlation heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.show()

    # Distribution of numeric features
    df.hist(figsize=(15,10), bins=30)
    plt.suptitle("Feature Distributions")
    plt.show()

# -------------------
# Process and Analyze Data
# -------------------
if df is not None:
    print("Original dataset info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    
    # Process the data
    df_clean = preprocess_healthcare(df)
    
    # Perform EDA
    healthcare_eda(df_clean)
else:
    print("No data available to process")
