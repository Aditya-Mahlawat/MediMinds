#!/usr/bin/env python3
"""
🏥 MediMinds Healthcare Data Analysis
Task 1: Data Preprocessing & Exploration (1 Hour)

Objective: Load the dataset, clean it (handle missing values, normalize), 
and perform basic EDA (class distribution, correlations).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
import kagglehub
import os

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

def main():
    print("🏥 MediMinds Healthcare Data Analysis")
    print("="*60)
    print("Task 1: Data Preprocessing & Exploration")
    print("="*60)
    
    # Step 1: Import libraries
    print("\n✅ Libraries imported successfully!")
    
    # Step 2: Load data
    df = load_data()
    
    if df is None:
        print("❌ Failed to load data. Exiting.")
        return
    
    # Step 3: Initial exploration
    initial_exploration(df)
    
    # Step 4: Data preprocessing
    df_clean = preprocess_healthcare(df)
    
    # Step 5: EDA
    healthcare_eda(df_clean)
    
    # Step 6: Summary
    task1_summary(df_clean)

def load_data():
    """Load data from Kaggle or create sample data"""
    print("\n🔄 Loading dataset from Kaggle...")
    
    try:
        # Download dataset from Kaggle
        path = kagglehub.dataset_download("imtkaggleteam/synthetic-medical-dataset")
        print(f"✅ Dataset downloaded to: {path}")
        
        # List available files
        print("\n📁 Available files:")
        for file in os.listdir(path):
            print(f"  📄 {file}")
        
        # Load the first CSV file found
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            df = pd.read_csv(os.path.join(path, csv_files[0]))
            print(f"\n✅ Loaded dataset: {csv_files[0]}")
            print(f"📊 Dataset shape: {df.shape}")
            return df
        else:
            print("\n❌ No CSV files found in the dataset")
            return None
            
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("🔄 Creating sample medical data for demonstration...")
        
        # Create realistic sample medical data
        np.random.seed(42)
        n_samples = 1000
        
        # Generate realistic medical data
        ages = np.random.normal(45, 15, n_samples).astype(int)
        ages = np.clip(ages, 18, 85)
        
        df = pd.DataFrame({
            'PatientID': range(1, n_samples + 1),
            'Age': ages,
            'Gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.48, 0.52]),
            'BloodPressure': np.random.normal(120, 15, n_samples).astype(int),
            'HeartRate': np.random.normal(75, 10, n_samples).astype(int),
            'Temperature': np.random.normal(98.6, 0.5, n_samples),
            'BMI': np.random.normal(25, 5, n_samples),
            'Cholesterol': np.random.normal(200, 30, n_samples).astype(int),
            'Diagnosis': np.random.choice(['Healthy', 'Hypertension', 'Diabetes', 'Heart Disease'], 
                                         n_samples, p=[0.6, 0.2, 0.15, 0.05]),
            'LastAppointment': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
            'AppointmentDate': pd.date_range('2024-01-01', periods=n_samples, freq='D'),
            'AppointmentTime': [f"{np.random.randint(8, 18):02d}:{np.random.randint(0, 60):02d}" for _ in range(n_samples)]
        })
        
        # Add some missing values for realistic data
        missing_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False)
        df.loc[missing_indices, 'BMI'] = np.nan
        
        print("✅ Sample medical data created for demonstration")
        print(f"📊 Sample data shape: {df.shape}")
        return df

def initial_exploration(df):
    """Perform initial data exploration"""
    print("\n" + "="*60)
    print("📊 TASK 1.2: INITIAL DATA EXPLORATION")
    print("="*60)
    
    print(f"\n📋 Dataset Overview:")
    print(f"   • Shape: {df.shape}")
    print(f"   • Rows: {df.shape[0]:,}")
    print(f"   • Columns: {df.shape[1]}")
    
    print(f"\n📋 Column Names:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col}")
    
    print(f"\n📊 Data Types:")
    print(df.dtypes)
    
    print(f"\n🔍 Missing Values Analysis:")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_data,
        'Missing Percentage': missing_percent
    })
    missing_with_values = missing_df[missing_df['Missing Count'] > 0]
    if len(missing_with_values) > 0:
        print(missing_with_values)
    else:
        print("   No missing values found!")
    
    print(f"\n📈 Basic Statistics:")
    print(df.describe())
    
    print(f"\n📋 First 5 rows:")
    print(df.head())

def preprocess_healthcare(df):
    """Comprehensive data preprocessing function for healthcare data"""
    print("\n" + "="*60)
    print("🔄 TASK 1.3: DATA PREPROCESSING")
    print("="*60)
    
    df = df.copy()
    
    print(f"\n🔄 Starting data preprocessing...")
    print(f"   Original shape: {df.shape}")
    
    # Step 1: Handle missing values
    print("\n1️⃣ Handling missing values...")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"   • {col}: Filled {df[col].isnull().sum()} missing values with median")
            elif df[col].dtype == 'object':
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"   • {col}: Filled {df[col].isnull().sum()} missing values with mode")

    # Step 2: Create date features
    print("\n2️⃣ Creating date features...")
    if 'LastAppointment' in df.columns:
        df['LastAppointment'] = pd.to_datetime(df['LastAppointment'], errors='coerce')
        df['LastAppt_Year'] = df['LastAppointment'].dt.year
        df['LastAppt_Month'] = df['LastAppointment'].dt.month
        df['LastAppt_Weekday'] = df['LastAppointment'].dt.weekday
        print(f"   • Created 3 features from LastAppointment")

    if 'AppointmentDate' in df.columns:
        df['AppointmentDate'] = pd.to_datetime(df['AppointmentDate'], errors='coerce')
        df['Appt_Year'] = df['AppointmentDate'].dt.year
        df['Appt_Month'] = df['AppointmentDate'].dt.month
        df['Appt_Weekday'] = df['AppointmentDate'].dt.weekday
        print(f"   • Created 3 features from AppointmentDate")

    if 'AppointmentTime' in df.columns:
        df['AppointmentTime'] = pd.to_datetime(df['AppointmentTime'], format='%H:%M', errors='coerce')
        df['Appt_Hour'] = df['AppointmentTime'].dt.hour
        print(f"   • Created 1 feature from AppointmentTime")

    # Step 3: Drop identifier columns
    print("\n3️⃣ Dropping identifier columns...")
    drop_cols = ['PatientID', 'PatientName', 'DoctorName', 'LastAppointment', 'AppointmentDate', 'AppointmentTime']
    original_cols = len(df.columns)
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True, errors='ignore')
    print(f"   • Dropped {original_cols - len(df.columns)} identifier columns")
    
    # Step 4: Encode categorical variables
    print("\n4️⃣ Encoding categorical variables...")
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        le = LabelEncoder()
        for col in cat_cols:
            df[col] = le.fit_transform(df[col])
            print(f"   • Encoded {col}: {len(le.classes_)} categories")
    else:
        print("   • No categorical variables to encode")
    
    # Step 5: Normalize numeric features
    print("\n5️⃣ Normalizing numeric features...")
    num_cols = df.select_dtypes(include=['int64','float64']).columns
    if len(num_cols) > 0:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        print(f"   • Normalized {len(num_cols)} numeric features using StandardScaler")
    else:
        print("   • No numeric variables to normalize")

    print(f"\n✅ Preprocessing complete!")
    print(f"   Final shape: {df.shape}")
    print(f"   Features: {list(df.columns)}")
    
    return df

def healthcare_eda(df):
    """Comprehensive EDA for healthcare data"""
    print("\n" + "="*60)
    print("📊 TASK 1.4: EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print(f"\n📊 Dataset Overview:")
    print(f"   • Shape: {df.shape}")
    print(f"   • Missing Values: {df.isnull().sum().sum()}")
    print(f"   • Data Types: {df.dtypes.unique()}")

    # 1. Correlation Analysis
    print("\n📈 1. Correlation Analysis...")
    plt.figure(figsize=(12, 10))
    correlation_matrix = df.corr(numeric_only=True)
    sns.heatmap(correlation_matrix, 
                cmap="coolwarm", 
                center=0, 
                annot=True, 
                fmt='.2f',
                square=True,
                cbar_kws={"shrink": .8})
    plt.title("Feature Correlation Heatmap", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Feature Distributions
    print("\n📊 2. Feature Distributions...")
    numeric_cols = df.select_dtypes(include=['int64','float64']).columns
    n_cols = len(numeric_cols)
    
    if n_cols > 0:
        fig, axes = plt.subplots(2, (n_cols+1)//2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols):
            axes[i].hist(df[col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'{col} Distribution', fontweight='bold')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle("Feature Distributions", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 3. Class Distribution (if target exists)
    if 'Diagnosis' in df.columns:
        print("\n📊 3. Class Distribution Analysis...")
        
        # Create a figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        diagnosis_counts = df['Diagnosis'].value_counts()
        bars = ax1.bar(diagnosis_counts.index, diagnosis_counts.values, 
                      color=['lightgreen', 'lightcoral', 'lightblue', 'gold'])
        ax1.set_title('Diagnosis Class Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Diagnosis')
        ax1.set_ylabel('Count')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 10,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        ax2.pie(diagnosis_counts.values, labels=diagnosis_counts.index, autopct='%1.1f%%',
               colors=['lightgreen', 'lightcoral', 'lightblue', 'gold'], startangle=90)
        ax2.set_title('Diagnosis Class Proportions', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\n📋 Class Distribution Summary:")
        for diagnosis, count in diagnosis_counts.items():
            percentage = (count / len(df)) * 100
            print(f"   • {diagnosis}: {count} ({percentage:.1f}%)")
    
    # 4. Summary Statistics
    print("\n📊 4. Summary Statistics:")
    print(df.describe())

def task1_summary(df_clean):
    """Task 1 completion summary"""
    print("\n" + "="*60)
    print("✅ TASK 1 COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📋 Task 1 Summary:")
    print("   ✓ Data loaded from Kaggle (or sample data created)")
    print("   ✓ Initial data exploration completed")
    print("   ✓ Missing values handled")
    print("   ✓ Date features created")
    print("   ✓ Identifier columns dropped")
    print("   ✓ Categorical variables encoded")
    print("   ✓ Numeric features normalized")
    print("   ✓ Correlation analysis performed")
    print("   ✓ Feature distributions visualized")
    print("   ✓ Class distribution analyzed")
    
    print(f"\n📊 Final Dataset Info:")
    print(f"   • Shape: {df_clean.shape}")
    print(f"   • Features: {len(df_clean.columns)}")
    print(f"   • Samples: {len(df_clean)}")
    print(f"   • Ready for ML: {'Yes' if df_clean.isnull().sum().sum() == 0 else 'No'}")
    
    print("\n🚀 Ready for Task 2: Baseline ML Model Training!")
    print("   Next steps:")
    print("   • Split data into train/test sets")
    print("   • Train baseline classifier (Logistic Regression/Random Forest)")
    print("   • Evaluate using accuracy, precision, recall, F1-score")
    
    # Save processed data for next task
    df_clean.to_csv('processed_healthcare_data.csv', index=False)
    print(f"\n💾 Processed data saved to 'processed_healthcare_data.csv'")

if __name__ == "__main__":
    main()
