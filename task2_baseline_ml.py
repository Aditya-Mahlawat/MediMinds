#!/usr/bin/env python3
"""
🏥 MediMinds Healthcare Data Analysis
Task 2: Baseline ML Model Training (1 Hour)

Objective: Train a baseline ML model (e.g., Logistic Regression / Random Forest / XGBoost) 
to predict outcomes. Split dataset into train/test, train a simple classifier, 
evaluate using accuracy, precision, recall, F1-score.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

def main():
    print("🏥 MediMinds Healthcare Data Analysis")
    print("="*60)
    print("Task 2: Baseline ML Model Training")
    print("="*60)
    
    # Step 1: Load processed data from Task 1
    df = load_processed_data()
    
    if df is None:
        print("❌ Failed to load processed data. Please run Task 1 first.")
        return
    
    # Step 2: Prepare data for ML
    X, y = prepare_data_for_ml(df)
    
    # Step 3: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 4: Train baseline models
    models = train_baseline_models(X_train, y_train)
    
    # Step 5: Evaluate models
    evaluate_models(models, X_test, y_test)
    
    # Step 6: Summary
    task2_summary(models, X_test, y_test)

def load_processed_data():
    """Load the processed data from Task 1"""
    print("\n🔄 Loading processed data from Task 1...")
    
    try:
        df = pd.read_csv('processed_healthcare_data.csv')
        print(f"✅ Loaded processed data: {df.shape}")
        return df
    except FileNotFoundError:
        print("❌ Processed data file not found. Creating sample data...")
        return create_sample_data()

def create_sample_data():
    """Create sample data for demonstration if processed data not available"""
    print("🔄 Creating sample medical data for demonstration...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate realistic medical data
    ages = np.random.normal(45, 15, n_samples).astype(int)
    ages = np.clip(ages, 18, 85)
    
    df = pd.DataFrame({
        'Age': ages,
        'Gender': np.random.choice([0, 1], n_samples, p=[0.48, 0.52]),
        'BloodPressure': np.random.normal(120, 15, n_samples).astype(int),
        'HeartRate': np.random.normal(75, 10, n_samples).astype(int),
        'Temperature': np.random.normal(98.6, 0.5, n_samples),
        'BMI': np.random.normal(25, 5, n_samples),
        'Cholesterol': np.random.normal(200, 30, n_samples).astype(int),
        'Diagnosis': np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.2, 0.15, 0.05])
    })
    
    print("✅ Sample data created for demonstration")
    return df

def prepare_data_for_ml(df):
    """Prepare data for machine learning"""
    print("\n" + "="*60)
    print("🔄 TASK 2.1: DATA PREPARATION FOR ML")
    print("="*60)
    
    # Check if we have a target variable
    if 'Diagnosis' in df.columns:
        # Use Diagnosis as target variable
        X = df.drop('Diagnosis', axis=1)
        y = df['Diagnosis']
        print(f"✅ Using 'Diagnosis' as target variable")
    else:
        # Create a synthetic target variable for demonstration
        print("🔄 Creating synthetic target variable...")
        X = df.copy()
        # Create a binary classification problem
        y = (X.iloc[:, 0] > X.iloc[:, 0].median()).astype(int)
        print(f"✅ Created binary target variable")
    
    print(f"\n📊 Data Preparation Summary:")
    print(f"   • Features (X): {X.shape}")
    print(f"   • Target (y): {y.shape}")
    print(f"   • Feature names: {list(X.columns)}")
    print(f"   • Target distribution:")
    print(y.value_counts().sort_index())
    
    return X, y

def split_data(X, y):
    """Split data into train and test sets"""
    print("\n" + "="*60)
    print("🔄 TASK 2.2: DATA SPLITTING")
    print("="*60)
    
    # Split data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✅ Data split completed:")
    print(f"   • Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"   • Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    print(f"   • Features: {X_train.shape[1]}")
    
    print(f"\n📊 Target distribution in splits:")
    print(f"   • Train set: {y_train.value_counts().sort_index().to_dict()}")
    print(f"   • Test set: {y_test.value_counts().sort_index().to_dict()}")
    
    return X_train, X_test, y_train, y_test

def train_baseline_models(X_train, y_train):
    """Train baseline machine learning models"""
    print("\n" + "="*60)
    print("🔄 TASK 2.3: BASELINE MODEL TRAINING")
    print("="*60)
    
    models = {}
    
    # 1. Logistic Regression
    print("\n1️⃣ Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    models['Logistic Regression'] = lr_model
    print("   ✅ Logistic Regression trained successfully")
    
    # 2. Random Forest
    print("\n2️⃣ Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model
    print("   ✅ Random Forest trained successfully")
    
    print(f"\n✅ All baseline models trained successfully!")
    print(f"   • Models trained: {list(models.keys())}")
    
    return models

def evaluate_models(models, X_test, y_test):
    """Evaluate all trained models"""
    print("\n" + "="*60)
    print("🔄 TASK 2.4: MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n📊 Evaluating {name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': y_pred
        }
        
        print(f"   • Accuracy: {accuracy:.4f}")
        print(f"   • Precision: {precision:.4f}")
        print(f"   • Recall: {recall:.4f}")
        print(f"   • F1-Score: {f1:.4f}")
    
    # Create comparison visualization
    create_model_comparison_plot(results)
    
    # Create confusion matrices
    create_confusion_matrices(models, X_test, y_test)
    
    return results

def create_model_comparison_plot(results):
    """Create a comparison plot of model performance"""
    print("\n📈 Creating model comparison visualization...")
    
    # Prepare data for plotting
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(results.keys())
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    for i, model_name in enumerate(model_names):
        values = [results[model_name][metric] for metric in metrics]
        ax.bar(x + i*width, values, width, label=model_name, alpha=0.8)
    
    ax.set_xlabel('Metrics', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Baseline Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, model_name in enumerate(model_names):
        for j, metric in enumerate(metrics):
            value = results[model_name][metric]
            ax.text(j + i*width, value + 0.01, f'{value:.3f}', 
                   ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_confusion_matrices(models, X_test, y_test):
    """Create confusion matrices for all models"""
    print("\n📊 Creating confusion matrices...")
    
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Class 0', 'Class 1', 'Class 2', 'Class 3'][:len(cm)],
                   yticklabels=['Class 0', 'Class 1', 'Class 2', 'Class 3'][:len(cm)],
                   ax=axes[i])
        axes[i].set_title(f'{name}\nConfusion Matrix', fontweight='bold')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()

def task2_summary(models, X_test, y_test):
    """Task 2 completion summary"""
    print("\n" + "="*60)
    print("✅ TASK 2 COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📋 Task 2 Summary:")
    print("   ✓ Data loaded and prepared for ML")
    print("   ✓ Train/test split completed (80/20)")
    print("   ✓ Baseline models trained (Logistic Regression, Random Forest)")
    print("   ✓ Model evaluation completed")
    print("   ✓ Performance metrics calculated")
    print("   ✓ Visualizations created")
    
    # Find best model
    best_model = None
    best_f1 = 0
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted')
        if f1 > best_f1:
            best_f1 = f1
            best_model = name
    
    print(f"\n🏆 Best Performing Model: {best_model}")
    print(f"   • F1-Score: {best_f1:.4f}")
    
    print(f"\n📊 Final Results:")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        print(f"   • {name}: Accuracy={accuracy:.4f}, F1={f1:.4f}")
    
    print("\n🚀 Ready for Task 3: Model Improvement & Optimization!")
    print("   Next steps:")
    print("   • Apply GridSearchCV / RandomSearchCV")
    print("   • Try feature selection")
    print("   • Report improved metrics vs baseline")
    
    # Save best model for next task
    import joblib
    best_model_obj = models[best_model]
    joblib.dump(best_model_obj, 'best_baseline_model.pkl')
    print(f"\n💾 Best model saved to 'best_baseline_model.pkl'")

if __name__ == "__main__":
    main()
