#!/usr/bin/env python3
"""
🏥 MediMinds Healthcare Data Analysis
Task 3: Model Improvement & Optimization (1 Hour)

Objective: Tune the model to improve performance using hyperparameter tuning or feature engineering.
Apply GridSearchCV / RandomSearchCV, try feature selection (remove low-importance features),
report improved metrics vs baseline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Ensure UTF-8 console output on Windows (emojis)
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')  # type: ignore[attr-defined]
except Exception:
    pass
os.environ.setdefault('PYTHONUTF8', '1')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

def main():
    print("🏥 MediMinds Healthcare Data Analysis")
    print("="*60)
    print("Task 3: Model Improvement & Optimization")
    print("="*60)
    
    # Step 1: Load data and baseline model
    X_train, X_test, y_train, y_test, baseline_model = load_data_and_baseline()
    
    if X_train is None:
        print("❌ Failed to load data. Please run Task 2 first.")
        return
    
    # Step 2: Feature Selection
    X_train_selected, X_test_selected, selected_features = perform_feature_selection(X_train, X_test, y_train)
    
    # Step 3: Hyperparameter Tuning
    best_models = perform_hyperparameter_tuning(X_train_selected, y_train)
    
    # Step 4: Evaluate Improved Models
    improved_results = evaluate_improved_models(best_models, X_test_selected, y_test, baseline_model, X_test)
    
    # Step 5: Compare with Baseline
    compare_with_baseline(improved_results, baseline_model, X_test, y_test)
    
    # Step 6: Summary
    task3_summary(improved_results, baseline_model, X_test, y_test, selected_features)

def load_data_and_baseline():
    """Load data and baseline model from previous tasks"""
    print("\n🔄 Loading data and baseline model...")
    
    try:
        # Load processed data
        df = pd.read_csv('processed_healthcare_data.csv')
        
        # Prepare data for ML
        if 'Diagnosis' in df.columns:
            X = df.drop('Diagnosis', axis=1)
            y = df['Diagnosis']
        else:
            X = df.copy()
            y = (X.iloc[:, 0] > X.iloc[:, 0].median()).astype(int)
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Load baseline model
        baseline_model = joblib.load('best_baseline_model.pkl')
        
        print(f"✅ Data loaded: {X_train.shape[0]} train, {X_test.shape[0]} test samples")
        print(f"✅ Baseline model loaded: {type(baseline_model).__name__}")
        
        return X_train, X_test, y_train, y_test, baseline_model
        
    except FileNotFoundError:
        print("❌ Required files not found. Creating sample data...")
        return create_sample_data()

def create_sample_data():
    """Create sample data for demonstration"""
    print("🔄 Creating sample medical data for demonstration...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate realistic medical data
    df = pd.DataFrame({
        'Age': np.random.normal(45, 15, n_samples).astype(int),
        'Gender': np.random.choice([0, 1], n_samples, p=[0.48, 0.52]),
        'BloodPressure': np.random.normal(120, 15, n_samples).astype(int),
        'HeartRate': np.random.normal(75, 10, n_samples).astype(int),
        'Temperature': np.random.normal(98.6, 0.5, n_samples),
        'BMI': np.random.normal(25, 5, n_samples),
        'Cholesterol': np.random.normal(200, 30, n_samples).astype(int),
        'Diagnosis': np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.2, 0.15, 0.05])
    })
    
    X = df.drop('Diagnosis', axis=1)
    y = df['Diagnosis']
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create baseline model
    baseline_model = RandomForestClassifier(n_estimators=100, random_state=42)
    baseline_model.fit(X_train, y_train)
    
    print("✅ Sample data and baseline model created")
    return X_train, X_test, y_train, y_test, baseline_model

def perform_feature_selection(X_train, X_test, y_train):
    """Perform feature selection to improve model performance"""
    print("\n" + "="*60)
    print("🔄 TASK 3.1: FEATURE SELECTION")
    print("="*60)
    
    print(f"Original features: {X_train.shape[1]}")
    
    # Method 1: SelectKBest with f_classif
    print("\n1️⃣ Performing SelectKBest feature selection...")
    k_best = SelectKBest(score_func=f_classif, k='all')
    k_best.fit(X_train, y_train)
    
    # Get feature scores
    feature_scores = pd.DataFrame({
        'Feature': X_train.columns,
        'Score': k_best.scores_
    }).sort_values('Score', ascending=False)
    
    print("Feature importance scores (SelectKBest):")
    for idx, row in feature_scores.head(10).iterrows():
        print(f"   • {row['Feature']}: {row['Score']:.4f}")
    
    # Select top features (keep 80% of original features)
    n_features = max(1, int(X_train.shape[1] * 0.8))
    selected_features = feature_scores.head(n_features)['Feature'].tolist()
    
    print(f"\nSelected {len(selected_features)} features out of {X_train.shape[1]}")
    print(f"Selected features: {selected_features}")
    
    # Apply feature selection
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]
    
    return X_train_selected, X_test_selected, selected_features

def perform_hyperparameter_tuning(X_train, y_train):
    """Perform hyperparameter tuning using GridSearchCV and RandomizedSearchCV"""
    print("\n" + "="*60)
    print("🔄 TASK 3.2: HYPERPARAMETER TUNING")
    print("="*60)
    
    best_models = {}
    
    # 1. Random Forest Optimization
    print("\n1️⃣ Optimizing Random Forest...")
    rf_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid,
        cv=5,
        scoring='f1_weighted',
        n_jobs=1,
        verbose=1
    )
    
    rf_grid.fit(X_train, y_train)
    best_models['Random Forest (Optimized)'] = rf_grid.best_estimator_
    
    print(f"   ✅ Best Random Forest parameters: {rf_grid.best_params_}")
    print(f"   ✅ Best CV score: {rf_grid.best_score_:.4f}")
    
    # 2. Logistic Regression Optimization
    print("\n2️⃣ Optimizing Logistic Regression...")
    lr_param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga']
    }
    
    lr_grid = GridSearchCV(
        LogisticRegression(random_state=42, max_iter=1000),
        lr_param_grid,
        cv=5,
        scoring='f1_weighted',
        n_jobs=1,
        verbose=1
    )
    
    lr_grid.fit(X_train, y_train)
    best_models['Logistic Regression (Optimized)'] = lr_grid.best_estimator_
    
    print(f"   ✅ Best Logistic Regression parameters: {lr_grid.best_params_}")
    print(f"   ✅ Best CV score: {lr_grid.best_score_:.4f}")
    
    # 3. Randomized Search for additional optimization
    print("\n3️⃣ Performing Randomized Search for Random Forest...")
    rf_random_param = {
        'n_estimators': [50, 100, 150, 200, 250],
        'max_depth': [None, 5, 10, 15, 20, 25, 30],
        'min_samples_split': [2, 3, 4, 5, 6, 7, 8, 9, 10],
        'min_samples_leaf': [1, 2, 3, 4, 5],
        'max_features': ['sqrt', 'log2', None]
    }
    
    rf_random = RandomizedSearchCV(
        RandomForestClassifier(random_state=42),
        rf_random_param,
        n_iter=20,
        cv=5,
        scoring='f1_weighted',
        n_jobs=1,
        random_state=42,
        verbose=1
    )
    
    rf_random.fit(X_train, y_train)
    best_models['Random Forest (Randomized)'] = rf_random.best_estimator_
    
    print(f"   ✅ Best Randomized Forest parameters: {rf_random.best_params_}")
    print(f"   ✅ Best CV score: {rf_random.best_score_:.4f}")
    
    return best_models

def evaluate_improved_models(best_models, X_test, y_test, baseline_model, X_test_original):
    """Evaluate the improved models"""
    print("\n" + "="*60)
    print("🔄 TASK 3.3: EVALUATING IMPROVED MODELS")
    print("="*60)
    
    results = {}
    
    # Evaluate baseline model on original features
    y_pred_baseline = baseline_model.predict(X_test_original)
    baseline_accuracy = accuracy_score(y_test, y_pred_baseline)
    baseline_f1 = f1_score(y_test, y_pred_baseline, average='weighted')
    
    print(f"\n📊 Baseline Model Performance (Original Features):")
    print(f"   • Accuracy: {baseline_accuracy:.4f}")
    print(f"   • F1-Score: {baseline_f1:.4f}")
    
    # Evaluate improved models
    for name, model in best_models.items():
        print(f"\n📊 Evaluating {name}...")
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': y_pred,
            'model': model,
            'improvement_accuracy': accuracy - baseline_accuracy,
            'improvement_f1': f1 - baseline_f1
        }
        
        print(f"   • Accuracy: {accuracy:.4f} ({accuracy - baseline_accuracy:+.4f})")
        print(f"   • Precision: {precision:.4f}")
        print(f"   • Recall: {recall:.4f}")
        print(f"   • F1-Score: {f1:.4f} ({f1 - baseline_f1:+.4f})")
    
    return results

def compare_with_baseline(improved_results, baseline_model, X_test, y_test):
    """Create comparison visualizations"""
    print("\n" + "="*60)
    print("🔄 TASK 3.4: COMPARISON WITH BASELINE")
    print("="*60)
    
    # Get baseline predictions
    y_pred_baseline = baseline_model.predict(X_test)
    baseline_accuracy = accuracy_score(y_test, y_pred_baseline)
    baseline_f1 = f1_score(y_test, y_pred_baseline, average='weighted')
    
    # Prepare data for plotting
    model_names = ['Baseline'] + list(improved_results.keys())
    accuracies = [baseline_accuracy] + [results['accuracy'] for results in improved_results.values()]
    f1_scores = [baseline_f1] + [results['f1'] for results in improved_results.values()]
    
    # Create comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Accuracy comparison
    bars1 = ax1.bar(model_names, accuracies, color=['red'] + ['green'] * len(improved_results), alpha=0.8)
    ax1.set_title('Model Accuracy Comparison', fontweight='bold')
    ax1.set_ylabel('Accuracy')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # F1-Score comparison
    bars2 = ax2.bar(model_names, f1_scores, color=['red'] + ['green'] * len(improved_results), alpha=0.8)
    ax2.set_title('Model F1-Score Comparison', fontweight='bold')
    ax2.set_ylabel('F1-Score')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_improvement_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create improvement summary
    print("\n📈 Improvement Summary:")
    for name, results in improved_results.items():
        print(f"   • {name}:")
        print(f"     - Accuracy improvement: {results['improvement_accuracy']:+.4f}")
        print(f"     - F1-Score improvement: {results['improvement_f1']:+.4f}")

def task3_summary(improved_results, baseline_model, X_test, y_test, selected_features):
    """Task 3 completion summary"""
    print("\n" + "="*60)
    print("✅ TASK 3 COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📋 Task 3 Summary:")
    print("   ✓ Feature selection completed")
    print("   ✓ Hyperparameter tuning performed (GridSearchCV & RandomizedSearchCV)")
    print("   ✓ Model optimization completed")
    print("   ✓ Performance comparison with baseline")
    print("   ✓ Improvement metrics calculated")
    
    # Find best improved model
    best_improved_model = None
    best_improvement = -1
    
    for name, results in improved_results.items():
        if results['improvement_f1'] > best_improvement:
            best_improvement = results['improvement_f1']
            best_improved_model = name
    
    print(f"\n🏆 Best Improved Model: {best_improved_model}")
    print(f"   • F1-Score improvement: {best_improvement:+.4f}")
    
    # Get baseline performance
    y_pred_baseline = baseline_model.predict(X_test)
    baseline_f1 = f1_score(y_test, y_pred_baseline, average='weighted')
    best_improved_f1 = improved_results[best_improved_model]['f1']
    
    print(f"\n📊 Performance Comparison:")
    print(f"   • Baseline F1-Score: {baseline_f1:.4f}")
    print(f"   • Best Improved F1-Score: {best_improved_f1:.4f}")
    print(f"   • Improvement: {best_improvement:+.4f} ({best_improvement/baseline_f1*100:+.1f}%)")
    
    print(f"\n🔧 Optimization Details:")
    print(f"   • Original features: {len(selected_features)}")
    print(f"   • Selected features: {selected_features}")
    print(f"   • Models optimized: {len(improved_results)}")
    
    print("\n🚀 Ready for Task 4: Model Evaluation & Visualization!")
    print("   Next steps:")
    print("   • Generate confusion matrix, ROC curve, precision-recall curve")
    print("   • Use sklearn.metrics for evaluation")
    print("   • Plot graphs with Matplotlib/Seaborn")
    
    # Save best improved model (actual estimator)
    best_model_obj = improved_results[best_improved_model]['model']
    joblib.dump(best_model_obj, 'best_improved_model.pkl')
    print(f"\n💾 Best improved model saved to 'best_improved_model.pkl'")

if __name__ == "__main__":
    main()
