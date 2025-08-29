# 🏥 MediMinds Healthcare AI

A comprehensive machine learning system for healthcare risk assessment and diagnostic insights, developed as part of a 5-hour hackathon challenge.

## 🎯 Project Overview

MediMinds Healthcare AI is a complete end-to-end machine learning pipeline that provides intelligent analysis and predictions for medical data. The system includes data preprocessing, model training, optimization, evaluation, and a user-friendly dashboard.

## 🏗️ Architecture

The project consists of **5 main tasks**, each designed to be completed in approximately **1 hour**:

### Task 1: Data Preprocessing & Exploration (1 Hour)
- **Objective**: Load the dataset, clean it (handle missing values, normalize), and perform basic EDA
- **Solution**: 
  - Use Pandas/Numpy to clean data
  - Apply normalization (StandardScaler/MinMaxScaler)
  - Visualize distributions with Matplotlib/Seaborn
- **File**: `task1_complete.py`

### Task 2: Baseline ML Model Training (1 Hour)
- **Objective**: Train a baseline ML model to predict outcomes
- **Solution**:
  - Split dataset into train/test
  - Train simple classifiers (Logistic Regression, Random Forest)
  - Evaluate using accuracy, precision, recall, F1-score
- **File**: `task2_baseline_ml.py`

### Task 3: Model Improvement & Optimization (1 Hour)
- **Objective**: Tune the model to improve performance
- **Solution**:
  - Apply GridSearchCV / RandomSearchCV
  - Try feature selection (remove low-importance features)
  - Report improved metrics vs baseline
- **File**: `task3_model_optimization.py`

### Task 4: Model Evaluation & Visualization (1 Hour)
- **Objective**: Evaluate the trained model using multiple metrics
- **Solution**:
  - Generate confusion matrix, ROC curve, precision-recall curve
  - Use sklearn.metrics for evaluation
  - Plot graphs with Matplotlib/Seaborn
- **File**: `task4_model_evaluation.py`

### Task 5: Visualization & Dashboard (1 Hour)
- **Objective**: Build a simple frontend to show predictions & insights
- **Solution**:
  - Input form for dataset features
  - Output prediction (e.g., "High Risk" or "Safe")
  - Add visualizations: bar charts, heatmaps, trend lines
- **File**: `task5_dashboard.py`

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Required packages (see `requirements.txt`)

### Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete workflow**:
   ```bash
   python run_all_tasks.py
   ```

4. **Launch the dashboard**:
   ```bash
   streamlit run task5_dashboard.py
   ```

## 📁 Project Structure

```
MediMinds/
├── task1_complete.py              # Data preprocessing & exploration
├── task2_baseline_ml.py           # Baseline model training
├── task3_model_optimization.py    # Model improvement & optimization
├── task4_model_evaluation.py      # Model evaluation & visualization
├── task5_dashboard.py             # Streamlit dashboard
├── run_all_tasks.py               # Master script to run all tasks
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── data.ipynb                     # Original notebook
├── kaggle_data_import.py          # Kaggle data import utility
└── healthcare_data_analysis.py    # Alternative analysis script
```

## 📊 Generated Files

After running all tasks, you'll have:

### Data Files
- `processed_healthcare_data.csv` - Cleaned and processed dataset
- `evaluation_results.json` - Model performance metrics

### Models
- `best_baseline_model.pkl` - Baseline machine learning model
- `best_improved_model.pkl` - Optimized machine learning model

### Visualizations
- `correlation_heatmap.png` - Feature correlation analysis
- `model_comparison.png` - Model performance comparison
- `confusion_matrices_comparison.png` - Confusion matrices
- `roc_curves_comparison.png` - ROC curves
- `precision_recall_curves.png` - Precision-recall curves
- `performance_dashboard.png` - Performance dashboard

## 🛠️ Technologies Used

- **Python**: Core programming language
- **Pandas & NumPy**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
- **Matplotlib & Seaborn**: Data visualization
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **KaggleHub**: Dataset access

## 📈 Models Implemented

- **Logistic Regression**: Linear classification model
- **Random Forest**: Ensemble learning model
- **Feature Selection**: Optimized feature set using SelectKBest
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV

## 🎯 Use Cases

- Patient risk assessment
- Disease prediction
- Healthcare analytics
- Medical decision support
- Clinical research

## 📱 Dashboard Features

The Streamlit dashboard includes:

### 🏠 Home Page
- Project overview and key features
- Quick performance metrics
- Recent visualizations

### 🔮 Prediction Page
- Interactive input form for patient data
- Real-time risk assessment
- Probability distributions
- Personalized recommendations

### 📊 Analytics Page
- Dataset overview and statistics
- Feature distribution analysis
- Correlation heatmaps
- Interactive visualizations

### 📈 Model Performance Page
- Performance metrics comparison
- Model improvement analysis
- Comprehensive evaluation visualizations

### ℹ️ About Page
- Project documentation
- Technology stack
- Architecture overview

## 🔧 Running Individual Tasks

You can run tasks individually:

```bash
# Task 1: Data preprocessing
python task1_complete.py

# Task 2: Baseline model training
python task2_baseline_ml.py

# Task 3: Model optimization
python task3_model_optimization.py

# Task 4: Model evaluation
python task4_model_evaluation.py

# Task 5: Dashboard
streamlit run task5_dashboard.py
```

## 📊 Performance Metrics

The system evaluates models using:
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification results

## 🎉 Hackathon Achievement

This project successfully demonstrates:
- ✅ Complete end-to-end ML pipeline
- ✅ Professional data preprocessing
- ✅ Multiple ML algorithms
- ✅ Hyperparameter optimization
- ✅ Comprehensive evaluation
- ✅ Interactive dashboard
- ✅ Production-ready code

## 🤝 Contributing

This project was developed for educational and demonstration purposes. Feel free to:
- Modify and extend the code
- Add new features
- Improve the models
- Enhance the dashboard

## 📝 License

This project is for educational and demonstration purposes.

## 👥 Team

Developed for the MediMinds hackathon challenge.

---

**🏥 MediMinds Healthcare AI** - Transforming healthcare with intelligent analytics and predictions.
