#!/usr/bin/env python3
"""
🏥 MediMinds Healthcare Data Analysis
Task 5: Visualization & Dashboard (1 Hour)

Objective: Build a simple frontend (React.js / Streamlit / Flask HTML) to show predictions & insights.
Input form for dataset features, output prediction (e.g., "High Risk" or "Safe"),
add visualizations: bar charts, heatmaps, or trend lines.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="MediMinds Healthcare AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    """Main Streamlit application"""
    
    # Header
    st.title("🏥 MediMinds Healthcare AI Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "🔮 Prediction", "📊 Analytics", "📈 Model Performance", "ℹ️ About"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔮 Prediction":
        show_prediction_page()
    elif page == "📊 Analytics":
        show_analytics_page()
    elif page == "📈 Model Performance":
        show_model_performance_page()
    elif page == "ℹ️ About":
        show_about_page()

def show_home_page():
    """Display the home page"""
    st.header("Welcome to MediMinds Healthcare AI")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎯 Project Overview
        This healthcare AI system provides intelligent analysis and predictions for medical data.
        Our machine learning models have been trained on comprehensive healthcare datasets to 
        provide accurate risk assessments and diagnostic insights.
        
        ### 🚀 Key Features
        - **Real-time Predictions**: Get instant risk assessments
        - **Advanced Analytics**: Comprehensive data visualization
        - **Model Performance**: Detailed model evaluation metrics
        - **User-friendly Interface**: Easy-to-use dashboard
        
        ### 📋 Available Models
        - **Baseline Model**: Initial machine learning model
        - **Improved Model**: Optimized with hyperparameter tuning
        - **Feature Selection**: Enhanced with important features
        """)
    
    with col2:
        st.markdown("### 📊 Quick Stats")
        
        # Load evaluation results if available
        try:
            with open('evaluation_results.json', 'r') as f:
                results = json.load(f)
            
            st.metric("Baseline Accuracy", f"{results['baseline_accuracy']:.2%}")
            st.metric("Improved Accuracy", f"{results['improved_accuracy']:.2%}")
            st.metric("Improvement", f"{results['improvement_accuracy']:+.2%}")
            
        except FileNotFoundError:
            st.info("Run previous tasks to see model performance metrics")
    
    # Show recent visualizations if available
    st.markdown("### 📈 Recent Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            st.image('correlation_heatmap.png', caption="Feature Correlation Heatmap")
        except FileNotFoundError:
            st.info("Run Task 1 to see correlation heatmap")
    
    with col2:
        try:
            st.image('model_comparison.png', caption="Model Performance Comparison")
        except FileNotFoundError:
            st.info("Run Task 2 to see model comparison")

def show_prediction_page():
    """Display the prediction page with input form"""
    st.header("🔮 Healthcare Risk Prediction")
    
    # Load the best model
    try:
        model = joblib.load('best_improved_model.pkl')
        st.success("✅ Model loaded successfully!")
    except FileNotFoundError:
        st.error("❌ Model not found. Please run previous tasks first.")
        return
    
    # Create input form
    st.subheader("Enter Patient Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 100, 45)
        gender = st.selectbox("Gender", ["Male", "Female"])
        blood_pressure = st.slider("Blood Pressure (mmHg)", 80, 200, 120)
        heart_rate = st.slider("Heart Rate (bpm)", 40, 120, 75)
    
    with col2:
        temperature = st.slider("Temperature (°F)", 95.0, 105.0, 98.6, 0.1)
        bmi = st.slider("BMI", 15.0, 50.0, 25.0, 0.1)
        cholesterol = st.slider("Cholesterol (mg/dL)", 100, 400, 200)
    
    # Convert gender to numeric
    gender_numeric = 1 if gender == "Female" else 0
    
    # Create feature vector
    features = np.array([age, gender_numeric, blood_pressure, heart_rate, temperature, bmi, cholesterol])
    
    # Make prediction
    if st.button("🔮 Predict Risk Level", type="primary"):
        with st.spinner("Analyzing patient data..."):
            # Reshape features for prediction
            features_reshaped = features.reshape(1, -1)
            
            # Make prediction
            prediction = model.predict(features_reshaped)[0]
            probability = model.predict_proba(features_reshaped)[0]
            
            # Display results
            st.markdown("---")
            st.subheader("📋 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Risk level mapping
                risk_levels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk", 3: "Critical Risk"}
                risk_colors = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
                
                risk_level = risk_levels.get(prediction, f"Class {prediction}")
                risk_emoji = risk_colors.get(prediction, "⚪")
                
                st.metric("Risk Level", f"{risk_emoji} {risk_level}")
            
            with col2:
                confidence = max(probability) * 100
                st.metric("Confidence", f"{confidence:.1f}%")
            
            with col3:
                st.metric("Model Used", "Improved Model")
            
            # Show probability distribution
            st.subheader("📊 Prediction Probabilities")
            
            prob_df = pd.DataFrame({
                'Risk Level': [risk_levels.get(i, f"Class {i}") for i in range(len(probability))],
                'Probability': probability
            })
            
            fig = px.bar(prob_df, x='Risk Level', y='Probability', 
                        color='Probability', color_continuous_scale='RdYlGn_r',
                        title="Risk Level Probabilities")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show recommendations
            st.subheader("💡 Recommendations")
            
            if prediction == 0:
                st.success("✅ **Low Risk**: Continue with regular check-ups and maintain healthy lifestyle.")
            elif prediction == 1:
                st.warning("⚠️ **Medium Risk**: Consider lifestyle modifications and schedule follow-up appointment.")
            elif prediction == 2:
                st.error("🚨 **High Risk**: Immediate medical attention recommended. Schedule urgent consultation.")
            else:
                st.error("🚨 **Critical Risk**: Emergency medical attention required immediately!")

def show_analytics_page():
    """Display analytics and data insights"""
    st.header("📊 Healthcare Data Analytics")
    
    # Load data if available
    try:
        df = pd.read_csv('processed_healthcare_data.csv')
        st.success("✅ Data loaded successfully!")
    except FileNotFoundError:
        st.error("❌ Data not found. Please run Task 1 first.")
        return
    
    # Data overview
    st.subheader("📋 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", len(df))
    with col2:
        st.metric("Features", len(df.columns))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    with col4:
        st.metric("Data Types", len(df.dtypes.unique()))
    
    # Feature distributions
    st.subheader("📈 Feature Distributions")
    
    # Select feature to visualize
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_feature = st.selectbox("Select a feature to visualize:", numeric_cols)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram
        fig = px.histogram(df, x=selected_feature, nbins=30, 
                          title=f"Distribution of {selected_feature}")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot
        fig = px.box(df, y=selected_feature, title=f"Box Plot of {selected_feature}")
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation analysis
    st.subheader("🔗 Feature Correlations")
    
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create heatmap
    fig = px.imshow(corr_matrix, 
                    title="Feature Correlation Heatmap",
                    color_continuous_scale='RdBu_r',
                    aspect="auto")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Summary statistics
    st.subheader("📊 Summary Statistics")
    st.dataframe(df.describe())

def show_model_performance_page():
    """Display model performance metrics and visualizations"""
    st.header("📈 Model Performance Analysis")
    
    # Load evaluation results
    try:
        with open('evaluation_results.json', 'r') as f:
            results = json.load(f)
        
        st.success("✅ Performance metrics loaded successfully!")
    except FileNotFoundError:
        st.error("❌ Performance metrics not found. Please run previous tasks first.")
        return
    
    # Performance metrics
    st.subheader("🏆 Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Baseline Accuracy", f"{results['baseline_accuracy']:.2%}")
    with col2:
        st.metric("Improved Accuracy", f"{results['improved_accuracy']:.2%}")
    with col3:
        st.metric("Baseline F1-Score", f"{results['baseline_f1']:.2%}")
    with col4:
        st.metric("Improved F1-Score", f"{results['improved_f1']:.2%}")
    
    # Improvement visualization
    st.subheader("📈 Performance Improvement")
    
    metrics = ['Accuracy', 'F1-Score']
    baseline_values = [results['baseline_accuracy'], results['baseline_f1']]
    improved_values = [results['improved_accuracy'], results['improved_f1']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Baseline',
        x=metrics,
        y=baseline_values,
        marker_color='red',
        text=[f'{v:.2%}' for v in baseline_values],
        textposition='auto',
    ))
    
    fig.add_trace(go.Bar(
        name='Improved',
        x=metrics,
        y=improved_values,
        marker_color='green',
        text=[f'{v:.2%}' for v in improved_values],
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        barmode='group',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Show saved visualizations
    st.subheader("📊 Model Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            st.image('confusion_matrices_comparison.png', caption="Confusion Matrices Comparison")
        except FileNotFoundError:
            st.info("Run Task 4 to see confusion matrices")
    
    with col2:
        try:
            st.image('roc_curves_comparison.png', caption="ROC Curves Comparison")
        except FileNotFoundError:
            st.info("Run Task 4 to see ROC curves")
    
    col3, col4 = st.columns(2)
    
    with col3:
        try:
            st.image('precision_recall_curves.png', caption="Precision-Recall Curves")
        except FileNotFoundError:
            st.info("Run Task 4 to see precision-recall curves")
    
    with col4:
        try:
            st.image('performance_dashboard.png', caption="Performance Dashboard")
        except FileNotFoundError:
            st.info("Run Task 4 to see performance dashboard")

def show_about_page():
    """Display information about the project"""
    st.header("ℹ️ About MediMinds Healthcare AI")
    
    st.markdown("""
    ### 🎯 Project Description
    MediMinds Healthcare AI is a comprehensive machine learning system designed to provide 
    intelligent healthcare risk assessments and diagnostic insights. This project was developed 
    as part of a 5-hour hackathon challenge.
    
    ### 🏗️ Architecture
    The system consists of five main components:
    
    1. **Data Preprocessing & Exploration** - Clean and analyze healthcare data
    2. **Baseline ML Model Training** - Train initial machine learning models
    3. **Model Improvement & Optimization** - Optimize models with hyperparameter tuning
    4. **Model Evaluation & Visualization** - Comprehensive model evaluation
    5. **Visualization & Dashboard** - User-friendly interface for predictions
    
    ### 🛠️ Technologies Used
    - **Python**: Core programming language
    - **Pandas & NumPy**: Data manipulation and analysis
    - **Scikit-learn**: Machine learning algorithms
    - **Matplotlib & Seaborn**: Data visualization
    - **Streamlit**: Web application framework
    - **Plotly**: Interactive visualizations
    
    ### 📊 Models Implemented
    - **Logistic Regression**: Linear classification model
    - **Random Forest**: Ensemble learning model
    - **Feature Selection**: Optimized feature set
    - **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV
    
    ### 🎯 Use Cases
    - Patient risk assessment
    - Disease prediction
    - Healthcare analytics
    - Medical decision support
    
    ### 👥 Team
    This project was developed for the MediMinds hackathon challenge.
    
    ### 📝 License
    This project is for educational and demonstration purposes.
    """)
    
    # Show project structure
    st.subheader("📁 Project Structure")
    
    project_files = [
        "task1_complete.py - Data preprocessing and exploration",
        "task2_baseline_ml.py - Baseline model training",
        "task3_model_optimization.py - Model improvement and optimization",
        "task4_model_evaluation.py - Model evaluation and visualization",
        "task5_dashboard.py - Streamlit dashboard (this file)",
        "processed_healthcare_data.csv - Processed dataset",
        "best_baseline_model.pkl - Baseline model",
        "best_improved_model.pkl - Improved model",
        "evaluation_results.json - Performance metrics"
    ]
    
    for file in project_files:
        st.text(f"• {file}")

if __name__ == "__main__":
    main()
