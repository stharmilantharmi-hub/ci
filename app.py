import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report, 
                            confusion_matrix, roc_curve, auc, 
                            precision_recall_curve, f1_score)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

# Page configuration
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #667eea;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #764ba2;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = []

# Header
st.markdown('<p class="main-header">🔍 Fraud Detection System</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/6195/6195699.png", width=100)
    st.title("Navigation")
    st.markdown("### 📊 Complete ML Pipeline")
    st.info("Upload your data and build fraud detection models with comprehensive analysis!")

# Create tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📤 Data Upload & EDA", 
    "🤖 Model Training", 
    "📈 Model Performance",
    "🏆 Best Model Selection",
    "📊 Feature Analysis",
    "🎯 Predictions"
])

# ============================================================
# TAB 1: DATA UPLOAD & EDA
# ============================================================
with tab1:
    st.markdown('<p class="sub-header">📤 Data Upload & Exploratory Data Analysis</p>', unsafe_allow_html=True)
    
    # File uploader
    uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])
    
    if uploaded_file is not None:
        # Load data
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        
        st.success(f"✅ Data loaded successfully! {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Dataset Overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("Total Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        with col4:
            st.metric("Duplicates", df.duplicated().sum())
        
        st.markdown("---")
        
        # Data Preview
        st.subheader("📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Column Information
        st.subheader("📊 Column Information")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes,
            'Non-Null Count': df.count(),
            'Null Count': df.isnull().sum(),
            'Unique Values': df.nunique()
        })
        st.dataframe(col_info, use_container_width=True)
        
        # Statistical Summary
        st.subheader("📈 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
        
        # Data Visualizations
        st.markdown("---")
        st.subheader("📊 Data Visualizations")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Numeric columns distribution
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
            if numeric_cols:
                st.write("**Distribution of Numeric Features**")
                selected_num = st.selectbox("Select numeric column:", numeric_cols, key='num_dist')
                fig = px.histogram(df, x=selected_num, nbins=50, 
                                 title=f'Distribution of {selected_num}',
                                 color_discrete_sequence=['#667eea'])
                st.plotly_chart(fig, use_container_width=True)
        
        with viz_col2:
            # Categorical columns
            cat_cols = df.select_dtypes(include=['object']).columns.tolist()
            if cat_cols:
                st.write("**Categorical Features Distribution**")
                selected_cat = st.selectbox("Select categorical column:", cat_cols, key='cat_dist')
                value_counts = df[selected_cat].value_counts().head(10)
                fig = px.bar(x=value_counts.index, y=value_counts.values,
                           title=f'Top 10 {selected_cat} Values',
                           labels={'x': selected_cat, 'y': 'Count'},
                           color=value_counts.values,
                           color_continuous_scale='Viridis')
                st.plotly_chart(fig, use_container_width=True)
        
        # Correlation Heatmap
        if len(numeric_cols) > 1:
            st.subheader("🔥 Correlation Heatmap")
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, 
                          text_auto='.2f',
                          aspect='auto',
                          color_continuous_scale='RdBu_r',
                          title='Feature Correlation Matrix')
            st.plotly_chart(fig, use_container_width=True)
        
        # Missing Values Visualization
        if df.isnull().sum().sum() > 0:
            st.subheader("❓ Missing Values Analysis")
            missing = df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            fig = px.bar(x=missing.index, y=missing.values,
                       title='Missing Values by Column',
                       labels={'x': 'Column', 'y': 'Missing Count'},
                       color=missing.values,
                       color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 2: MODEL TRAINING
# ============================================================
with tab2:
    st.markdown('<p class="sub-header">🤖 Model Training Process</p>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data in the 'Data Upload & EDA' tab first!")
    else:
        df = st.session_state.df
        
        # Data Preprocessing Section
        st.subheader("🔧 Data Preprocessing")
        
        with st.expander("⚙️ Preprocessing Settings", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Handle Missing Values**")
                handle_missing = st.checkbox("Auto-fill missing values", value=True)
                
                st.write("**Feature Engineering**")
                create_time_features = st.checkbox("Create time-based features", value=True)
            
            with col2:
                st.write("**Target Variable**")
                
                # Check if isFraud exists
                if 'isFraud' not in df.columns:
                    st.warning("⚠️ No 'isFraud' column found!")
                    create_target = st.checkbox("Create synthetic target (for demo only)", value=False)
                    
                    if create_target:
                        st.warning("🎲 Creating random fraud labels - NOT for production use!")
                        fraud_ratio = st.slider("Fraud percentage:", 1, 50, 10) / 100
                        df['isFraud'] = np.random.choice([0, 1], 
                                                        size=len(df), 
                                                        p=[1-fraud_ratio, fraud_ratio])
                else:
                    st.success("✅ 'isFraud' column found!")
                
                test_size = st.slider("Test set size (%):", 10, 40, 20) / 100
        
        if 'isFraud' in df.columns:
            if st.button("🚀 Start Preprocessing & Training", type="primary"):
                with st.spinner("Processing data..."):
                    # Create a copy
                    df_processed = df.copy()
                    
                    # Handle missing values
                    if handle_missing:
                        for col in df_processed.select_dtypes(include=['float64','int64']).columns:
                            if df_processed[col].isnull().sum() > 0:
                                df_processed[col].fillna(df_processed[col].median(), inplace=True)
                        
                        for col in df_processed.select_dtypes(include=['object']).columns:
                            if df_processed[col].isnull().sum() > 0:
                                df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)
                    
                    # Feature Engineering - Time-based features
                    if create_time_features:
                        if 'TransactionDate' in df_processed.columns:
                            df_processed['TransactionDate'] = pd.to_datetime(df_processed['TransactionDate'])
                            df_processed['Hour'] = df_processed['TransactionDate'].dt.hour
                            df_processed['DayOfWeek'] = df_processed['TransactionDate'].dt.dayofweek
                            df_processed['IsWeekend'] = df_processed['DayOfWeek'].isin([5, 6]).astype(int)
                            df_processed['Month'] = df_processed['TransactionDate'].dt.month
                            
                            if 'PreviousTransactionDate' in df_processed.columns:
                                df_processed['PreviousTransactionDate'] = pd.to_datetime(df_processed['PreviousTransactionDate'])
                                df_processed['DaysSinceLastTx'] = (df_processed['TransactionDate'] - 
                                                                   df_processed['PreviousTransactionDate']).dt.days
                            
                            # Drop original date columns
                            df_processed = df_processed.drop(['TransactionDate', 'PreviousTransactionDate'], 
                                                            axis=1, errors='ignore')
                    
                    # Encode categorical variables
                    encoders = {}
                    for col in df_processed.select_dtypes(include=['object']).columns:
                        le = LabelEncoder()
                        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                        encoders[col] = le
                    
                    st.session_state.encoders = encoders
                    
                    # Prepare features and target
                    X = df_processed.drop('isFraud', axis=1)
                    y = df_processed['isFraud']
                    
                    st.session_state.feature_names = X.columns.tolist()
                    
                    # Train-test split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=y
                    )
                    
                    # Scale features
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    # Store in session state
                    st.session_state.X_train = X_train_scaled
                    st.session_state.X_test = X_test_scaled
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.scaler = scaler
                    
                    st.success("✅ Preprocessing completed!")
                    
                    # Display preprocessing summary
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Features", X.shape[1])
                    with col2:
                        st.metric("Training Samples", X_train.shape[0])
                    with col3:
                        st.metric("Test Samples", X_test.shape[0])
                    with col4:
                        fraud_pct = (y.sum() / len(y)) * 100
                        st.metric("Fraud %", f"{fraud_pct:.1f}%")
                
                # Model Training Section
                st.markdown("---")
                st.subheader("🎯 Model Training")
                
                models_to_train = st.multiselect(
                    "Select models to train:",
                    ["Random Forest", "XGBoost", "Logistic Regression", "Decision Tree"],
                    default=["Random Forest", "XGBoost", "Logistic Regression"]
                )
                
                if st.button("🏋️ Train Selected Models", type="primary"):
                    if st.session_state.X_train is None:
                        st.error("Please run preprocessing first!")
                    else:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        models_dict = {}
                        results = []
                        
                        model_mapping = {
                            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
                            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
                            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
                            "Decision Tree": DecisionTreeClassifier(random_state=42)
                        }
                        
                        for idx, model_name in enumerate(models_to_train):
                            status_text.text(f"Training {model_name}...")
                            
                            model = model_mapping[model_name]
                            model.fit(st.session_state.X_train, st.session_state.y_train)
                            
                            # Predictions
                            y_pred = model.predict(st.session_state.X_test)
                            y_pred_proba = model.predict_proba(st.session_state.X_test)[:, 1]
                            
                            # Metrics
                            acc = accuracy_score(st.session_state.y_test, y_pred)
                            f1 = f1_score(st.session_state.y_test, y_pred)
                            
                            models_dict[model_name] = {
                                'model': model,
                                'predictions': y_pred,
                                'probabilities': y_pred_proba,
                                'accuracy': acc,
                                'f1_score': f1
                            }
                            
                            results.append({
                                'Model': model_name,
                                'Accuracy': f"{acc:.4f}",
                                'F1 Score': f"{f1:.4f}"
                            })
                            
                            progress_bar.progress((idx + 1) / len(models_to_train))
                        
                        st.session_state.models = models_dict
                        
                        # Find best model
                        best_model_name = max(models_dict.keys(), 
                                            key=lambda x: models_dict[x]['f1_score'])
                        st.session_state.best_model = {
                            'name': best_model_name,
                            'model': models_dict[best_model_name]['model']
                        }
                        
                        status_text.text("Training completed! ✅")
                        
                        # Display results
                        st.success(f"🏆 Best Model: {best_model_name}")
                        
                        results_df = pd.DataFrame(results)
                        st.dataframe(results_df, use_container_width=True)

# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================
with tab3:
    st.markdown('<p class="sub-header">📈 Model Performance Dashboard</p>', unsafe_allow_html=True)
    
    if not st.session_state.models:
        st.warning("⚠️ Please train models first in the 'Model Training' tab!")
    else:
        # Model selector
        model_names = list(st.session_state.models.keys())
        selected_model = st.selectbox("Select model to analyze:", model_names)
        
        model_data = st.session_state.models[selected_model]
        
        # Performance Metrics
        st.subheader("📊 Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{model_data['accuracy']:.4f}")
        with col2:
            st.metric("F1 Score", f"{model_data['f1_score']:.4f}")
        with col3:
            precision = classification_report(
                st.session_state.y_test, 
                model_data['predictions'], 
                output_dict=True
            )['1']['precision']
            st.metric("Precision", f"{precision:.4f}")
        with col4:
            recall = classification_report(
                st.session_state.y_test, 
                model_data['predictions'], 
                output_dict=True
            )['1']['recall']
            st.metric("Recall", f"{recall:.4f}")
        
        st.markdown("---")
        
        # Visualizations
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Confusion Matrix
            st.subheader("🎯 Confusion Matrix")
            cm = confusion_matrix(st.session_state.y_test, model_data['predictions'])
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted Not Fraud', 'Predicted Fraud'],
                y=['Actual Not Fraud', 'Actual Fraud'],
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 16}
            ))
            fig.update_layout(
                title=f'Confusion Matrix - {selected_model}',
                xaxis_title='Predicted',
                yaxis_title='Actual'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with viz_col2:
            # ROC Curve
            st.subheader("📈 ROC Curve")
            fpr, tpr, _ = roc_curve(st.session_state.y_test, model_data['probabilities'])
            roc_auc = auc(fpr, tpr)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'ROC Curve (AUC = {roc_auc:.4f})',
                line=dict(color='#667eea', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(color='red', width=2, dash='dash')
            ))
            fig.update_layout(
                title=f'ROC Curve - {selected_model}',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Classification Report
        st.subheader("📋 Detailed Classification Report")
        report = classification_report(
            st.session_state.y_test, 
            model_data['predictions'],
            output_dict=True
        )
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
        
        # Precision-Recall Curve
        st.subheader("📊 Precision-Recall Curve")
        precision_curve, recall_curve, _ = precision_recall_curve(
            st.session_state.y_test, 
            model_data['probabilities']
        )
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recall_curve, y=precision_curve,
            mode='lines',
            name='Precision-Recall Curve',
            line=dict(color='#764ba2', width=2)
        ))
        fig.update_layout(
            title=f'Precision-Recall Curve - {selected_model}',
            xaxis_title='Recall',
            yaxis_title='Precision'
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 4: BEST MODEL SELECTION
# ============================================================
with tab4:
    st.markdown('<p class="sub-header">🏆 Best Model Selection Interface</p>', unsafe_allow_html=True)
    
    if not st.session_state.models:
        st.warning("⚠️ Please train models first!")
    else:
        # Model Comparison
        st.subheader("📊 Model Comparison")
        
        comparison_data = []
        for model_name, model_data in st.session_state.models.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': model_data['accuracy'],
                'F1 Score': model_data['f1_score']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Bar chart comparison
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=comparison_df['Model'],
            y=comparison_df['Accuracy'],
            name='Accuracy',
            marker_color='#667eea'
        ))
        fig.add_trace(go.Bar(
            x=comparison_df['Model'],
            y=comparison_df['F1 Score'],
            name='F1 Score',
            marker_color='#764ba2'
        ))
        fig.update_layout(
            title='Model Performance Comparison',
            xaxis_title='Model',
            yaxis_title='Score',
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed comparison table
        st.dataframe(comparison_df.style.highlight_max(axis=0, color='lightgreen'), 
                    use_container_width=True)
        
        st.markdown("---")
        
        # Best Model Info
        if st.session_state.best_model:
            st.success(f"🏆 Current Best Model: **{st.session_state.best_model['name']}**")
            
            best_data = st.session_state.models[st.session_state.best_model['name']]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{best_data['accuracy']:.4f}")
            with col2:
                st.metric("F1 Score", f"{best_data['f1_score']:.4f}")
            with col3:
                st.metric("Model Type", st.session_state.best_model['name'])
        
        # Manual selection
        st.markdown("---")
        st.subheader("🔧 Manual Model Selection")
        st.write("Override automatic selection by choosing your preferred model:")
        
        manual_selection = st.selectbox(
            "Select model:",
            list(st.session_state.models.keys()),
            index=list(st.session_state.models.keys()).index(st.session_state.best_model['name'])
        )
        
        if st.button("✅ Set as Best Model"):
            st.session_state.best_model = {
                'name': manual_selection,
                'model': st.session_state.models[manual_selection]['model']
            }
            st.success(f"Best model updated to: {manual_selection}")
            st.rerun()

# ============================================================
# TAB 5: FEATURE ANALYSIS
# ============================================================
with tab5:
    st.markdown('<p class="sub-header">📊 Feature Importance & Analysis</p>', unsafe_allow_html=True)
    
    if st.session_state.best_model is None:
        st.warning("⚠️ Please train models first!")
    else:
        model = st.session_state.best_model['model']
        model_name = st.session_state.best_model['name']
        
        # Feature Importance
        if hasattr(model, 'feature_importances_'):
            st.subheader("🎯 Feature Importance")
            
            importance_df = pd.DataFrame({
                'Feature': st.session_state.feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            # Top 15 features
            top_features = importance_df.head(15)
            
            fig = px.bar(
                top_features,
                x='Importance',
                y='Feature',
                orientation='h',
                title=f'Top 15 Most Important Features - {model_name}',
                color='Importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Full feature importance table
            with st.expander("📋 View All Features"):
                st.dataframe(importance_df, use_container_width=True)
        
        elif hasattr(model, 'coef_'):
            st.subheader("📊 Feature Coefficients")
            
            coef_df = pd.DataFrame({
                'Feature': st.session_state.feature_names,
                'Coefficient': model.coef_[0]
            }).sort_values('Coefficient', key=abs, ascending=False)
            
            fig = px.bar(
                coef_df.head(15),
                x='Coefficient',
                y='Feature',
                orientation='h',
                title=f'Top 15 Feature Coefficients - {model_name}',
                color='Coefficient',
                color_continuous_scale='RdBu'
            )
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("📋 View All Coefficients"):
                st.dataframe(coef_df, use_container_width=True)
        
        else:
            st.info("ℹ️ Feature importance not available for this model type")

# ============================================================
# TAB 6: PREDICTIONS
# ============================================================
with tab6:
    st.markdown('<p class="sub-header">🎯 Make Predictions</p>', unsafe_allow_html=True)
    
    if st.session_state.best_model is None:
        st.warning("⚠️ Please train models first!")
    else:
        st.write(f"**Using Model:** {st.session_state.best_model['name']}")
        
        # Prediction options
        pred_option = st.radio(
            "Choose prediction method:",
            ["Single Transaction", "Batch Predictions", "Test Set Analysis"]
        )
        
        if pred_option == "Single Transaction":
            st.subheader("🔍 Single Transaction Prediction")
            
            # Create input form
            with st.form("prediction_form"):
                st.write("Enter transaction details:")
                
                cols = st.columns(3)
                inputs = {}
                
                for idx, feature in enumerate(st.session_state.feature_names):
                    col_idx = idx % 3
                    with cols[col_idx]:
                        inputs[feature] = st.number_input(
                            feature,
                            value=0.0,
                            format="%.2f"
                        )
                
                submitted = st.form_submit_button("🔮 Predict", type="primary")
                
                if submitted:
                    # Prepare input
                    input_data = np.array([list(inputs.values())])
                    input_scaled = st.session_state.scaler.transform(input_data)
                    
                    # Predict
                    prediction = st.session_state.best_model['model'].predict(input_scaled)[0]
                    probability = st.session_state.best_model['model'].predict_proba(input_scaled)[0]
                    
                    # Display result
                    st.markdown("---")
                    if prediction == 1:
                        st.error("🚨 FRAUD DETECTED!")
                        st.metric("Fraud Probability", f"{probability[1]:.2%}")
                    else:
                        st.success("✅ Transaction appears LEGITIMATE")
                        st.metric("Legitimate Probability", f"{probability[0]:.2%}")
                    
                    # Probability breakdown
                    prob_df = pd.DataFrame({
                        'Class': ['Legitimate', 'Fraud'],
                        'Probability': probability
                    })
                    
                    fig = px.bar(
                        prob_df,
                        x='Class',
                        y='Probability',
                        color='Class',
                        color_discrete_map={'Legitimate': 'green', 'Fraud': 'red'},
                        title='Prediction Probabilities'
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        elif pred_option == "Batch Predictions":
            st.subheader("📦 Batch Predictions")
            
            batch_file = st.file_uploader("Upload CSV file for batch predictions", type=['csv'])
            
            if batch_file:
                batch_df = pd.read_csv(batch_file)
                st.write("Preview of uploaded data:")
                st.dataframe(batch_df.head(), use_container_width=True)
                
                if st.button("🚀 Run Batch Predictions"):
                    with st.spinner("Processing..."):
                        # Prepare data (same preprocessing as training)
                        batch_processed = batch_df.copy()
                        
                        # Apply same transformations
                        for col in st.session_state.encoders.keys():
                            if col in batch_processed.columns:
                                batch_processed[col] = st.session_state.encoders[col].transform(
                                    batch_processed[col].astype(str)
                                )
                        
                        # Scale
                        batch_scaled = st.session_state.scaler.transform(batch_processed)
                        
                        # Predict
                        predictions = st.session_state.best_model['model'].predict(batch_scaled)
                        probabilities = st.session_state.best_model['model'].predict_proba(batch_scaled)[:, 1]
                        
                        # Add results to dataframe
                        batch_df['Prediction'] = ['Fraud' if p == 1 else 'Legitimate' for p in predictions]
                        batch_df['Fraud_Probability'] = probabilities
                        
                        st.success("✅ Predictions completed!")
                        
                        # Summary
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Transactions", len(batch_df))
                        with col2:
                            fraud_count = (predictions == 1).sum()
                            st.metric("Frauds Detected", fraud_count)
                        with col3:
                            fraud_pct = (fraud_count / len(batch_df)) * 100
                            st.metric("Fraud Rate", f"{fraud_pct:.2f}%")
                        
                        # Display results
                        st.dataframe(batch_df, use_container_width=True)
                        
                        # Download button
                        csv = batch_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv,
                            file_name="fraud_predictions.csv",
                            mime="text/csv"
                        )
        
        else:  # Test Set Analysis
            st.subheader("🧪 Test Set Predictions Analysis")
            
            if st.session_state.y_test is not None:
                model_data = st.session_state.models[st.session_state.best_model['name']]
                
                # Create results dataframe
                results_df = pd.DataFrame({
                    'Actual': st.session_state.y_test,
                    'Predicted': model_data['predictions'],
                    'Fraud_Probability': model_data['probabilities']
                })
                results_df['Correct'] = results_df['Actual'] == results_df['Predicted']
                
                # Summary
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Predictions", len(results_df))
                with col2:
                    correct = results_df['Correct'].sum()
                    st.metric("Correct", correct)
                with col3:
                    incorrect = len(results_df) - correct
                    st.metric("Incorrect", incorrect)
                with col4:
                    accuracy = (correct / len(results_df)) * 100
                    st.metric("Accuracy", f"{accuracy:.2f}%")
                
                # Detailed results
                st.dataframe(results_df, use_container_width=True)
                
                # Confusion breakdown
                st.subheader("📊 Prediction Breakdown")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # True Positives, False Positives, etc.
                    tp = ((results_df['Actual'] == 1) & (results_df['Predicted'] == 1)).sum()
                    tn = ((results_df['Actual'] == 0) & (results_df['Predicted'] == 0)).sum()
                    fp = ((results_df['Actual'] == 0) & (results_df['Predicted'] == 1)).sum()
                    fn = ((results_df['Actual'] == 1) & (results_df['Predicted'] == 0)).sum()
                    
                    breakdown_df = pd.DataFrame({
                        'Category': ['True Positives', 'True Negatives', 
                                   'False Positives', 'False Negatives'],
                        'Count': [tp, tn, fp, fn]
                    })
                    
                    fig = px.pie(
                        breakdown_df,
                        values='Count',
                        names='Category',
                        title='Prediction Breakdown',
                        color_discrete_sequence=px.colors.sequential.Viridis
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Probability distribution
                    fig = px.histogram(
                        results_df,
                        x='Fraud_Probability',
                        color='Actual',
                        title='Fraud Probability Distribution',
                        labels={'Actual': 'Actual Class'},
                        nbins=50
                    )
                    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>🔍 Fraud Detection System | Built with Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
