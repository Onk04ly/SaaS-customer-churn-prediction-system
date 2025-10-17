#!/usr/bin/env python3
"""
SaaS Churn Prediction Dashboard
===============================

Interactive Streamlit dashboard for churn prediction analysis including:
- Model predictions and probability scoring
- SHAP explainability analysis
- Feature importance visualization
- Model performance metrics
- Individual customer analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
try:
    from tensorflow.keras.models import load_model as keras_load_model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    keras_load_model = None
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
import shap
import io
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="SaaS Churn Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-container {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #28a745;
    }
    .warning-container {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
    }
    .danger-container {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_project_data():
    """Load all project data and artifacts."""
    try:
        # Load processed data
        data = np.load('data/processed_data.npz')
        X_test = data['X_test']
        y_test = data['y_test']
        
        # Load feature names
        with open('data/feature_names.txt', 'r') as f:
            feature_names = [line.strip() for line in f.readlines()]
        
        # Load SHAP feature importance
        shap_importance = pd.read_csv('output/shap/feature_importance.csv')
        
        # Load model metadata
        with open('output/models/model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        return X_test, y_test, feature_names, shap_importance, metadata
    except Exception as e:
        st.error(f"Error loading project data: {e}")
        return None, None, None, None, None


def load_trained_model():
    """Load the trained model."""
    if not TENSORFLOW_AVAILABLE:
        st.error("TensorFlow is not available. Please install tensorflow: pip install tensorflow")
        return None
        
    try:
        if os.path.exists('output/models/best_model.keras') and keras_load_model is not None:
            model = keras_load_model('output/models/best_model.keras')
            if hasattr(model, 'predict'):
                return model
            else:
                st.error("Loaded object is not a valid Keras model.")
                return None
        elif os.path.exists('output/models/churn_model.keras') and keras_load_model is not None:
            model = keras_load_model('output/models/churn_model.keras')
            if hasattr(model, 'predict'):
                return model
            else:
                st.error("Loaded object is not a valid Keras model.")
                return None
        else:
            st.error("No trained model found. Please run training first.")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


@st.cache_resource
def load_preprocessors():
    """Load the saved preprocessors (scalers, encoders)."""
    try:
        scalers = {}
        # Load numerical scaler
        with open('output/scalers/scaler.pkl', 'rb') as f:
            scalers['numerical'] = pickle.load(f)
        
        # Load categorical encoders (if they exist)
        encoder_files = ['output/scalers/label_encoders.pkl', 'output/scalers/encoders.pkl']
        for encoder_file in encoder_files:
            if os.path.exists(encoder_file):
                with open(encoder_file, 'rb') as f:
                    scalers['categorical'] = pickle.load(f)
                break
        
        return scalers
    except Exception as e:
        st.warning(f"Could not load preprocessors: {e}")
        return None


def preprocess_user_input(user_data, feature_names, scalers=None):
    """
    Preprocess user input to match model expectations.
    This is a simplified version for demo purposes.
    """
    try:
        # Create a DataFrame from user input
        input_df = pd.DataFrame([user_data])
        
        # Basic preprocessing (simplified - in production, use full prep.py pipeline)
        # Convert categorical variables
        categorical_mappings = {
            'gender': {'Female': 0, 'Male': 1},
            'senior_citizen': {'No': 0, 'Yes': 1},
            'partner': {'No': 0, 'Yes': 1},
            'dependents': {'No': 0, 'Yes': 1},
            'phone_service': {'No': 0, 'Yes': 1},
            'paperless_billing': {'No': 0, 'Yes': 1},
            'multiple_lines': {'No': 0, 'Yes': 1, 'No phone service': 0},
            'internet_service': {'DSL': 0, 'Fiber optic': 1, 'No': 2},
            'contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
            'payment_method': {'Electronic check': 0, 'Mailed check': 1, 
                             'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3}
        }
        
        # Apply mappings
        for col, mapping in categorical_mappings.items():
            if col in input_df.columns:
                input_df[col] = input_df[col].map(mapping)
        
        # Create additional engineered features (simplified)
        if 'monthly_charges' in input_df.columns and 'tenure' in input_df.columns:
            input_df['charge_per_tenure'] = input_df['monthly_charges'] / (input_df['tenure'] + 1)
        
        # Ensure we have all required features with defaults
        feature_array = np.zeros(len(feature_names))
        for i, feature in enumerate(feature_names):
            if feature in input_df.columns:
                feature_array[i] = input_df[feature].iloc[0]
            else:
                # Use reasonable defaults for missing features
                feature_array[i] = 0.5  # Neutral value
        
        # Apply scaling if available
        if scalers and 'numerical' in scalers:
            try:
                feature_array = scalers['numerical'].transform([feature_array])
                return feature_array[0]
            except:
                pass
        
        return feature_array
        
    except Exception as e:
        st.error(f"Error preprocessing input: {e}")
        return None


def validate_csv_schema(df):
    """
    Validate uploaded CSV against expected schema.
    Returns (is_valid, error_message, processed_df)
    """
    expected_columns = {
        'customerid', 'gender', 'seniorcitizen', 'partner', 'dependents', 
        'tenure', 'phoneservice', 'multiplelines', 'internetservice', 
        'onlinesecurity', 'onlinebackup', 'deviceprotection', 'techsupport', 
        'streamingtv', 'streamingmovies', 'contract', 'paperlessbilling', 
        'paymentmethod', 'monthlycharges', 'totalcharges'
    }
    
    # Normalize column names
    df_normalized = df.copy()
    df_normalized.columns = df_normalized.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Check required columns
    missing_cols = expected_columns - set(df_normalized.columns)
    extra_cols = set(df_normalized.columns) - expected_columns - {'churn'}  # Allow churn column
    
    if missing_cols:
        return False, f"Missing required columns: {', '.join(missing_cols)}", None
    
    # Basic data type validation
    try:
        # Check numeric columns
        numeric_cols = ['tenure', 'monthlycharges', 'totalcharges']
        for col in numeric_cols:
            if col in df_normalized.columns:
                pd.to_numeric(df_normalized[col], errors='coerce')
        
        return True, "Schema validation passed", df_normalized
    
    except Exception as e:
        return False, f"Data type validation failed: {str(e)}", None


def create_csv_upload_interface():
    """Create CSV upload interface with schema validation."""
    st.markdown('<div class="sub-header">CSV Upload & Batch Prediction</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Upload a CSV file** with customer data to get batch predictions. 
    """)
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="Upload customer data in CSV format for batch churn prediction"
    )
    
    if uploaded_file is not None:
        try:
            # Load the CSV
            df = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Shape: {df.shape}")
            
            # Display preview
            st.markdown("#### Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Schema validation
            is_valid, message, processed_df = validate_csv_schema(df)
            
            if is_valid and processed_df is not None:
                st.success(f" Schema Validation: {message}")
                
                # Load model and preprocessors
                model = load_trained_model()
                scalers = load_preprocessors()
                
                if model is not None and st.button("Generate Batch Predictions", type="primary"):
                    with st.spinner("Generating predictions..."):
                        # Simplified batch prediction (in production, use full preprocessing pipeline)
                        predictions = []
                        probabilities = []
                        
                        for idx, row in processed_df.iterrows():
                            try:
                                # Convert row to dict and preprocess
                                user_data = row.to_dict()
                                _, _, feature_names, _, _ = load_project_data()
                                processed_input = preprocess_user_input(user_data, feature_names, scalers)
                                
                                if processed_input is not None:
                                    # Make prediction
                                    input_array = np.array([processed_input])
                                    prob = float(model.predict(input_array, verbose=0)[0][0])
                                    pred = 1 if prob > 0.58 else 0  # Use optimal threshold
                                    
                                    probabilities.append(prob)
                                    predictions.append(pred)
                                else:
                                    probabilities.append(0.5)
                                    predictions.append(0)
                            except:
                                probabilities.append(0.5)
                                predictions.append(0)
                    
                    # Add predictions to dataframe
                    results_df = df.copy()
                    results_df['churn_probability'] = probabilities
                    results_df['churn_prediction'] = predictions
                    results_df['risk_level'] = ['HIGH' if p > 0.7 else 'MEDIUM' if p > 0.4 else 'LOW' 
                                              for p in probabilities]
                    
                    # Display results
                    st.markdown("#### Prediction Results")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Customers", len(results_df))
                    with col2:
                        st.metric("Predicted Churners", sum(predictions))
                    with col3:
                        st.metric("Average Churn Probability", f"{np.mean(probabilities):.1%}")
                    with col4:
                        high_risk = sum(1 for p in probabilities if p > 0.7)
                        st.metric("High Risk Customers", high_risk)
                    
                    # Download results
                    csv_buffer = io.StringIO()
                    results_df.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label="Download Results CSV",
                        data=csv_buffer.getvalue(),
                        file_name="churn_predictions.csv",
                        mime="text/csv"
                    )
            
            else:
                st.error(f"Schema Validation Failed: {message}")
                st.markdown("""
                **Please ensure your CSV contains all required columns with correct names.**
                You can download a sample CSV template from our data folder.
                """)
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.markdown("Please ensure your file is a valid CSV format.")


def create_realtime_shap_interface():
    """Create real-time SHAP explanations for individual customers."""
    st.markdown('<div class="sub-header">Real-time SHAP Explanations</div>', unsafe_allow_html=True)
    
    # Load data and model
    X_train, _, X_test, y_test, metadata = load_project_data()
    model = load_trained_model()
    
    if X_train is None or X_test is None or model is None:
        st.error("Cannot load data or model for SHAP analysis.")
        return
    
    # Customer selection
    st.markdown("#### Select Customer for Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        customer_idx = st.selectbox(
            "Choose Customer ID",
            options=list(range(min(100, len(X_test)))),  # Limit to first 100 for performance
            format_func=lambda x: f"Customer #{x}"
        )
    
    with col2:
        if st.button("Random Customer", help="Select a random customer from test set"):
            customer_idx = np.random.randint(0, min(100, len(X_test)))
            st.rerun()
    
    # Get customer data  
    if isinstance(X_test, np.ndarray):
        customer_data = X_test[customer_idx:customer_idx+1]
        actual_churn = y_test[customer_idx] if y_test is not None else "Unknown"
    elif hasattr(X_test, 'iloc'):
        customer_data = X_test.iloc[customer_idx:customer_idx+1]
        actual_churn = y_test.iloc[customer_idx] if y_test is not None else "Unknown"
    else:
        st.error("Unsupported data format for X_test")
        return
    
    # Make prediction
    prediction_proba = model.predict(customer_data, verbose=0)[0][0]
    prediction = prediction_proba > 0.5
    
    # Display prediction
    col1, col2, col3 = st.columns(3)
    
    with col1:
        risk_level = "HIGH RISK" if prediction else "LOW RISK"
        color = "red" if prediction else "green"
        st.markdown(f"### <span style='color:{color}'>{risk_level}</span>", unsafe_allow_html=True)
        st.metric("Churn Probability", f"{prediction_proba:.1%}")
    
    with col2:
        try:
            if not (isinstance(actual_churn, str) and actual_churn == "Unknown"):
                # Convert to scalar if it's an array or Series
                if hasattr(actual_churn, 'item'):
                    actual_val = actual_churn.item()
                elif hasattr(actual_churn, 'iloc'):
                    actual_val = actual_churn.iloc[0]
                else:
                    actual_val = actual_churn
                
                # Ensure it's a scalar value
                try:
                    actual_val = float(actual_val)
                except:
                    actual_val = 0
                
                actual_status = "Churned" if actual_val == 1 else "Retained"
                actual_color = "red" if actual_val == 1 else "green"
                st.markdown(f"### <span style='color:{actual_color}'>ACTUAL: {actual_status}</span>", unsafe_allow_html=True)
                accuracy = "Correct" if (prediction and actual_val == 1) or (not prediction and actual_val == 0) else "Incorrect"
                st.metric("Prediction Accuracy", accuracy)
            else:
                st.markdown("### ACTUAL: Unknown")
        except Exception as e:
            st.markdown("### ACTUAL: Unknown")
            st.caption(f"Error processing actual value: {e}")
    
    with col3:
        confidence = abs(prediction_proba - 0.5) * 2  # Distance from 0.5, scaled to 0-1
        confidence_level = "High" if confidence > 0.7 else "Medium" if confidence > 0.4 else "Low"
        st.markdown(f"### Confidence: {confidence_level}")
        st.metric("Confidence Score", f"{confidence:.1%}")
    
    # Real-time SHAP calculation
    st.markdown("#### SHAP Feature Explanations")
    
    with st.spinner("Calculating SHAP values for this customer..."):
        try:
            # Use a smaller background sample for faster computation
            if isinstance(X_train, np.ndarray):
                # For numpy arrays, sample indices and slice
                sample_indices = np.random.choice(len(X_train), size=min(50, len(X_train)), replace=False)
                background_sample = X_train[sample_indices]
            else:
                # For pandas DataFrames
                background_sample = X_train.sample(n=min(50, len(X_train)), random_state=42)
            
            # Initialize SHAP explainer
            import shap
            explainer = shap.KernelExplainer(
                lambda x: model.predict(x, verbose=0).flatten(),
                background_sample
            )
            
            # Calculate SHAP values for this customer
            shap_values = explainer.shap_values(customer_data, nsamples=100)
            
            # Get feature importance
            if isinstance(shap_values, list):
                shap_values = shap_values[0]  # For binary classification
            
            # Get feature names from the loaded data
            _, _, loaded_feature_names, _, _ = load_project_data()
            feature_names_list = loaded_feature_names if loaded_feature_names else [f"Feature_{i}" for i in range(len(customer_data[0]))]
            
            customer_shap = shap_values[0]  # SHAP values for this customer
            # Handle different data types for customer_values
            if isinstance(customer_data, np.ndarray):
                customer_values = customer_data[0]
            else:
                try:
                    # Assume it's a DataFrame-like object
                    customer_values = customer_data.iloc[0].values
                except:
                    customer_values = np.array(customer_data[0]) if len(customer_data) > 0 else np.array([])
            
            # Create DataFrame for easier handling
            shap_df = pd.DataFrame({
                'Feature': feature_names_list,
                'SHAP_Value': customer_shap,
                'Feature_Value': customer_values,
                'Abs_SHAP': np.abs(customer_shap)
            }).sort_values('Abs_SHAP', ascending=False)
            
            # Display top contributing features
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("##### Top 10 Features Driving Churn Risk")
                
                top_features = shap_df.head(10)
                
                # Create horizontal bar chart
                fig, ax = plt.subplots(figsize=(8, 6))
                
                colors = ['red' if val > 0 else 'green' for val in top_features['SHAP_Value']]
                bars = ax.barh(range(len(top_features)), top_features['SHAP_Value'], color=colors, alpha=0.7)
                
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features['Feature'])
                ax.set_xlabel('SHAP Value (Impact on Churn Risk)')
                ax.set_title('Feature Impact on Churn Prediction')
                ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
                
                # Add value labels
                for i, (bar, val) in enumerate(zip(bars, top_features['SHAP_Value'])):
                    ax.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2, 
                           f'{val:.3f}', ha='left' if val >= 0 else 'right', va='center', fontsize=8)
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.markdown("##### Feature Analysis")
                
                for _, row in top_features.head(8).iterrows():
                    impact = "Increases" if row['SHAP_Value'] > 0 else "Decreases"
                    strength = "Strong" if abs(row['SHAP_Value']) > 0.1 else "Moderate" if abs(row['SHAP_Value']) > 0.05 else "Weak"
                    
                    st.markdown(f"**{row['Feature']}**")
                    st.markdown(f"- Value: `{row['Feature_Value']:.3f}`")
                    st.markdown(f"- Impact: {impact} churn risk ({strength})")
                    st.markdown(f"- SHAP: `{row['SHAP_Value']:+.3f}`")
                    st.markdown("---")
            
            # Summary insights
            st.markdown("#### AI-Generated Insights")
            
            positive_shap = shap_df[shap_df['SHAP_Value'] > 0]
            negative_shap = shap_df[shap_df['SHAP_Value'] < 0]
            
            if len(positive_shap) > 0:
                top_risk_factor = positive_shap.iloc[0]
                st.warning(f"**Primary Risk Factor**: {top_risk_factor['Feature']} "
                          f"(value: {top_risk_factor['Feature_Value']:.3f}, "
                          f"impact: +{top_risk_factor['SHAP_Value']:.3f})")
            
            if len(negative_shap) > 0:
                top_protective_factor = negative_shap.iloc[0]
                st.info(f"**Primary Protective Factor**: {top_protective_factor['Feature']} "
                       f"(value: {top_protective_factor['Feature_Value']:.3f}, "
                       f"impact: {top_protective_factor['SHAP_Value']:.3f})")
            
            # Actionable recommendations
            st.markdown("#### Recommended Actions")
            
            if prediction:  # High risk customer
                st.markdown("**Retention Strategy:**")
                if len(positive_shap) > 0:
                    for _, factor in positive_shap.head(3).iterrows():
                        st.markdown(f"- Address **{factor['Feature']}** (currently {factor['Feature_Value']:.3f})")
                st.markdown("- Immediate intervention recommended")
                st.markdown("- Consider targeted retention offer")
            else:  # Low risk customer
                st.success("**Customer is likely to stay. Monitor these factors:**")
                if len(positive_shap) > 0:
                    for _, factor in positive_shap.head(2).iterrows():
                        st.markdown(f"- Watch **{factor['Feature']}** for changes")
                        
        except Exception as e:
            st.error(f"Error calculating SHAP values: {str(e)}")
            st.info("Falling back to simplified feature importance...")
            
            # Fallback: Show top features by coefficient magnitude
            prediction_proba = model.predict(customer_data, verbose=0)[0][0]
            st.metric("Churn Probability", f"{prediction_proba:.1%}")
            
            # Get fallback data
            _, _, loaded_feature_names, _, _ = load_project_data()
            feature_names_list = loaded_feature_names if loaded_feature_names else [f"Feature_{i}" for i in range(len(customer_data[0]))]
            # Handle different data types for customer_values
            if isinstance(customer_data, np.ndarray):
                customer_values = customer_data[0]
            else:
                try:
                    # Assume it's a DataFrame-like object
                    customer_values = customer_data.iloc[0].values
                except:
                    customer_values = np.array(customer_data[0]) if len(customer_data) > 0 else np.array([])
            
            # Show customer features
            st.markdown("#### Customer Profile")
            try:
                if isinstance(customer_data, np.ndarray):
                    for i, value in enumerate(customer_values[:10]):
                        feature_name = feature_names_list[i] if i < len(feature_names_list) else f"Feature_{i}"
                        st.markdown(f"- **{feature_name}**: {value:.3f}")
                else:
                    try:
                        # Assume it's a DataFrame-like object
                        for col in customer_data.columns[:10]:
                            st.markdown(f"- **{col}**: {customer_data[col].iloc[0]:.3f}")
                    except:
                        st.markdown("Customer data format not supported for detailed display")
            except Exception as display_error:
                st.error(f"Error displaying customer profile: {display_error}")


def create_prediction_interface():
    """Create the prediction interface for individual customers."""
    st.markdown('<div class="sub-header">Individual Customer Prediction</div>', unsafe_allow_html=True)
    
    # Create tabs for different prediction modes
    tab1, tab2 = st.tabs(["Manual Input", "Real-time SHAP Analysis"])
    
    with tab1:
        # Load data for input ranges
        X_test, y_test, feature_names, shap_importance, metadata = load_project_data()
        
        if X_test is None:
            st.error("Cannot load data for prediction interface.")
            return
    
    # Create input form
    with st.form("prediction_form"):
        st.markdown("**Enter customer characteristics:**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Demographics
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            
        with col2:
            # Service characteristics
            st.markdown("**Service Details**")
            tenure = st.slider("Tenure (months)", 0, 72, 24)
            phone_service = st.selectbox("Phone Service", ["No", "Yes"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            
        with col3:
            # Contract and billing
            st.markdown("**Contract & Billing**")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
            payment_method = st.selectbox("Payment Method", 
                                        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
            total_charges = st.slider("Total Charges ($)", 18.0, 8700.0, 1500.0)
        
        submitted = st.form_submit_button("Predict Churn Probability", use_container_width=True)
        
        if submitted:
            # Create prediction
            try:
                loaded_model = load_trained_model()
                scalers = load_preprocessors()
                
                if loaded_model is not None and hasattr(loaded_model, 'predict'):
                    # Prepare user input
                    user_input = {
                        'gender': gender,
                        'senior_citizen': senior_citizen,
                        'partner': partner,
                        'dependents': dependents,
                        'tenure': tenure,
                        'phone_service': phone_service,
                        'multiple_lines': multiple_lines,
                        'internet_service': internet_service,
                        'contract': contract,
                        'paperless_billing': paperless_billing,
                        'payment_method': payment_method,
                        'monthly_charges': monthly_charges,
                        'total_charges': total_charges
                    }
                    
                    # Preprocess the input
                    processed_input = preprocess_user_input(user_input, feature_names, scalers)
                    
                    if processed_input is not None:
                        # Make prediction
                        try:
                            if hasattr(loaded_model, 'predict'):
                                # Reshape input properly for neural network
                                input_array = np.array([processed_input])
                                prediction_proba = float(loaded_model.predict(input_array, verbose=0)[0][0])
                            else:
                                raise ValueError(f"Invalid model loaded. Model type: {type(loaded_model)}")
                        
                            # Apply optimal threshold from metadata
                            optimal_threshold = metadata.get('optimal_threshold', 0.5) if metadata else 0.5
                            prediction_binary = 1 if prediction_proba > optimal_threshold else 0
                            
                            # Display results
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("### Prediction Results")
                                
                                # Risk assessment based on probability
                                if prediction_proba > 0.7:
                                    st.markdown(f'<div class="danger-container"><h3>HIGH RISK: {prediction_proba:.1%} churn probability</h3></div>', unsafe_allow_html=True)
                                    recommendation = "**Immediate intervention recommended**"
                                    actions = ["Contact within 24 hours", "Offer service upgrade/discount", "Assign dedicated support"]
                                elif prediction_proba > 0.4:
                                    st.markdown(f'<div class="warning-container"><h3>MEDIUM RISK: {prediction_proba:.1%} churn probability</h3></div>', unsafe_allow_html=True)
                                    recommendation = "**Monitor closely and engage proactively**"
                                    actions = ["Proactive engagement", "Loyalty program enrollment", "Service optimization"]
                                else:
                                    st.markdown(f'<div class="success-container"><h3>LOW RISK: {prediction_proba:.1%} churn probability</h3></div>', unsafe_allow_html=True)
                                    recommendation = "**Customer likely to remain loyal**"
                                    actions = ["Standard service", "Upselling opportunities", "Satisfaction monitoring"]
                                
                                # Additional metrics
                                st.markdown("#### Prediction Details")
                                col_a, col_b = st.columns(2)
                                with col_a:
                                    st.metric("Probability", f"{prediction_proba:.3f}")
                                    st.metric("Threshold", f"{optimal_threshold:.3f}")
                                with col_b:
                                    st.metric("Prediction", "Churn" if prediction_binary else "Stay")
                                    confidence = abs(prediction_proba - 0.5) * 2
                                    st.metric("Confidence", f"{confidence:.1%}")
                            
                            with col2:
                                st.markdown("### Recommendations")
                                st.info(recommendation)
                                
                                st.markdown("#### Suggested Actions")
                                for action in actions:
                                    st.write(f"• {action}")
                                
                                st.markdown("#### Key Risk Factors")
                                # Highlight risky characteristics
                                risk_factors = []
                                if contract == "Month-to-month":
                                    risk_factors.append("Month-to-month contract increases churn risk")
                                if payment_method == "Electronic check":
                                    risk_factors.append("Electronic check payment method is riskier")
                                if tenure < 12:
                                    risk_factors.append("Low tenure (< 1 year) increases risk")
                                if monthly_charges > 80:
                                    risk_factors.append("High monthly charges may impact retention")
                                
                                if risk_factors:
                                    for factor in risk_factors:
                                        st.warning(factor)
                                else:
                                    st.success("No major risk factors detected")
                                    
                        except Exception as e:
                            st.error(f"Error making prediction: {e}")
                            # Fallback to demo mode
                            demo_probability = np.random.uniform(0.2, 0.8)
                            st.markdown(f'<div class="warning-container"><h3>DEMO MODE: {demo_probability:.1%} churn probability</h3></div>', unsafe_allow_html=True)
                            st.info("Using simulated prediction. Check that all model files are available.")
                    else:
                        st.error("Error processing input data")
                else:
                    st.error("Model not available or invalid. Please ensure model files exist.")
            except Exception as e:
                st.error(f"Error during prediction process: {e}")
                st.info("Please check that all required files are available.")
    
    with tab2:
        create_realtime_shap_interface()


def create_dynamic_threshold_interface():
    """Create interactive threshold slider with dynamic metrics updates."""
    st.markdown('<div class="sub-header">Interactive Threshold Tuning</div>', unsafe_allow_html=True)
    
    # Load test data and model
    X_test, y_test, _, _, metadata = load_project_data()
    model = load_trained_model()
    
    if X_test is None or y_test is None or model is None:
        st.error("Cannot load test data or model for threshold tuning.")
        return
    
    # Generate predictions if not cached
    @st.cache_data
    def get_predictions():
        return model.predict(X_test, verbose=0).flatten()
    
    y_proba = get_predictions()
    
    # Threshold slider
    st.markdown("#### Adjust Classification Threshold")
    optimal_threshold = metadata.get('optimal_threshold', 0.5) if metadata else 0.5
    
    threshold = st.slider(
        "Classification Threshold",
        min_value=0.1,
        max_value=0.9,
        value=float(optimal_threshold),
        step=0.01,
        help="Adjust threshold to balance precision vs recall"
    )
    
    # Calculate metrics for current threshold
    y_pred = (y_proba >= threshold).astype(int)
    
    # Calculate all metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Display metrics in real-time
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.3f}")
        st.metric("F1-Score", f"{f1:.3f}")
    
    with col2:
        st.metric("Precision", f"{precision:.3f}")
        st.metric("Recall", f"{recall:.3f}")
    
    with col3:
        st.metric("Specificity", f"{specificity:.3f}")
        balance_ratio = precision / recall if recall > 0 else 0
        st.metric("Precision/Recall Ratio", f"{balance_ratio:.2f}")
    
    with col4:
        st.metric("True Positives", tp)
        st.metric("False Positives", fp)
    
    # Dynamic confusion matrix
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Live Confusion Matrix")
        
        # Create confusion matrix heatmap
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'], ax=ax)
        ax.set_title(f'Confusion Matrix (Threshold: {threshold:.2f})')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("#### Precision vs Recall")
        
        # Calculate metrics across threshold range for comparison
        thresholds = np.arange(0.1, 0.91, 0.01)
        precisions = []
        recalls = []
        
        for t in thresholds:
            y_pred_t = (y_proba >= t).astype(int)
            prec = precision_score(y_test, y_pred_t, zero_division=0)
            rec = recall_score(y_test, y_pred_t, zero_division=0)
            precisions.append(prec)
            recalls.append(rec)
        
        # Plot precision-recall vs threshold
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(thresholds, precisions, 'b-', label='Precision', linewidth=2)
        ax.plot(thresholds, recalls, 'r-', label='Recall', linewidth=2)
        ax.axvline(x=threshold, color='green', linestyle='--', 
                  label=f'Current ({threshold:.2f})', linewidth=2)
        ax.set_xlabel('Threshold')
        ax.set_ylabel('Score')
        ax.set_title('Precision & Recall vs Threshold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    # Insights based on current threshold
    st.markdown("#### Threshold Analysis")
    
    if precision > recall:
        st.info(f"**High Precision Mode** - Lower false positive rate, but may miss some churners. "
                f"Good for targeted interventions where precision matters.")
    elif recall > precision:
        st.warning(f"**High Recall Mode** - Catches more churners but with more false alarms. "
                  f"Good for comprehensive retention campaigns.")
    else:
        st.success(f"**Balanced Mode** - Good balance between precision and recall. "
                  f"Suitable for general churn prevention strategies.")


def display_model_performance():
    """Display model performance metrics and visualizations."""
    st.markdown('<div class="sub-header">Model Performance</div>', unsafe_allow_html=True)
    
    # Performance tabs
    tab1, tab2 = st.tabs(["Static Metrics", "Interactive Threshold Tuning"])
    
    with tab1:
        # Load metadata
        _, _, _, _, metadata = load_project_data()
        
        if metadata is None:
            st.error("Model metadata not available.")
            return
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="AUC Score",
                value=f"{metadata.get('test_auc', 0):.3f}",
                help="Area Under the ROC Curve - higher is better"
            )
        
        with col2:
            st.metric(
                label="Optimal Threshold",
                value=f"{metadata.get('optimal_threshold', 0.5):.3f}",
                help="F1-optimized threshold for balanced precision/recall"
            )
    
    with col3:
        st.metric(
            label="Features",
            value=metadata.get('input_features', 'N/A'),
            help="Number of input features"
        )
    
    with col4:
        st.metric(
            label="Model Type",
            value="Neural Network",
            help="F1-optimized neural network with regularization"
        )
    
    # Model improvements
    st.markdown("#### Model Improvements Applied")
    improvements = metadata.get('improvements', [])
    for improvement in improvements:
        st.write(f" {improvement}")
    
        # Training history plot
        if os.path.exists('output/figures/training_history.png'):
            st.markdown("#### Training History")
            st.image('output/figures/training_history.png', caption="Model Training Progress", use_column_width=True)
    
    with tab2:
        create_dynamic_threshold_interface()


def display_shap_analysis():
    """Display SHAP explainability analysis."""
    st.markdown('<div class="sub-header"> Model Explainability (SHAP Analysis)</div>', unsafe_allow_html=True)
    
    # Feature importance
    _, _, _, shap_importance, _ = load_project_data()
    
    if shap_importance is not None:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### Top 10 Most Important Features")
            
            # Create interactive bar chart
            top_features = shap_importance.head(10)
            fig = px.bar(
                top_features,
                x='mean_abs_shap',
                y='feature',
                orientation='h',
                title="Feature Importance (Mean Absolute SHAP Values)",
                labels={'mean_abs_shap': 'Mean Absolute SHAP Value', 'feature': 'Feature'},
                color='mean_abs_shap',
                color_continuous_scale='viridis'
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### Feature Rankings")
            for rank, (idx, row) in enumerate(top_features.iterrows(), 1):
                st.write(f"**{rank}.** {row['feature']}")
                st.write(f"Impact: {row['mean_abs_shap']:.4f}")
                st.write("---")
    
    # SHAP visualizations
    st.markdown("#### SHAP Visualizations")
    
    viz_tabs = st.tabs(["Summary Plot", "Feature Importance", "Individual Predictions", "Feature Dependencies"])
    
    with viz_tabs[0]:
        if os.path.exists('output/figures/shap_summary.png'):
            st.image('output/figures/shap_summary.png', caption="SHAP Summary Plot - Global Feature Importance", use_column_width=True)
            st.info("Red dots push predictions toward churn, blue dots push away from churn")
        else:
            st.warning("SHAP summary plot not found. Run explain.py first.")
    
    with viz_tabs[1]:
        if os.path.exists('output/figures/shap_bar.png'):
            st.image('output/figures/shap_bar.png', caption="SHAP Bar Plot - Mean Feature Importance", use_column_width=True)
        else:
            st.warning("SHAP bar plot not found. Run explain.py first.")
    
    with viz_tabs[2]:
        st.markdown("**Individual Prediction Explanations**")
        waterfall_files = [f for f in os.listdir('output/figures') if f.startswith('shap_waterfall_')]
        
        if waterfall_files:
            selected_file = st.selectbox("Select prediction example:", waterfall_files)
            if selected_file:
                st.image(f'output/figures/{selected_file}', caption=f"Waterfall plot: {selected_file}", use_column_width=True)
                st.info("Shows how each feature contributes to this specific prediction")
        else:
            st.warning("No waterfall plots found. Run explain.py first.")
    
    with viz_tabs[3]:
        st.markdown("**Feature Dependence Plots**")
        dependence_files = [f for f in os.listdir('output/figures') if f.startswith('shap_dependence_')]
        
        if dependence_files:
            selected_dep_file = st.selectbox("Select feature dependence:", dependence_files)
            if selected_dep_file:
                st.image(f'output/figures/{selected_dep_file}', caption=f"Dependence plot: {selected_dep_file}", use_column_width=True)
                st.info("Shows how feature values affect predictions and interactions with other features")
        else:
            st.warning("No dependence plots found. Run explain.py first.")


def display_data_insights():
    """Display data insights and statistics."""
    st.markdown('<div class="sub-header">Data Insights</div>', unsafe_allow_html=True)
    
    # Load SHAP interpretation report
    if os.path.exists('output/shap/interpretation_report.txt'):
        with open('output/shap/interpretation_report.txt', 'r') as f:
            report_content = f.read()
        
        st.markdown("#### SHAP Interpretation Report")
        st.text(report_content)
    else:
        st.warning("Interpretation report not found. Run explain.py first.")
    
    # Feature importance table
    _, _, _, shap_importance, _ = load_project_data()
    
    if shap_importance is not None:
        st.markdown("#### Complete Feature Importance Rankings")
        st.dataframe(
            shap_importance,
            use_container_width=True,
            column_config={
                "feature": "Feature Name",
                "mean_abs_shap": st.column_config.NumberColumn(
                    "Mean Absolute SHAP Value",
                    help="Higher values indicate more important features",
                    format="%.4f"
                )
            }
        )


def main():
    """Main dashboard application."""
    # Header
    st.markdown('<div class="main-header">SaaS Churn Prediction Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar navigation
    st.sidebar.markdown("## Navigation")
    page = st.sidebar.selectbox(
        "Select Dashboard Section:",
        ["Overview", "Prediction", "Batch Upload", "Model Performance", "Explainability", "Data Insights"]
    )
    
    # Display selected page
    if page == "Overview":
        st.markdown("## Welcome to the SaaS Churn Prediction Dashboard")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### Dashboard Features
            
            **Prediction Interface**
            - Individual customer churn probability
            - Risk assessment and recommendations
            - Real-time SHAP explanations
            
            **Batch Processing**
            - CSV file upload with schema validation
            - Bulk predictions and analysis
            - Downloadable results with risk levels
            
            **Model Performance**
            - Dynamic threshold tuning
            - Real-time precision/recall updates
            - Interactive confusion matrix
            
            **Explainability Analysis**
            - SHAP feature importance
            - Individual prediction explanations
            - Feature interaction analysis
            """)
        
        with col2:
            st.markdown("""
            ### Model Specifications
            
            **Architecture**
            - Neural Network with regularization
            - F1-score optimization
            - Balanced class weighting
            
            **Features**
            - 27 customer characteristics
            - Demographic & service data
            - Contract & billing information
            
            **Performance**
            - Optimized for balanced metrics
            - SHAP explainability integrated
            - Production-ready pipeline
            """)
        
        # Quick stats
        st.markdown("### Quick Statistics")
        _, _, _, _, metadata = load_project_data()
        
        if metadata:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Model AUC", f"{metadata.get('test_auc', 0):.3f}")
            with col2:
                st.metric("Features", metadata.get('input_features', 'N/A'))
            with col3:
                st.metric("Optimal Threshold", f"{metadata.get('optimal_threshold', 0.5):.3f}")
            with col4:
                st.metric("Framework", "TensorFlow/Keras")
    
    elif page == "Prediction":
        create_prediction_interface()
    
    elif page == "Batch Upload":
        create_csv_upload_interface()
    
    elif page == "Model Performance":
        display_model_performance()
    
    elif page == "Explainability":
        display_shap_analysis()
    
    elif page == "Data Insights":
        display_data_insights()
    
    # Footer
    st.markdown("---")


if __name__ == "__main__":
    main()

