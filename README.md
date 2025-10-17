# SaaS Churn Prediction System

A complete end-to-end machine learning solution for predicting customer churn in SaaS businesses. Features neural network modeling, SHAP explainability, and an interactive Streamlit dashboard with real-time predictions and batch processing capabilities.

## 🚀 Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd SaaS-Churn-Predictor

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python prep.py      # Preprocess data
python train.py     # Train the model
python explain.py   # Generate SHAP analysis
python metrics.py   # Create evaluation metrics

# Launch the dashboard
streamlit run app.py
```

## 📋 Features

- **Neural Network Model**: F1-optimized deep learning with class balancing
- **Interactive Dashboard**: Real-time predictions with SHAP explanations
- **Batch Processing**: CSV upload with schema validation
- **Dynamic Threshold Tuning**: Live precision/recall optimization
- **Model Explainability**: Individual customer SHAP analysis
- **Professional UI**: Clean, business-ready interface

## 🏗️ Project Structure

```
SaaS-Churn-Predictor/
├── data/
│   ├── telco_churn.csv         # Raw dataset
│   ├── processed_data.npz      # Preprocessed arrays
│   └── feature_names.txt       # Feature list
├── output/
│   ├── models/
│   │   ├── best_model.keras    # Trained neural network
│   │   └── model_metadata.pkl  # Training metrics
│   ├── scalers/
│   │   ├── scaler_X.pkl        # Feature scaler
│   │   └── encoders.pkl        # Categorical encoders
│   ├── shap/
│   │   ├── feature_importance.csv
│   │   └── shap_plots/         # SHAP visualizations
│   └── metrics/
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── precision_recall_curve.png
├── prep.py                     # Data preprocessing pipeline
├── model_keras.py              # Neural network architecture
├── train.py                    # Model training with optimization
├── explain.py                  # SHAP explainability analysis
├── metrics.py                  # Model evaluation and visualization
├── app.py                      # Streamlit dashboard
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+ 
- pip package manager
- 8GB+ RAM (for SHAP calculations)

### Step-by-Step Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd SaaS-Churn-Predictor
   ```

2. **Create virtual environment (recommended)**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset**
   - Place your customer data as `data/telco_churn.csv`
   - Or use the IBM Telco Customer Churn dataset
   - Required columns: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn

## 🔄 Pipeline Execution

### Option 1: Complete Pipeline (Recommended)
```bash
# Run all steps sequentially
python prep.py && python train.py && python explain.py && python metrics.py
streamlit run app.py
```

### Option 2: Step-by-Step
```bash
# 1. Data preprocessing
python prep.py
# Creates: data/processed_data.npz, data/feature_names.txt

# 2. Model training  
python train.py
# Creates: output/models/best_model.keras, output/models/model_metadata.pkl

# 3. SHAP explainability
python explain.py
# Creates: output/shap/feature_importance.csv, SHAP plots

# 4. Evaluation metrics
python metrics.py  
# Creates: output/metrics/ with performance plots

# 5. Launch dashboard
streamlit run app.py
# Opens: http://localhost:8501
```

## 📊 Dashboard Features

### Main Sections
1. **Overview**: Project summary and quick statistics
2. **Prediction**: Individual customer analysis with manual input
3. **Batch Upload**: CSV file processing with validation
4. **Model Performance**: Metrics with interactive threshold tuning
5. **Explainability**: SHAP analysis and feature importance
6. **Data Insights**: Dataset statistics and visualizations

### Interactive Features
- **CSV Upload**: Drag & drop batch prediction with schema validation
- **Dynamic Threshold**: Real-time precision/recall adjustment slider
- **SHAP Explanations**: Per-customer feature impact analysis
- **Live Metrics**: Interactive confusion matrix and performance charts

## 🧠 Model Architecture

- **Type**: Multi-layer Neural Network (MLP)
- **Layers**: 128 → 64 → 32 → 16 → 1 neurons
- **Optimization**: F1-score maximization
- **Regularization**: Dropout (0.3) + L2 regularization
- **Class Balancing**: Weighted loss function
- **Activation**: ReLU (hidden), Sigmoid (output)
- **Training**: Early stopping with validation monitoring

## 📈 Performance Metrics

The model is evaluated using:
- **AUC-ROC**: Area under ROC curve
- **Precision/Recall**: Class-specific performance
- **F1-Score**: Balanced accuracy measure
- **Confusion Matrix**: Classification breakdown
- **Threshold Optimization**: F1-maximizing cutoff

## 🔧 Configuration & Customization

### Data Requirements
Your dataset should include these columns:
- **Demographics**: gender, SeniorCitizen, Partner, Dependents
- **Services**: PhoneService, MultipleLines, InternetService, etc.
- **Contract**: Contract, PaperlessBilling, PaymentMethod
- **Charges**: MonthlyCharges, TotalCharges, tenure
- **Target**: Churn (Yes/No or 1/0)

### Model Parameters
Edit `train.py` to modify:
- Learning rate: `learning_rate = 0.001`
- Batch size: `batch_size = 32`
- Epochs: `epochs = 100`
- Architecture: Modify `model_keras.py`

### Dashboard Customization
Edit `app.py` to customize:
- Threshold ranges: `min_value`, `max_value`
- SHAP sample size: `nsamples=100`
- Color scheme: CSS in `st.markdown()`

## 🚨 Troubleshooting

### Common Issues

**1. TensorFlow Import Error**
```bash
pip install tensorflow==2.20.0
```

**2. SHAP Installation Issues**
```bash
pip install shap --no-deps
pip install scikit-learn pandas numpy
```

**3. Memory Issues with SHAP**
- Reduce background sample size in `app.py`
- Use fewer SHAP samples: `nsamples=50`

**4. Dataset Format Issues**
- Ensure CSV has proper headers
- Check for missing values in key columns
- Verify target column is named 'Churn'

### Performance Tips
- Use SSD storage for faster I/O
- Increase RAM for large datasets
- Use GPU for faster training (optional)

## 📁 File Dependencies

```
prep.py → train.py → explain.py → metrics.py → app.py
    ↓         ↓          ↓           ↓         ↓
   data/  → models/  → shap/    → metrics/ → dashboard
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test the complete pipeline
5. Submit a pull request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🔗 Links

- **Dataset**: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Streamlit**: [https://streamlit.io/](https://streamlit.io/)
- **SHAP**: [https://shap.readthedocs.io/](https://shap.readthedocs.io/)
- **TensorFlow**: [https://tensorflow.org/](https://tensorflow.org/)

---

⭐ **Star this repository if you found it helpful!**
