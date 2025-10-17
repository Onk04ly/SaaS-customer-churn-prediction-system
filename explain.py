# SHAP explainability script

"""
SHAP Explainability Analysis for Churn Prediction Model
Uses SHAP KernelExplainer to interpret model predictions on validation data.
"""

import numpy as np
import pandas as pd
import pickle
import os
import shap
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings('ignore')

# Create output directories
os.makedirs('output/shap', exist_ok=True)
os.makedirs('output/figures', exist_ok=True)
os.makedirs('output/models', exist_ok=True)  # Ensure models directory exists


def load_artifacts():
    """
    Load trained model, validation data, and feature names.
    """
    print("=" * 70)
    print("LOADING MODEL AND DATA ARTIFACTS")
    print("=" * 70)
    
    # Load best model
    print("\n[1/4] Loading trained model...")
    model_path = 'output/models/best_model.keras'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train.py first.")
    
    model = load_model(model_path)
    print(f"Model loaded from {model_path}")
    
    # Load validation data
    print("\n[2/4] Loading validation data...")
    data = np.load('data/processed_data.npz')
    X_val = data['X_val']
    y_val = data['y_val']
    print(f"Validation data: X_val={X_val.shape}, y_val={y_val.shape}")
    
    # Load feature names
    print("\n[3/4] Loading feature names...")
    with open('data/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    print(f"Features loaded: {len(feature_names)} features")
    
    # Validate feature count matches data
    if len(feature_names) != X_val.shape[1]:
        print(f"Warning: Feature count mismatch! Names: {len(feature_names)}, Data: {X_val.shape[1]}")
        # Use generic names if mismatch
        feature_names = [f"feature_{i}" for i in range(X_val.shape[1])]
        print("Using generic feature names")
    
    # Load model metadata (optional, for context)
    print("\n[4/4] Loading model metadata...")
    try:
        with open('output/models/model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        print(f"Model type: {metadata.get('model_type', 'Unknown')}")
        print(f"Test AUC: {metadata.get('test_auc', 'N/A'):.4f}" if metadata.get('test_auc') else f"Test AUC: N/A")
        print(f"Optimal threshold: {metadata.get('optimal_threshold', 'N/A'):.3f}" if metadata.get('optimal_threshold') else f"Optimal threshold: N/A")
        print(f"Input features: {metadata.get('input_features', 'N/A')}")
        print(f"Regularization: {metadata.get('regularization', 'N/A')}")
    except FileNotFoundError:
        print("Model metadata not found (optional)")
        metadata = None
    except Exception as e:
        print(f"Error loading metadata: {e}")
        metadata = None
    
    return model, X_val, y_val, feature_names, metadata


def create_prediction_function(model):
    """
    Create a prediction function wrapper for SHAP.
    SHAP requires a function that takes data and returns predictions.
    """
    def predict_proba(X):
        """
        Wrapper function for model predictions.
        Returns probability of churn (positive class).
        """
        # Ensure X is a numpy array
        if hasattr(X, 'values'):  # pandas DataFrame
            X = X.values
        
        # Keras model.predict returns shape (n_samples, 1)
        # SHAP expects shape (n_samples,) or (n_samples, n_classes)
        predictions = model.predict(X, verbose=0)
        
        # Handle different output shapes
        if len(predictions.shape) == 2 and predictions.shape[1] == 1:
            return predictions.flatten()
        else:
            return predictions
    
    return predict_proba


def compute_shap_values(model, X_val, feature_names, sample_size=100):
    """
    Compute SHAP values using KernelExplainer.
    
    KernelExplainer is model-agnostic and works with any black-box model.
    It's slower than TreeExplainer but works with neural networks.
    
    Args:
        model: Trained Keras model
        X_val: Validation features
        feature_names: List of feature names
        sample_size: Number of background samples for KernelExplainer
    
    Returns:
        explainer: SHAP KernelExplainer object
        shap_values: SHAP values for validation set
    """
    print("\n" + "=" * 70)
    print("COMPUTING SHAP VALUES")
    print("=" * 70)
    
    # Create prediction function
    predict_fn = create_prediction_function(model)
    
    # Sample background data for KernelExplainer
    # Using a representative sample of training data as background
    # KernelExplainer uses this to establish baseline predictions
    print(f"\n[1/3] Sampling {sample_size} background instances...")
    np.random.seed(42)
    background_indices = np.random.choice(X_val.shape[0], size=sample_size, replace=False)
    X_background = X_val[background_indices]
    print(f"Background data shape: {X_background.shape}")
    
    # Initialize SHAP KernelExplainer
    print("\n[2/3] Initializing SHAP KernelExplainer...")
    print("Note: KernelExplainer is model-agnostic but computationally expensive")
    explainer = shap.KernelExplainer(predict_fn, X_background)
    print("Explainer initialized")
    
    # Compute SHAP values for validation set
    # Use a subset for faster computation (can analyze full set if needed)
    n_explain = min(500, X_val.shape[0])
    X_explain = X_val[:n_explain]
    
    print(f"\n[3/3] Computing SHAP values for {n_explain} validation samples...")
    print("This may take 2-5 minutes depending on hardware...")
    
    shap_values = explainer.shap_values(X_explain, nsamples=100)
    
    print(f"SHAP values computed: shape={shap_values.shape}")
    print(f"Base value (expected model output): {explainer.expected_value:.4f}")
    
    return explainer, shap_values, X_explain


def plot_shap_summary(shap_values, X_explain, feature_names):
    """
    Create SHAP summary plot showing global feature importance.
    
    Summary plot shows:
    - Which features are most important
    - How feature values affect predictions (positive/negative impact)
    - Distribution of feature effects across all samples
    """
    print("\n" + "=" * 70)
    print("GENERATING SHAP SUMMARY PLOT")
    print("=" * 70)
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_explain, feature_names=feature_names, show=False)
    plt.title('SHAP Summary Plot - Global Feature Importance', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    output_path = 'output/figures/shap_summary.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Summary plot saved to {output_path}")
    plt.close()


def plot_shap_bar(shap_values, feature_names):
    """
    Create SHAP bar plot showing mean absolute SHAP values (feature importance).
    """
    print("\n" + "=" * 70)
    print("GENERATING SHAP BAR PLOT")
    print("=" * 70)
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, features=None, feature_names=feature_names, 
                      plot_type='bar', show=False)
    plt.title('SHAP Bar Plot - Mean Feature Importance', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    output_path = 'output/figures/shap_bar.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Bar plot saved to {output_path}")
    plt.close()


def plot_shap_waterfall_examples(explainer, shap_values, X_explain, feature_names, 
                                  y_val, model, n_examples=5):
    """
    Create waterfall plots for individual predictions.
    
    Waterfall plots show:
    - How each feature contributes to a specific prediction
    - Starting from base value (average prediction)
    - Each feature pushes prediction up or down
    - Final prediction value
    
    Args:
        explainer: SHAP explainer object
        shap_values: Computed SHAP values
        X_explain: Data used for explanation
        feature_names: List of feature names
        y_val: True labels for validation set
        n_examples: Number of example predictions to visualize
    """
    print("\n" + "=" * 70)
    print("GENERATING WATERFALL PLOTS FOR INDIVIDUAL PREDICTIONS")
    print("=" * 70)
    
    # Select diverse examples: high churn probability, low churn probability, borderline
    # Create prediction function for the model
    predict_fn = create_prediction_function(model)
    predictions = predict_fn(X_explain)
    
    # Get indices for different prediction ranges
    high_churn_idx = np.argmax(predictions)  # Highest churn probability
    low_churn_idx = np.argmin(predictions)   # Lowest churn probability
    
    # Find borderline cases (predictions near 0.5)
    borderline_distances = np.abs(predictions - 0.5)
    borderline_idx = np.argmin(borderline_distances)
    
    # Get a true positive and false positive if possible
    y_subset = y_val[:len(predictions)]
    true_positive_indices = np.where((predictions > 0.5) & (y_subset == 1))[0]
    false_positive_indices = np.where((predictions > 0.5) & (y_subset == 0))[0]
    
    tp_idx = true_positive_indices[0] if len(true_positive_indices) > 0 else None
    fp_idx = false_positive_indices[0] if len(false_positive_indices) > 0 else None
    
    # Select examples
    example_indices = []
    example_labels = []
    
    if high_churn_idx is not None:
        example_indices.append(high_churn_idx)
        example_labels.append(f"High Churn Risk (P={predictions[high_churn_idx]:.3f}, True={y_subset[high_churn_idx]})")
    
    if low_churn_idx is not None:
        example_indices.append(low_churn_idx)
        example_labels.append(f"Low Churn Risk (P={predictions[low_churn_idx]:.3f}, True={y_subset[low_churn_idx]})")
    
    if borderline_idx is not None:
        example_indices.append(borderline_idx)
        example_labels.append(f"Borderline Case (P={predictions[borderline_idx]:.3f}, True={y_subset[borderline_idx]})")
    
    if tp_idx is not None:
        example_indices.append(tp_idx)
        example_labels.append(f"True Positive (P={predictions[tp_idx]:.3f}, True=1)")
    
    if fp_idx is not None:
        example_indices.append(fp_idx)
        example_labels.append(f"False Positive (P={predictions[fp_idx]:.3f}, True=0)")
    
    # Limit to n_examples
    example_indices = example_indices[:n_examples]
    example_labels = example_labels[:n_examples]
    
    # Generate waterfall plots
    for idx, label in zip(example_indices, example_labels):
        print(f"\nGenerating waterfall plot for: {label}")
        
        # Create explanation object for this instance
        explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X_explain[idx],
            feature_names=feature_names
        )
        
        # Generate waterfall plot
        plt.figure(figsize=(12, 8))
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'SHAP Waterfall Plot - {label}', fontsize=12, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # Save plot
        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')
        output_path = f'output/figures/shap_waterfall_{idx}_{safe_label[:30]}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
        plt.close()


def plot_shap_dependence(shap_values, X_explain, feature_names, top_n=5):
    """
    Create SHAP dependence plots for top features.
    
    Dependence plots show:
    - Relationship between feature value and SHAP value
    - How changing a feature affects prediction
    - Interaction effects with other features (shown by color)
    """
    print("\n" + "=" * 70)
    print("GENERATING SHAP DEPENDENCE PLOTS")
    print("=" * 70)
    
    # Get top N most important features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]
    
    for rank, idx in enumerate(top_indices, 1):
        feature = feature_names[idx]
        print(f"\n[{rank}/{top_n}] Creating dependence plot for: {feature}")
        
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(idx, shap_values, X_explain, 
                            feature_names=feature_names, show=False)
        plt.title(f'SHAP Dependence Plot - {feature}', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        safe_name = feature.replace('/', '_').replace(' ', '_')
        output_path = f'output/figures/shap_dependence_{rank}_{safe_name}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
        plt.close()


def save_shap_values(shap_values, X_explain, feature_names, explainer):
    """
    Save SHAP values and related data for future use.
    """
    print("\n" + "=" * 70)
    print("SAVING SHAP VALUES AND ARTIFACTS")
    print("=" * 70)
    
    # Save as numpy archive
    np.savez('output/shap/shap_values.npz',
             shap_values=shap_values,
             X_explain=X_explain,
             base_value=explainer.expected_value)
    print("SHAP values saved to output/shap/shap_values.npz")
    
    # Save as CSV for easy inspection
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_df.to_csv('output/shap/shap_values.csv', index=False)
    print("SHAP values saved to output/shap/shap_values.csv")
    
    # Save feature importance summary
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=False)
    
    importance_df.to_csv('output/shap/feature_importance.csv', index=False)
    print("Feature importance saved to output/shap/feature_importance.csv")
    
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))


def generate_interpretation_report(shap_values, feature_names, explainer):
    """
    Generate a text report with key insights from SHAP analysis.
    """
    print("\n" + "=" * 70)
    print("GENERATING INTERPRETATION REPORT")
    print("=" * 70)
    
    # Calculate statistics
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    mean_shap = shap_values.mean(axis=0)
    
    # Get top features
    top_10_indices = np.argsort(mean_abs_shap)[-10:][::-1]
    
    report = []
    report.append("=" * 70)
    report.append("SHAP INTERPRETATION REPORT")
    report.append("=" * 70)
    report.append("")
    report.append(f"Base Value (Expected Model Output): {explainer.expected_value:.4f}")
    report.append(f"Number of Samples Analyzed: {shap_values.shape[0]}")
    report.append(f"Number of Features: {shap_values.shape[1]}")
    report.append("")
    report.append("=" * 70)
    report.append("TOP 10 MOST IMPORTANT FEATURES FOR CHURN PREDICTION")
    report.append("=" * 70)
    report.append("")
    
    for rank, idx in enumerate(top_10_indices, 1):
        feature = feature_names[idx]
        mean_impact = mean_shap[idx]
        mean_abs_impact = mean_abs_shap[idx]
        direction = "INCREASES" if mean_impact > 0 else "DECREASES"
        
        report.append(f"{rank}. {feature}")
        report.append(f"   Mean Absolute Impact: {mean_abs_impact:.4f}")
        report.append(f"   Average Direction: {direction} churn probability")
        report.append(f"   Mean SHAP Value: {mean_impact:.4f}")
        report.append("")
    
    report.append("=" * 70)
    report.append("INTERPRETATION GUIDE")
    report.append("=" * 70)
    report.append("")
    report.append("- Positive SHAP values (red) push predictions toward churn (1)")
    report.append("- Negative SHAP values (blue) push predictions away from churn (0)")
    report.append("- Larger absolute values indicate stronger feature influence")
    report.append("- Features at top of summary plot are most important globally")
    report.append("")
    report.append("=" * 70)
    
    # Save report
    report_text = "\n".join(report)
    with open('output/shap/interpretation_report.txt', 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print("\nReport saved to output/shap/interpretation_report.txt")


def main():
    """
    Main SHAP analysis pipeline.
    """
    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY ANALYSIS FOR CHURN PREDICTION")
    print("=" * 70)
    
    # Step 1: Load artifacts
    model, X_val, y_val, feature_names, metadata = load_artifacts()
    
    # Step 2: Compute SHAP values
    explainer, shap_values, X_explain = compute_shap_values(
        model, X_val, feature_names, sample_size=100
    )
    
    # Step 3: Generate visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    plot_shap_summary(shap_values, X_explain, feature_names)
    plot_shap_bar(shap_values, feature_names)
    plot_shap_waterfall_examples(explainer, shap_values, X_explain, feature_names, y_val, model, n_examples=5)
    plot_shap_dependence(shap_values, X_explain, feature_names, top_n=5)
    
    # Step 4: Save SHAP values
    save_shap_values(shap_values, X_explain, feature_names, explainer)
    
    # Step 5: Generate interpretation report
    generate_interpretation_report(shap_values, feature_names, explainer)
    
    print("\n" + "=" * 70)
    print("SHAP ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nGenerated outputs:")
    print("  - output/figures/shap_summary.png (Global feature importance)")
    print("  - output/figures/shap_bar.png (Feature importance ranking)")
    print("  - output/figures/shap_waterfall_*.png (Individual predictions)")
    print("  - output/figures/shap_dependence_*.png (Feature relationships)")
    print("  - output/shap/shap_values.npz (SHAP values)")
    print("  - output/shap/feature_importance.csv (Ranked features)")
    print("  - output/shap/interpretation_report.txt (Analysis summary)")
    print("\nNext step: Run 'streamlit run app.py' for interactive dashboard")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()