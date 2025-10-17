"""# Evaluation metrics

Metrics Evaluation for SaaS Churn Prediction Model

Computes PR/ROC curves, F1 scores, confusion matrix, and threshold tuning.
"""

import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, roc_curve, f1_score, 
    precision_score, recall_score, accuracy_score
)
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings('ignore')

# Create output directories
os.makedirs('output/metrics', exist_ok=True)
os.makedirs('output/figures', exist_ok=True)


def load_model_and_data():
    """Load trained model and test data for evaluation."""
    print("=" * 70)
    print("LOADING MODEL AND TEST DATA")
    print("=" * 70)
    
    # Load model
    print("\n[1/3] Loading trained model...")
    model_path = 'output/models/best_model.keras'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train.py first.")
    
    model = load_model(model_path)
    print(f"✓ Model loaded from {model_path}")
    
    # Load test data
    print("\n[2/3] Loading test data...")
    data = np.load('data/processed_data.npz')
    X_test = data['X_test']
    y_test = data['y_test']
    print(f"✓ Test data: X_test={X_test.shape}, y_test={y_test.shape}")
    
    # Load feature names
    print("\n[3/3] Loading feature names...")
    with open('data/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    print(f"✓ Features loaded: {len(feature_names)} features")
    
    return model, X_test, y_test, feature_names


def compute_threshold_metrics(y_true, y_proba, thresholds=None):
    """
    Compute metrics across different thresholds for threshold tuning.
    
    Args:
        y_true: True binary labels
        y_proba: Predicted probabilities
        thresholds: Array of thresholds to evaluate
    
    Returns:
        DataFrame with metrics for each threshold
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)
    
    metrics_data = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Calculate confusion matrix elements
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics_data.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn
        })
    
    return pd.DataFrame(metrics_data)


def find_optimal_threshold(y_true, y_proba, metric='f1'):
    """
    Find optimal threshold based on specified metric.
    
    Args:
        y_true: True binary labels
        y_proba: Predicted probabilities  
        metric: Metric to optimize ('f1', 'precision', 'recall', 'accuracy')
    
    Returns:
        optimal_threshold, best_score, metrics_df
    """
    print(f"\n FINDING OPTIMAL THRESHOLD (optimizing {metric.upper()})")
    print("-" * 50)
    
    metrics_df = compute_threshold_metrics(y_true, y_proba)
    
    # Find optimal threshold
    optimal_idx = metrics_df[f'{metric}_score' if metric == 'f1' else metric].idxmax()
    optimal_threshold = metrics_df.loc[optimal_idx, 'threshold']
    best_score = metrics_df.loc[optimal_idx, f'{metric}_score' if metric == 'f1' else metric]
    
    print(f" Optimal threshold: {optimal_threshold:.3f}")
    print(f" Best {metric} score: {best_score:.3f}")

    # Show metrics at optimal threshold
    optimal_metrics = metrics_df.loc[optimal_idx]
    print(f"\nMetrics at optimal threshold ({optimal_threshold:.3f}):")
    print(f"  • Accuracy:  {optimal_metrics['accuracy']:.3f}")
    print(f"  • Precision: {optimal_metrics['precision']:.3f}")
    print(f"  • Recall:    {optimal_metrics['recall']:.3f}")
    print(f"  • F1-Score:  {optimal_metrics['f1_score']:.3f}")
    print(f"  • Specificity: {optimal_metrics['specificity']:.3f}")
    
    return optimal_threshold, best_score, metrics_df


def plot_threshold_analysis(metrics_df, save_path='output/figures/threshold_analysis.png'):
    """Plot threshold analysis with multiple metrics."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Main metrics vs threshold
    ax1.plot(metrics_df['threshold'], metrics_df['precision'], 'b-', label='Precision', linewidth=2)
    ax1.plot(metrics_df['threshold'], metrics_df['recall'], 'r-', label='Recall', linewidth=2)
    ax1.plot(metrics_df['threshold'], metrics_df['f1_score'], 'g-', label='F1-Score', linewidth=2)
    ax1.plot(metrics_df['threshold'], metrics_df['accuracy'], 'm-', label='Accuracy', linewidth=2)
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score')
    ax1.set_title('Metrics vs Threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Precision-Recall trade-off
    ax2.plot(metrics_df['recall'], metrics_df['precision'], 'b-', linewidth=2)
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Trade-off')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Confusion Matrix elements
    ax3.plot(metrics_df['threshold'], metrics_df['true_positives'], 'g-', label='True Positives', linewidth=2)
    ax3.plot(metrics_df['threshold'], metrics_df['false_positives'], 'r-', label='False Positives', linewidth=2)
    ax3.plot(metrics_df['threshold'], metrics_df['true_negatives'], 'b-', label='True Negatives', linewidth=2)
    ax3.plot(metrics_df['threshold'], metrics_df['false_negatives'], 'm-', label='False Negatives', linewidth=2)
    ax3.set_xlabel('Threshold')
    ax3.set_ylabel('Count')
    ax3.set_title('Confusion Matrix Elements vs Threshold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Sensitivity vs Specificity
    ax4.plot(metrics_df['threshold'], metrics_df['recall'], 'r-', label='Sensitivity (Recall)', linewidth=2)
    ax4.plot(metrics_df['threshold'], metrics_df['specificity'], 'b-', label='Specificity', linewidth=2)
    ax4.set_xlabel('Threshold')
    ax4.set_ylabel('Score')
    ax4.set_title('Sensitivity vs Specificity')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f" Threshold analysis plot saved: {save_path}")
    return fig


def plot_roc_pr_curves(y_true, y_proba, save_path='output/figures/roc_pr_curves.png'):
    """Plot ROC and Precision-Recall curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    
    ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
    ax1.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    
    ax2.plot(recall, precision, 'g-', linewidth=2, label='PR Curve')
    ax2.axhline(y=y_true.mean(), color='r', linestyle='--', linewidth=1, 
                label=f'Random Classifier (AP = {y_true.mean():.3f})')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f" ROC and PR curves saved: {save_path}")
    return fig


def plot_confusion_matrix(y_true, y_pred, labels=['No Churn', 'Churn'], 
                         save_path='output/figures/confusion_matrix.png'):
    """Plot confusion matrix with annotations."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f" Confusion matrix saved: {save_path}")
    return plt.gcf()


def save_metrics_report(y_true, y_pred, y_proba, optimal_threshold, 
                       save_path='output/metrics/evaluation_report.txt'):
    """Save comprehensive metrics report to file."""
    with open(save_path, 'w') as f:
        f.write("SaaS CHURN PREDICTION - MODEL EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        # Basic metrics
        f.write("CLASSIFICATION METRICS\n")
        f.write("-" * 30 + "\n")
        f.write(f"Optimal Threshold: {optimal_threshold:.3f}\n")
        f.write(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}\n")
        f.write(f"Precision: {precision_score(y_true, y_pred):.3f}\n")
        f.write(f"Recall:    {recall_score(y_true, y_pred):.3f}\n")
        f.write(f"F1-Score:  {f1_score(y_true, y_pred):.3f}\n")
        f.write(f"AUC-ROC:   {roc_auc_score(y_true, y_proba):.3f}\n\n")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        f.write("CONFUSION MATRIX\n")
        f.write("-" * 20 + "\n")
        f.write(f"True Negatives:  {tn}\n")
        f.write(f"False Positives: {fp}\n")
        f.write(f"False Negatives: {fn}\n")
        f.write(f"True Positives:  {tp}\n\n")
        
        # Derived metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        f.write("DERIVED METRICS\n")
        f.write("-" * 20 + "\n")
        f.write(f"Sensitivity (Recall): {sensitivity:.3f}\n")
        f.write(f"Specificity:          {specificity:.3f}\n")
        f.write(f"False Positive Rate:  {fp/(fp+tn):.3f}\n")
        f.write(f"False Negative Rate:  {fn/(fn+tp):.3f}\n\n")
        
        # Classification report
        f.write("DETAILED CLASSIFICATION REPORT\n")
        f.write("-" * 35 + "\n")
        report = classification_report(y_true, y_pred, target_names=['No Churn', 'Churn'], output_dict=False)
        f.write(str(report))
    
    print(f"✓ Evaluation report saved: {save_path}")


def main():
    """Main function to run complete metrics evaluation."""
    print("🎯 SaaS CHURN PREDICTION - METRICS EVALUATION")
    print("=" * 60)
    
    # Load model and data
    model, X_test, y_test, feature_names = load_model_and_data()
    
    # Make predictions
    print("\n📊 GENERATING PREDICTIONS")
    print("-" * 30)
    y_proba = model.predict(X_test, verbose=0).flatten()
    print(f"✓ Predictions generated for {len(y_test)} samples")
    
    # Find optimal threshold
    optimal_threshold, best_f1, metrics_df = find_optimal_threshold(y_test, y_proba, metric='f1')
    y_pred = (y_proba >= optimal_threshold).astype(int)
    
    # Generate visualizations
    print("\n📈 GENERATING VISUALIZATIONS")
    print("-" * 35)
    plot_threshold_analysis(metrics_df)
    plot_roc_pr_curves(y_test, y_proba)
    plot_confusion_matrix(y_test, y_pred)
    
    # Save metrics report
    print("\n📋 SAVING EVALUATION REPORT")
    print("-" * 32)
    save_metrics_report(y_test, y_pred, y_proba, optimal_threshold)
    
    # Save optimal threshold for other scripts
    with open('output/metrics/optimal_threshold.pkl', 'wb') as f:
        pickle.dump(optimal_threshold, f)
    print(f"✓ Optimal threshold saved: output/metrics/optimal_threshold.pkl")
    
    # Save metrics dataframe
    metrics_df.to_csv('output/metrics/threshold_metrics.csv', index=False)
    print(f"✓ Threshold metrics saved: output/metrics/threshold_metrics.csv")
    
    print("\n✅ METRICS EVALUATION COMPLETED")
    print("=" * 40)
    print("Generated files:")
    print("  • output/figures/threshold_analysis.png")
    print("  • output/figures/roc_pr_curves.png") 
    print("  • output/figures/confusion_matrix.png")
    print("  • output/metrics/evaluation_report.txt")
    print("  • output/metrics/optimal_threshold.pkl")
    print("  • output/metrics/threshold_metrics.csv")


if __name__ == "__main__":
    main()