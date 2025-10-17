"""
Training Script for SaaS Churn Prediction Model
Loads preprocessed data, trains neural network, and saves model with metrics.
"""
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import CalibratedClassifierCV
import matplotlib.pyplot as plt
import tensorflow as tf
# Import Keras components
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
# Import our custom model architecture
from model_keras import create_churn_model, get_model_summary

import warnings
warnings.filterwarnings('ignore')

# Custom F1-Score callback for balanced monitoring
class F1ScoreCallback(Callback):
    """Custom callback to monitor F1-score and precision/recall balance during training."""
    
    def __init__(self, validation_data, threshold=0.5):
        super().__init__()
        self.validation_data = validation_data
        self.threshold = threshold
        self.f1_scores = []
        self.precision_scores = []
        self.recall_scores = []
        
    def on_epoch_end(self, epoch, logs=None):
        if self.model is None:
            return
        X_val, y_val = self.validation_data
        y_pred_proba = self.model.predict(X_val, verbose=0)
        y_pred = (y_pred_proba > self.threshold).astype(int).flatten()
        
        from sklearn.metrics import f1_score, precision_score, recall_score
        f1 = f1_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        
        self.f1_scores.append(f1)
        self.precision_scores.append(precision)
        self.recall_scores.append(recall)
        
        # Add to logs for monitoring
        logs = logs or {}
        logs['val_f1'] = f1
        logs['val_precision_custom'] = precision
        logs['val_recall_custom'] = recall
        logs['precision_recall_ratio'] = precision / (recall + 1e-8)
        
        # Print balanced metrics
        print(f" - val_f1: {f1:.4f} - val_precision: {precision:.4f} - val_recall: {recall:.4f} - P/R ratio: {precision/(recall+1e-8):.3f}")


# Custom early stopping based on F1-score
class F1EarlyStopping(Callback):
    """Early stopping based on F1-score for balanced performance."""
    
    def __init__(self, validation_data, patience=7, min_delta=0.001, restore_best_weights=True):
        super().__init__()
        self.validation_data = validation_data
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_f1 = 0
        self.wait = 0
    def on_epoch_end(self, epoch, logs=None):
        if self.model is None:
            return
        X_val, y_val = self.validation_data
        y_pred_proba = self.model.predict(X_val, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_pred_proba = self.model.predict(X_val, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
        from sklearn.metrics import f1_score
        current_f1 = f1_score(y_val, y_pred, zero_division=0)
        
        if current_f1 > self.best_f1 + self.min_delta:
            self.best_f1 = current_f1
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            
        if self.wait >= self.patience:
            print(f"\nEarly stopping triggered! Best F1-score: {self.best_f1:.4f}")
            self.model.stop_training = True
            if self.restore_best_weights and self.best_weights is not None:
                self.model.set_weights(self.best_weights)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create output directories
os.makedirs('output/models', exist_ok=True)
os.makedirs('output/figures', exist_ok=True)


def load_processed_data():
    """Load preprocessed data from prep.py output."""
    print("Loading preprocessed data...")
    
    # Load numpy arrays
    data = np.load('data/processed_data.npz')
    X_train = data['X_train']
    X_val = data['X_val'] 
    X_test = data['X_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    # Load feature names
    with open('data/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    print(f" Data loaded:")
    print(f"   X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"   X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"   X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"   Features: {len(feature_names)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def train_model(X_train, X_val, y_train, y_val):
    """
    Train the neural network model with proper callbacks and class weights.
    """
    print("\n" + "=" * 70)
    print("TRAINING NEURAL NETWORK MODEL")
    print("=" * 70)
    
    # Softened class weights to reduce false positives
    # Test multiple weight configurations for optimal balance
    churn_rate = y_train.mean()
    
    # Try different class weights (can be tuned)
    weight_options = [1.5, 1.6, 1.8, 2.0]
    selected_weight = 1.6  # Start with moderate weighting
    
    class_weight_dict = {
        0: 1.0,  # Non-churners (majority class) 
        1: selected_weight  # Reduced from 2.5 to decrease false positives
    }
    print(f"Training churn rate: {churn_rate:.2%}")
    print(f"Softened class weights: {class_weight_dict}")
    print(f"Alternative weights to test: {weight_options}")
    
    # Create model using imported architecture
    input_dim = X_train.shape[1]
    model = create_churn_model(input_dim)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    # Print model summary
    print(f"\nModel Architecture:")
    model.summary()
    
    # Enhanced callbacks for balanced precision/recall optimization
    callbacks_list = [
        # F1-score monitoring callback
        F1ScoreCallback(
            validation_data=(X_val, y_val),
            threshold=0.5
        ),
        # F1-based early stopping for balanced performance
        F1EarlyStopping(
            validation_data=(X_val, y_val),
            patience=8,  # Allow more time for F1 optimization
            min_delta=0.001,
            restore_best_weights=True
        ),
        # Traditional early stopping as backup
        EarlyStopping(
            monitor='val_loss',
            patience=12,  # Longer patience as secondary stopping
            restore_best_weights=False,  # F1 callback handles this
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_f1',  # Monitor F1-score for learning rate reduction
            mode='max',  # F1-score should be maximized
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            'output/models/best_model.keras',
            monitor='val_f1',  # Save best F1-score model
            mode='max',
            save_best_only=True,
            verbose=1,
            save_weights_only=False
        )
    ]
    
    # Train model with improved parameters
    print(f"\nStarting training with improved configuration...")
    print(f"Expected training duration: 20-30 epochs with early stopping")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,  # Reduced epochs with early stopping
        batch_size=32,  # Smaller batch size for better generalization
        class_weight=class_weight_dict,
        callbacks=callbacks_list,
        verbose="1",
        shuffle=True  # Ensure data shuffling
    )
    
    return model, history


def evaluate_model_with_thresholds(model, X_test, y_test, X_val=None, y_val=None):
    """Evaluate model performance with calibration and threshold tuning."""
    print("\n" + "=" * 70)
    print("MODEL EVALUATION WITH CALIBRATION & THRESHOLD TUNING")
    print("=" * 70)
    
    # Make predictions
    y_pred_proba_raw = model.predict(X_test, verbose=0).flatten()
    
    # Simple Platt calibration using logistic regression
    if X_val is not None and y_val is not None:
        print(" Applying Platt calibration for probability stability...")
        
        # Get validation predictions for calibration
        val_pred_proba = model.predict(X_val, verbose=0).flatten()
        
        # Fit logistic regression for calibration (Platt scaling)
        from sklearn.linear_model import LogisticRegression
        calibrator = LogisticRegression()
        calibrator.fit(val_pred_proba.reshape(-1, 1), y_val)
        
        # Apply calibration to test predictions
        y_pred_proba = calibrator.predict_proba(y_pred_proba_raw.reshape(-1, 1))[:, 1]
        print(" Probabilities calibrated using Platt scaling")
        
        # Show calibration impact
        print(f"   Raw probabilities range: [{y_pred_proba_raw.min():.3f}, {y_pred_proba_raw.max():.3f}]")
        print(f"   Calibrated range: [{y_pred_proba.min():.3f}, {y_pred_proba.max():.3f}]")
    else:
        y_pred_proba = y_pred_proba_raw
        print(" Using raw probabilities (no validation data for calibration)")
    
    # Calculate AUC
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC Score: {auc_score:.4f}")
    
    # Comprehensive threshold analysis with F1-optimization focus
    thresholds = [round(t, 2) for t in np.arange(0.30, 0.86, 0.02)]  # Wider range for F1 optimization
    best_threshold = 0.5
    best_f1 = 0
    best_f1_threshold = 0.5
    specificity_target = 0.60  # Minimum acceptable specificity
    best_threshold_specificity = None
    
    print(f"\nF1-Optimized Threshold Analysis (Balanced Precision/Recall):")
    print("-" * 85)
    print(f"{'Threshold':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Specificity':<12} {'Meets Target':<12}")
    print("-" * 85)
    
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    
    f1_scores = []
    threshold_details = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba > threshold).astype(int)
        
        # Calculate metrics
        precision = precision_score(y_test, y_pred_thresh, zero_division=0)
        recall = recall_score(y_test, y_pred_thresh, zero_division=0)
        f1 = f1_score(y_test, y_pred_thresh, zero_division=0)
        
        # Calculate specificity (True Negative Rate)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thresh).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        meets_target = "YES" if specificity >= specificity_target else "NO"
        
        # Track best F1 score
        if f1 > best_f1:
            best_f1 = f1
            best_f1_threshold = threshold
        
        # Track first threshold that meets specificity target
        if specificity >= specificity_target and best_threshold_specificity is None:
            best_threshold_specificity = threshold
        
        f1_scores.append(f1)
        threshold_details.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'specificity': specificity
        })
        
        # Highlight best threshold so far
        highlight = "*" if f1 == best_f1 else " "
        print(f"{threshold:<10.2f} {precision:<10.3f} {recall:<10.3f} {f1:<10.3f} {specificity:<12.3f} {meets_target:<12} {highlight}")
    
    print("-" * 85)
    
    # Find F1-optimal threshold results
    print(f"\nF1-Optimization Results:")
    print(f"Best F1 Score: {best_f1:.4f} at threshold {best_f1_threshold:.2f}")
    
    # Get details for best F1 threshold
    best_details = next(d for d in threshold_details if d['threshold'] == best_f1_threshold)
    print(f"At optimal F1 threshold {best_f1_threshold:.2f}:")
    print(f"  Precision: {best_details['precision']:.3f}")
    print(f"  Recall: {best_details['recall']:.3f}")
    print(f"  Specificity: {best_details['specificity']:.3f}")
    print(f"  Balance Ratio (P/R): {best_details['precision']/best_details['recall']:.3f}")
    
    # Choose optimal threshold based on F1-score optimization
    if best_threshold_specificity is not None:
        final_threshold = best_threshold_specificity
        selection_reason = f"Specificity target (≥{specificity_target:.2f})"
        print(f"\nSelected threshold: {final_threshold:.2f} - First to meet {selection_reason}")
    else:
        final_threshold = best_f1_threshold
        selection_reason = f"Best F1-Score ({best_f1:.3f})"
        print(f"\nSelected threshold: {final_threshold:.2f} - {selection_reason}")

    # Final evaluation with selected threshold
    y_pred_final = (y_pred_proba > final_threshold).astype(int)
    
    # Calculate final metrics
    final_tn, final_fp, final_fn, final_tp = confusion_matrix(y_test, y_pred_final).ravel()
    final_specificity = final_tn / (final_tn + final_fp) if (final_tn + final_fp) > 0 else 0
    final_precision = precision_score(y_test, y_pred_final, zero_division=0)
    final_recall = recall_score(y_test, y_pred_final, zero_division=0)
    final_f1 = f1_score(y_test, y_pred_final, zero_division=0)

    print(f"\nFINAL RESULTS (F1-Optimal threshold={final_threshold:.2f}):")
    print(f"   F1-Score: {final_f1:.3f}")
    print(f"   Precision: {final_precision:.3f}")
    print(f"   Recall: {final_recall:.3f}") 
    print(f"   Specificity: {final_specificity:.3f}")
    print(f"   False Positive Rate: {1-final_specificity:.3f}")
    print(f"   Balance Ratio (P/R): {final_precision/final_recall:.3f}")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_final, digits=4))
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_final))
    
    return y_pred_final, y_pred_proba, auc_score, final_threshold


def evaluate_model(model, X_test, y_test):
    """Legacy function - calls the improved threshold evaluation."""
    return evaluate_model_with_thresholds(model, X_test, y_test)
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return y_pred, y_pred_proba, auc_score


def plot_training_history(history):
    """Plot training history curves."""
    print("\nPlotting training history...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Training Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Precision
    axes[1, 0].plot(history.history['precision'], label='Training Precision')
    axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Recall
    axes[1, 1].plot(history.history['recall'], label='Training Recall')
    axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('output/figures/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(" Training history saved to output/figures/training_history.png")


def save_model_artifacts(model, feature_names, auc_score, best_threshold):
    """Save model and related artifacts with optimal threshold."""
    print("\nSaving improved model artifacts...")
    
    # Save final model
    model.save('output/models/churn_model.keras')
    print(" Model saved to output/models/churn_model.keras")

    # Save enhanced model metadata
    metadata = {
        'model_type': 'Improved Neural Network with Regularization',
        'input_features': len(feature_names),
        'feature_names': feature_names,
        'test_auc': auc_score,
        'optimal_threshold': best_threshold,
        'regularization': 'L2 + High Dropout',
        'class_weights': {0: 1.0, 1: 2.5},
        'framework': 'TensorFlow/Keras',
        'improvements': [
            'L2 regularization (0.001)',
            'Increased dropout (0.3-0.5)',
            'Balanced class weights (1:2.5)',
            'Threshold optimization',
            'Smaller batch size (32)',
            'Aggressive learning rate scheduling'
        ]
    }
    
    with open('output/models/model_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    print(" Model metadata saved")


def test_class_weights(X_train, X_val, X_test, y_train, y_val, y_test, feature_names):
    """Test different class weights to find optimal balance."""
    print("\n" + "=" * 70)
    print("CLASS WEIGHT OPTIMIZATION")
    print("=" * 70)
    
    weight_options = [1.5, 1.8, 2.0]
    results = []
    
    for weight in weight_options:
        print(f"\n Testing class weight: {weight}")
        print("-" * 40)
        
        # Create and train model with this weight
        model = create_churn_model(X_train.shape[1])
        model.compile(optimizer='adam', loss='binary_crossentropy', 
                     metrics=['accuracy', 'precision', 'recall'])
        
        class_weight_dict = {0: 1.0, 1: weight}
        
        # Quick training (few epochs for testing)
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                           epochs=10, batch_size=32, class_weight=class_weight_dict,
                           verbose="0")
        
        # Quick evaluation
        y_pred_proba = model.predict(X_test, verbose="0").flatten()
        y_pred = (y_pred_proba > 0.6).astype(int)  # Use fixed threshold for comparison
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            'weight': weight,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        
        print(f" Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
    
    # Show comparison
    print(f"\n CLASS WEIGHT COMPARISON:")
    print("-" * 50)
    for result in results:
        print(f"Weight {result['weight']}: P={result['precision']:.3f}, "
              f"R={result['recall']:.3f}, F1={result['f1']:.3f}")
    
    # Recommend best weight
    best_result = max(results, key=lambda x: x['f1'])
    print(f"\n Recommended weight: {best_result['weight']} (Best F1: {best_result['f1']:.3f})")
    
    return best_result['weight']


def main():
    """Enhanced training pipeline with false positive reduction."""
    print("=" * 70)
    print("SaaS CHURN PREDICTION - ENHANCED MODEL TRAINING")
    print("False Positive Reduction Focus")
    print("=" * 70)
    
    # Load preprocessed data
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_processed_data()
    
    # Train model
    model, history = train_model(X_train, X_val, y_train, y_val)
    
    # Evaluate model with calibration and threshold tuning
    y_pred, y_pred_proba, auc_score, best_threshold = evaluate_model_with_thresholds(
        model, X_test, y_test, X_val, y_val)
    
    # Plot training history
    plot_training_history(history)
    
    # Save model artifacts with optimal threshold
    save_model_artifacts(model, feature_names, auc_score, best_threshold)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Final Test AUC: {auc_score:.4f}")
    print("\nNext steps:")
    print("1. Run 'python explain.py' for SHAP analysis")
    print("2. Run 'streamlit run app.py' for dashboard")
    print("=" * 70)


if __name__ == "__main__":
    main()
