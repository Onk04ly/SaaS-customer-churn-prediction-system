"""
Neural Network Architecture for SaaS Churn Prediction
Defines MLP (Multilayer Perceptron) with dropout, dense layers, and regularization.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Activation, Dropout
from tensorflow.keras import regularizers


def create_churn_model(input_dim):
    """
    Create neural network architecture for churn prediction.
    
    Architecture:
    - Input/Feature extraction layer (128 neurons)
    - Three hidden layers with progressive dimensionality reduction (64→32→16)
    - Batch normalization for stable training
    - Dropout for regularization (0.5→0.5→0.4→0.3)
    - L2 regularization to prevent overfitting
    - Sigmoid output for binary classification
    
    Args:
        input_dim (int): Number of input features
        
    Returns:
        keras.Sequential: Compiled neural network model
    """
    model = Sequential([
        # Input/Feature extraction layer with L2 regularization
        Dense(128, input_dim=input_dim, 
              kernel_regularizer=regularizers.l2(0.001),
              name='feature_dense_128'),
        BatchNormalization(name='feature_bn'),
        Activation('relu', name='feature_relu'),
        Dropout(0.5, name='feature_dropout'),
        
        # First hidden layer - Pattern recognition
        Dense(64, kernel_regularizer=regularizers.l2(0.001),
              name='encoder_dense_64'),
        BatchNormalization(name='encoder_bn'),
        Activation('relu', name='encoder_relu'), 
        Dropout(0.5, name='encoder_dropout'),
        
        # Second hidden layer - Feature compression
        Dense(32, kernel_regularizer=regularizers.l2(0.001),
              name='compress_dense_32'),
        BatchNormalization(name='compress_bn'),
        Activation('relu', name='compress_relu'),
        Dropout(0.4, name='compress_dropout'),
        
        # Third hidden layer - Decision boundary learning
        Dense(16, kernel_regularizer=regularizers.l2(0.001),
              name='decision_dense_16'),
        BatchNormalization(name='decision_bn'),
        Activation('relu', name='decision_relu'),
        Dropout(0.3, name='decision_dropout'),
        
        # Output/Classification layer with lighter L2 to temper extreme probabilities
        Dense(1, activation='sigmoid', 
              kernel_regularizer=regularizers.l2(1e-4),
              name='classifier_output')
    ])
    
    return model


def get_model_summary():
    """
    Get a summary of the model architecture.
    
    Returns:
        dict: Model architecture details
    """
    return {
        'model_type': 'Multilayer Perceptron (MLP)',
        'layers': [
            {'type': 'Dense', 'neurons': 128, 'activation': 'ReLU', 'regularization': 'L2(0.001)', 'dropout': 0.5},
            {'type': 'Dense', 'neurons': 64, 'activation': 'ReLU', 'regularization': 'L2(0.001)', 'dropout': 0.5},
            {'type': 'Dense', 'neurons': 32, 'activation': 'ReLU', 'regularization': 'L2(0.001)', 'dropout': 0.4},
            {'type': 'Dense', 'neurons': 16, 'activation': 'ReLU', 'regularization': 'L2(0.001)', 'dropout': 0.3},
            {'type': 'Dense', 'neurons': 1, 'activation': 'Sigmoid', 'regularization': 'L2(1e-4)', 'dropout': None}
        ],
        'total_layers': 5,
        'regularization_strategy': 'L2 + Dropout + BatchNormalization',
        'architecture_pattern': 'Funnel (128→64→32→16→1)',
        'target_task': 'Binary Classification (Churn Prediction)'
    }


def create_model_variants():
    """
    Create different model variants for experimentation.
    
    Returns:
        dict: Dictionary of model variants
    """
    variants = {
        'standard': create_churn_model,
        'lightweight': lambda input_dim: Sequential([
            Dense(64, input_dim=input_dim, activation='relu', name='light_dense_64'),
            Dropout(0.3, name='light_dropout'),
            Dense(32, activation='relu', name='light_dense_32'),
            Dropout(0.2, name='light_dropout_2'),
            Dense(1, activation='sigmoid', name='light_output')
        ]),
        'deep': lambda input_dim: Sequential([
            Dense(256, input_dim=input_dim, activation='relu', name='deep_dense_256'),
            BatchNormalization(name='deep_bn_1'),
            Dropout(0.4, name='deep_dropout_1'),
            Dense(128, activation='relu', name='deep_dense_128'),
            BatchNormalization(name='deep_bn_2'),
            Dropout(0.4, name='deep_dropout_2'),
            Dense(64, activation='relu', name='deep_dense_64'),
            BatchNormalization(name='deep_bn_3'),
            Dropout(0.3, name='deep_dropout_3'),
            Dense(32, activation='relu', name='deep_dense_32'),
            Dropout(0.2, name='deep_dropout_4'),
            Dense(1, activation='sigmoid', name='deep_output')
        ])
    }
    
    return variants


if __name__ == "__main__":
    # Demo usage
    print("=" * 60)
    print("SaaS Churn Prediction - Neural Network Architecture")
    print("=" * 60)
    
    # Create sample model
    sample_model = create_churn_model(input_dim=27)
    
    # Display architecture
    print("\nModel Architecture:")
    sample_model.summary()
    
    # Display model details
    print("\nArchitecture Details:")
    summary = get_model_summary()
    for key, value in summary.items():
        if key != 'layers':
            print(f"  {key}: {value}")
    
    print("\nLayer Details:")
    for i, layer in enumerate(summary['layers'], 1):
        print(f"  Layer {i}: {layer}")
    
    print(f"\nTotal Parameters: {sample_model.count_params():,}")
    print("Ready for training!")
