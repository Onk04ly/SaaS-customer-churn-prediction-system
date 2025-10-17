"""
Data Preprocessing Pipeline for IBM Telco Customer Churn Dataset
Loads, cleans, encodes, engineers features, and splits data with temporal awareness.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Create output directories
os.makedirs('output/scalers', exist_ok=True)
os.makedirs('data', exist_ok=True)


def load_telco_data(filepath='data/Telco_customer_churn.csv'):
    """
    Load the IBM Telco Customer Churn dataset.
    Handles common column name variations.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}\n"
            "Please download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
        )
    
    df = pd.read_csv(filepath)
    print(f" Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Standardize column names (handle variations)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Comprehensive column mapping for Telco dataset
    # After str.lower().str.replace(' ', '_'), columns become:
    # 'customerid', 'tenure_months', 'monthly_charges', etc.
    
    rename_map = {
        'customer_id': 'customerid',
        'tenure_months': 'tenure',
        'monthly_charges': 'monthlycharges',
        'total_charges': 'totalcharges',
        'payment_method': 'paymentmethod',
        'internet_service': 'internetservice',
        'online_security': 'onlinesecurity',
        'online_backup': 'onlinebackup',
        'device_protection': 'deviceprotection',
        'tech_support': 'techsupport',
        'streaming_tv': 'streamingtv',
        'streaming_movies': 'streamingmovies',
        'multiple_lines': 'multiplelines',
        'senior_citizen': 'seniorcitizen',
        'phone_service': 'phoneservice',
        'paperless_billing': 'paperlessbilling',
        'churn_label': 'churn_label_original',
        'churn_score': 'churn_score_original',
        'churn_reason': 'churn_reason_original'
    }
    
    # Apply renaming only for columns that exist
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df.rename(columns=existing_renames, inplace=True)
    print(f"Standardized {len(existing_renames)} column names")
    
    # Create target variable from churn_value (already 0/1)
    if 'churn_value' in df.columns:
        df['churn'] = df['churn_value'].astype(int)
        print("Created 'churn' target from 'churn_value'")
    else:
        raise ValueError("churn_value column not found")
    
    # Drop columns we don't need for modeling
    drop_cols = ['count', 'country', 'state', 'city', 'zip_code', 
                 'lat_long', 'latitude', 'longitude', 'cltv',
                 'churn_label_original', 'churn_score_original', 
                 'churn_reason_original', 'churn_value']
    drop_cols_existing = [col for col in drop_cols if col in df.columns]
    if drop_cols_existing:
        df.drop(columns=drop_cols_existing, inplace=True)
        print(f"Dropped {len(drop_cols_existing)} non-predictive columns")
    
    print(f"\nFinal columns: {df.columns.tolist()}")
    
    return df


def explore_data(df):
    """
    Perform initial exploratory data analysis.
    """
    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    
    print(f"\n Dataset Shape: {df.shape}")
    print(f"\n Column Names:\n{df.columns.tolist()}")
    
    print("\n Data Types:")
    print(df.dtypes.value_counts())
    
    print("\n❓ Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values detected")
    
    print("\n Numerical Columns Summary:")
    print(df.describe())
    
    # Churn distribution
    if 'churn' in df.columns:
        print("\n Target Distribution (Churn):")
        churn_dist = df['churn'].value_counts()
        print(churn_dist)
        if len(churn_dist) > 0:
            churn_rate = df['churn'].value_counts(normalize=True)
            print(f"\nChurn Rate: {churn_rate.get(1, churn_rate.get('Yes', 0))*100:.2f}%")


def clean_data(df):
    """
    Clean and preprocess the Telco dataset.
    Handles missing values, data types, and inconsistencies.
    """
    print("\n" + "=" * 70)
    print("DATA CLEANING")
    print("=" * 70)
    
    initial_shape = df.shape
    print(f"Initial shape: {initial_shape}")
    
    # 1. Remove duplicates based on customerid
    if 'customerid' in df.columns:
        df = df.drop_duplicates(subset='customerid', keep='first')
        print(f"Removed {initial_shape[0] - df.shape[0]} duplicate customers")
    
    # 2. Fix TotalCharges (common issue: whitespace causes type error)
    if 'totalcharges' in df.columns:
        # Convert to numeric, coerce errors to NaN
        df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
        
        # Fill NaN with MonthlyCharges * tenure (logical imputation)
        nan_mask = df['totalcharges'].isna()
        if nan_mask.sum() > 0:
            print(f"Found {nan_mask.sum()} NaN in TotalCharges, imputing...")
            df.loc[nan_mask, 'totalcharges'] = \
                df.loc[nan_mask, 'monthlycharges'] * df.loc[nan_mask, 'tenure']
    
    # 3. Convert binary Yes/No columns to 0/1
    binary_cols = ['partner', 'dependents', 'phoneservice', 'paperlessbilling']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
            print(f"Converted {col} to binary (0/1)")
    
    # 4. Handle 'No internet service' / 'No phone service' → Map to 'No'
    service_cols = ['onlinesecurity', 'onlinebackup', 'deviceprotection',
                   'techsupport', 'streamingtv', 'streamingmovies', 'multiplelines']
    for col in service_cols:
        if col in df.columns:
            df[col] = df[col].replace({
                'No internet service': 'No',
                'No phone service': 'No'
            })
    
    # 5. Convert service binary columns to 0/1
    for col in service_cols:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # 6. Handle SeniorCitizen (convert Yes/No to 1/0)
    if 'seniorcitizen' in df.columns:
        if df['seniorcitizen'].dtype == 'object':
            df['seniorcitizen'] = df['seniorcitizen'].map({'Yes': 1, 'No': 0})
        df['seniorcitizen'] = df['seniorcitizen'].astype(int)
    
    # 7. Convert gender to binary
    if 'gender' in df.columns:
        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    
    # 8. Handle target variable (already created in load_telco_data)
    if 'churn' in df.columns:
        df['churn'] = df['churn'].astype(int)
    else:
        raise ValueError("Churn column missing after preprocessing")
    
    # 9. Drop any remaining rows with NaN
    before_drop = df.shape[0]
    df = df.dropna()
    if before_drop - df.shape[0] > 0:
        print(f"Dropped {before_drop - df.shape[0]} rows with remaining NaN values")
    
    print(f"\nFinal shape after cleaning: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    
    return df


def engineer_features(df):
    """
    Create additional features to improve model performance.
    """
    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING")
    print("=" * 70)
    
    # 1. Average monthly charges per tenure month
    if 'totalcharges' in df.columns and 'tenure' in df.columns:
        df['avg_monthly_spend'] = df['totalcharges'] / (df['tenure'] + 1)  # +1 to avoid division by zero
        print(" Created: avg_monthly_spend")
    
    # 2. Tenure groups (new, established, loyal)
    if 'tenure' in df.columns:
        df['tenure_group'] = pd.cut(df['tenure'], 
                                     bins=[0, 12, 36, 100], 
                                     labels=['new', 'established', 'loyal'])
        print(" Created: tenure_group")
    
    # 3. Service bundle count (how many services customer uses)
    service_features = ['phoneservice', 'multiplelines', 'onlinesecurity', 
                       'onlinebackup', 'deviceprotection', 'techsupport', 
                       'streamingtv', 'streamingmovies']
    available_services = [col for col in service_features if col in df.columns]
    if available_services:
        df['service_count'] = df[available_services].sum(axis=1)
        print(f" Created: service_count (sum of {len(available_services)} services)")
    
    # 4. Monthly charges relative to tenure (price sensitivity)
    if 'monthlycharges' in df.columns and 'tenure' in df.columns:
        df['charge_per_tenure'] = df['monthlycharges'] / (df['tenure'] + 1)
        print(" Created: charge_per_tenure")
    
    # 5. Has premium services (tech support + online security)
    if 'techsupport' in df.columns and 'onlinesecurity' in df.columns:
        df['has_premium_support'] = ((df['techsupport'] == 1) & 
                                     (df['onlinesecurity'] == 1)).astype(int)
        print(" Created: has_premium_support")
    
    return df


def encode_categorical_features(df):
    """
    Encode remaining categorical variables.
    Use Label Encoding for ordinal, One-Hot for nominal.
    """
    print("\n" + "=" * 70)
    print("ENCODING CATEGORICAL FEATURES")
    print("=" * 70)
    
    encoders = {}
    
    # Ordinal: Contract (Month-to-month < One year < Two year)
    if 'contract' in df.columns:
        contract_mapping = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        df['contract_encoded'] = df['contract'].map(contract_mapping)
        encoders['contract'] = contract_mapping
        print(f" Encoded contract (ordinal): {contract_mapping}")
    
    # Ordinal: Internet Service (No < DSL < Fiber optic)
    if 'internetservice' in df.columns:
        internet_mapping = {'No': 0, 'DSL': 1, 'Fiber optic': 2}
        df['internetservice_encoded'] = df['internetservice'].map(internet_mapping)
        encoders['internetservice'] = internet_mapping
        print(f" Encoded internetservice: {internet_mapping}")

    # Nominal: Payment Method (use one-hot encoding)
    if 'paymentmethod' in df.columns:
        payment_dummies = pd.get_dummies(df['paymentmethod'], prefix='payment', drop_first=True)
        df = pd.concat([df, payment_dummies], axis=1)
        print(f" One-hot encoded paymentmethod: {payment_dummies.columns.tolist()}")
    
    # Nominal: Tenure Group (if created)
    if 'tenure_group' in df.columns:
        tenure_dummies = pd.get_dummies(df['tenure_group'], prefix='tenure_grp', drop_first=True)
        df = pd.concat([df, tenure_dummies], axis=1)
        print(f" One-hot encoded tenure_group: {tenure_dummies.columns.tolist()}")
    
    # Save encoders
    with open('output/scalers/label_encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    
    return df, encoders


def create_temporal_column(df, reference_date='2024-12-01'):
    """
    Create signup_date from tenure for temporal splitting.
    Prevents data leakage by ensuring train is from past, test is from future.
    """
    print("\n" + "=" * 70)
    print("CREATING TEMPORAL COLUMN")
    print("=" * 70)
    
    if 'tenure' not in df.columns:
        raise ValueError("Tenure column not found - cannot create temporal split")
    
    # Reference date (assume data snapshot date)
    as_of_date = pd.Timestamp(reference_date)
    
    # Calculate signup_date: as_of_date - tenure_months
    df['signup_date'] = as_of_date - pd.to_timedelta(df['tenure'] * 30.44, unit='D')

    print(f" Created signup_date column")
    print(f"   Range: {df['signup_date'].min().date()} to {df['signup_date'].max().date()}")
    print(f"   This enables temporal train/val/test splitting to prevent leakage")
    
    return df


def temporal_split(df, test_size=0.15, val_size=0.15):
    """
    Split data temporally to prevent data leakage.
    Oldest customers → Train
    Middle customers → Validation
    Newest customers → Test
    """
    print("\n" + "=" * 70)
    print("TEMPORAL DATA SPLITTING")
    print("=" * 70)
    
    # Sort by signup_date (oldest first)
    df = df.sort_values('signup_date').reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * (1 - test_size - val_size))
    val_end = int(n * (1 - test_size))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    print(f"Train: {len(train_df):,} samples ({train_df['signup_date'].min().date()} to {train_df['signup_date'].max().date()})")
    print(f"Val:   {len(val_df):,} samples ({val_df['signup_date'].min().date()} to {val_df['signup_date'].max().date()})")
    print(f"Test:  {len(test_df):,} samples ({test_df['signup_date'].min().date()} to {test_df['signup_date'].max().date()})")
    
    print(f"\n Churn rates:")
    print(f"   Train: {train_df['churn'].mean():.2%}")
    print(f"   Val:   {val_df['churn'].mean():.2%}")
    print(f"   Test:  {test_df['churn'].mean():.2%}")
    
    return train_df, val_df, test_df


def prepare_features(train_df, val_df, test_df):
    """
    Extract feature matrices and scale numerical features.
    """
    print("\n" + "=" * 70)
    print("FEATURE MATRIX PREPARATION")
    print("=" * 70)
    
    # Define columns to exclude (add all churn-related columns except our target)
    exclude_cols = ['customerid', 'signup_date', 'churn', 
                   'churn_value', 'churn_label', 'churn_score', 'churn_reason',
                   'contract', 'internetservice', 'paymentmethod', 'tenure_group']
    
    # Get feature columns (all except excluded)
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    print(f"\n Using {len(feature_cols)} features:")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {col}")
    
    # Extract features and target
    X_train = train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values
    
    y_train = train_df['churn'].values
    y_val = val_df['churn'].values
    y_test = test_df['churn'].values
    
    # Scale features (fit on train only!)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Save scaler
    with open('output/scalers/feature_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n Feature matrix shapes:")
    print(f"   X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"   X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"   X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_cols


def save_processed_data(train_df, val_df, test_df, X_train, X_val, X_test,
                       y_train, y_val, y_test, feature_names):
    """
    Save processed datasets for reproducibility.
    """
    # Save splits as CSV
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/val.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    
    # Save numpy arrays for fast loading during training
    np.savez('data/processed_data.npz',
             X_train=X_train, X_val=X_val, X_test=X_test,
             y_train=y_train, y_val=y_val, y_test=y_test)
    
    # Save feature names
    with open('data/feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_names))
    
    print("\n Processed data saved to data/ directory")


def main():
    """
    Main preprocessing pipeline.
    """
    print("\n" + "=" * 70)
    print(" TELCO CUSTOMER CHURN - DATA PREPROCESSING PIPELINE")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n[Step 1/8] Loading dataset...")
    df = load_telco_data('data/Telco_customer_churn.csv')
    
    # Step 2: Explore data
    print("\n[Step 2/8] Exploring data...")
    explore_data(df)
    
    # Step 3: Clean data
    print("\n[Step 3/8] Cleaning data...")
    df = clean_data(df)
    
    # Step 4: Engineer features
    print("\n[Step 4/8] Engineering features...")
    df = engineer_features(df)
    
    # Step 5: Encode categorical features
    print("\n[Step 5/8] Encoding categorical features...")
    df, encoders = encode_categorical_features(df)
    
    # Step 6: Create temporal column
    print("\n[Step 6/8] Creating temporal column...")
    df = create_temporal_column(df)
    
    # Step 7: Temporal split (prevents data leakage)
    print("\n[Step 7/8] Performing temporal split...")
    train_df, val_df, test_df = temporal_split(df)
    
    # Step 8: Prepare feature matrices and scale
    print("\n[Step 8/8] Preparing features and scaling...")
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names = \
        prepare_features(train_df, val_df, test_df)
    
    # Save processed data
    save_processed_data(train_df, val_df, test_df, X_train, X_val, X_test,
                       y_train, y_val, y_test, feature_names)
    
    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print("\n Next step: We need to train the model.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()