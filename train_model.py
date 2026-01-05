# train_models.py - FIXED VERSION
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare the dataset"""
    data = {
        'Date': ['29/10/2025', '31/10/2025', '04/11/2025', '06/11/2025', '07/11/2025', '10/11/2025', 
                 '11/11/2025', '11/11/2025', '12/11/2025', '13/11/2025', '14/11/2025', '17/11/2025', 
                 '18/11/2025', '20/11/2025', '21/11/2025', '24/11/2025', '25/11/2025', '25/11/2025', 
                 '26/11/2025', '27/11/2025', '01/12/2025', '02/12/2025', '02/12/2025', '03/12/2025', 
                 '04/12/2025', '05/12/2025', '08/12/2025', '09/12/2025', '09/12/2025', '10/12/2025', 
                 '11/12/2025', '12/12/2025', '15/12/2025', '16/12/2025', '16/12/2025', '17/12/2025', 
                 '18/12/2025', '19/12/2025', '22/12/2025', '23/12/2025', '23/12/2025', '24/12/2025', 
                 '26/12/2025', '29/12/2025', '30/12/2025', '30/12/2025', '31/12/2025', '01/01/2026', 
                 '02/01/2026'],
        'DAY': ['Wednesday', 'Friday', 'Tuesday (EXP)', 'Thursday', 'Friday', 'Monday', 
                'Tuesday (EXP)', 'Tuesday(NP)', 'Wednesday', 'Thursday', 'Friday', 'Monday', 
                'Tuesday(NP)', 'Thursday', 'Friday', 'Monday', 'Tuesday (EXP)', 'Tuesday (NP)', 
                'Wednesday', 'Thursday', 'Monday', 'Tuesday (EXP)', 'Tuesday (NP)', 'Wednesday', 
                'Thursday', 'Friday', 'Monday', 'Tuesday (EXP)', 'Tuesday (NP)', 'Wednesday', 
                'Thursday', 'Friday', 'Monday', 'Tuesday (EXP)', 'Tuesday (NP)', 'Wednesday', 
                'Thursday', 'Friday', 'Monday', 'Tuesday(EXP)', 'Tuesday', 'Wednesday', 
                'Friday', 'Monday', 'Tuesday (EXP)', 'Tuesday', 'Wednesday', 'Thursday', 
                'Friday'],
        'OPTION Name': [25950, 25950, 25800, 25700, 25600, 25500, 25600, 25600, 25700, 25850, 
                        25900, 25850, 25950, 26000, 26100, 26050, 26000, 26050, 26000, 26150, 
                        26200, 26200, 26200, 26100, 26000, 26000, 26150, 26000, 26000, 25900, 
                        25850, 25900, 26000, 26000, 26000, 25900, 25850, 25850, 25950, 26150, 
                        26000, 26100, 26100, 26000, 25950, 26000, 26000, 26100, 26150],
        'CE-previous': [155.13, 93.64, 52.111, 88.478, 68.101, 83.599, 53.915, 157.317, 163.18, 
                        146.575, 116.85, 123.82, 191.019, 151.044, 164.328, 95.202, 43.87, 
                        124.927, 87.494, 148.912, 93.357, 43.665, 140.876, 122.426, 111.684, 
                        114.964, 86.55, 30.422, 115.251, 100.86, 82.82, 94.792, 92.332, 58.302, 
                        147.518, 108.445, 102.828, 78.18, 77.9, 44.97, 212.05, 143.459, 100.901, 
                        82.697, 42.722, 103.648, 91.102, 119.67, 73.759],
        'PE- previous': [113.32, 101.6, 59.532, 151.618, 104.304, 59.532, 41.287, 105.78, 95.038, 
                         80.483, 109.265, 51.66, 97.211, 89.544, 53.259, 75.891, 72.98, 154.16, 
                         148.707, 78.72, 52.357, 54.284, 111.028, 102.869, 86.92, 57.605, 43.911, 
                         77.49, 130.175, 117.26, 132.717, 70.684, 40.426, 38.376, 90.2, 108.24, 
                         85.936, 89.995, 49.446, 42.64, 49.32, 55.268, 45.715, 33.702, 36.777, 
                         97.99, 89.052, 56.08, 57.441],
        'PCR': [0.59, 0.44, 0.6, 0.65, 0.56, 0.88, 0.89, 1.07, 0.91, 2.13, 1.08, 1.48, 1.35, 
                1.07, 2.18, 1.35, 0.8, 0.76, 0.7, 1.94, 1.35, 0.57, 0.92, 0.72, 0.73, 1.09, 
                1.27, 0.39, 0.94, 0.68, 0.36, 0.95, 1.47, 1.44, 1.03, 0.73, 0.59, 0.59, 1.57, 
                1.2, 1.36, 1.65, 1.6, 1.34, 0.83, 0.79, 0.7, 1.92, 0.94],
        'OPCR': [0.78, 0.6, 0.66, 0.73, 0.62, 0.89, 0.97, 0.79, 1.04, 1.31, 1.06, 0.81, 1.01, 
                 1.29, 1.51, 1.0, 0.66, 0.73, 0.73, 1.56, 1.13, 0.75, 0.91, 0.73, 0.69, 0.8, 
                 1.23, 0.48, 0.68, 0.67, 0.54, 0.84, 1.17, 1.23, 0.97, 0.68, 0.58, 0.68, 1.12, 
                 1.64, 1.13, 1.08, 0.91, 0.66, 0.56, 0.69, 0.75, 1.35, 0.89],
        'CE – Buy': [0.0, 78.2, 0.0, 0.0, 37.0, 0.0, 53.95, 157.0, 0.0, 136.7, 114.6, 0.0, 0.0, 
                     0.0, 136.0, 0.0, 39.4, 143.1, 0.0, 0.0, 0.0, 21.9, 136.95, 111.15, 98.85, 
                     0.0, 86.0, 16.05, 107.3, 0.0, 82.4, 0.0, 56.9, 28.0, 128.8, 0.0, 0.0, 78.18, 
                     77.9, 44.2, 0.0, 143.0, 0.0, 0.0, 21.95, 96.4, 0.0, 0.0, 0.0],
        'PE- Buy': [96.0, 101.6, 0.0, 122.65, 0.0, 35.95, 41.28, 0.0, 66.25, 0.0, 0.0, 51.66, 
                    95.7, 73.6, 0.0, 51.6, 72.98, 154.1, 117.05, 70.3, 35.15, 0.0, 0.0, 0.0, 
                    0.0, 57.4, 0.0, 0.0, 0.0, 117.26, 131.7, 52.0, 0.0, 0.0, 0.0, 108.24, 85.65, 
                    0.0, 0.0, 33.35, 48.8, 55.25, 0.0, 29.25, 0.0, 0.0, 83.05, 49.4, 49.35],
        'CE – Sell': [0.0, 83.674, 0.0, 0.0, 47.0, 0.0, 63.95, 167.0, 0.0, 147.55, 124.6, 0.0, 
                      0.0, 0.0, 146.0, 0.0, 49.4, 153.6, 0.0, 0.0, 0.0, 31.9, 146.95, 90.0, 
                      108.85, 0.0, 96.0, 0.0, 117.3, 0.0, 92.4, 0.0, 66.9, 0.05, 84.3, 0.0, 0.0, 
                      0.0, 0.0, 54.2, 0.0, 154.0, 0.0, 0.0, 31.95, 106.4, 0.0, 0.0, 0.0],
        'PE – Sell': [102.72, 108.712, 0.0, 131.2355, 0.0, 45.0, 51.0, 0.0, 77.25, 0.0, 0.0, 0.0, 
                      0.0, 83.6, 0.0, 61.6, 82.98, 164.1, 0.0, 80.3, 45.15, 0.0, 0.0, 0.0, 0.0, 
                      0.0, 0.0, 0.0, 0.0, 127.26, 142.7, 62.0, 0.0, 0.0, 0.0, 118.24, 95.65, 0.0, 
                      0.0, 43.35, 0.0, 0.0, 0.0, 39.25, 0.0, 0.0, 93.05, 59.4, 0.0],
        'CE – Profit': [0.0, 410.55, 0.0, 0.0, 750.0, 0.0, 750.0, 750.0, 0.0, 813.75, 750.0, 0.0, 
                        0.0, 0.0, 750.0, 0.0, 750.0, 787.5, 0.0, 0.0, 0.0, 750.0, 750.0, -1586.25, 
                        750.0, 0.0, 750.0, -1203.75, 750.0, 0.0, 750.0, 0.0, 750.0, -2096.25, 
                        -3337.5, 0.0, 0.0, -5863.5, -5842.5, 750.0, 0.0, 825.0, 0.0, 0.0, 750.0, 
                        750.0, 0.0, 0.0, 0.0],
        'PE – Profit': [504.0, 533.4, 0.0, 643.9125, 0.0, 678.75, 729.0, 0.0, 825.0, 0.0, 0.0, 
                        -3874.5, -7177.5, 750.0, 0.0, 750.0, 750.0, 750.0, -8778.75, 750.0, 
                        750.0, 0.0, 0.0, 0.0, 0.0, -4305.0, 0.0, 0.0, 0.0, 750.0, 825.0, 750.0, 
                        0.0, 0.0, 0.0, 750.0, 750.0, 0.0, 0.0, 750.0, -3660.0, -4143.75, 0.0, 
                        750.0, 0.0, 0.0, 750.0, 750.0, -3701.25]
    }
    
    df = pd.DataFrame(data)
    
    # Ensure numeric types
    numeric_cols = ['OPTION Name', 'CE-previous', 'PE- previous', 'PCR', 'OPCR', 
                    'CE – Buy', 'PE- Buy', 'CE – Sell', 'PE – Sell', 'CE – Profit', 'PE – Profit']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    
    # Fill missing target values
    targets = ['CE – Buy', 'PE- Buy', 'CE – Profit', 'PE – Profit']
    df[targets] = df[targets].fillna(0)
    
    return df

def train_and_save_models():
    """Train both models and save them with scalers"""
    df = load_and_prepare_data()
    
    print(f"📊 Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Define features and targets
    features_m1 = ['CE-previous', 'PE- previous', 'PCR', 'OPCR']
    features_m2 = ['CE-previous', 'PE- previous']
    targets = ['CE – Buy', 'PE- Buy', 'CE – Profit', 'PE – Profit']
    
    print("🔧 Preparing Model 1...")
    # Prepare data for Model 1
    X1 = df[features_m1].copy()
    y1 = df[targets].copy()
    
    print(f"   X1 shape: {X1.shape}, y1 shape: {y1.shape}")
    
    # Train-test split (keep same indices for consistency)
    X1_train, X1_test, y1_train, y1_test = train_test_split(
        X1, y1, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"   X1_train shape: {X1_train.shape}, y1_train shape: {y1_train.shape}")
    
    # Scale features for Model 1
    scaler1 = StandardScaler()
    X1_train_scaled = scaler1.fit_transform(X1_train)
    
    # Train Model 1
    model1 = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        n_jobs=-1  # Use all CPU cores
    )
    model1.fit(X1_train_scaled, y1_train)
    print("✅ Model 1 trained successfully")
    
    print("🔧 Preparing Model 2...")
    # Prepare data for Model 2
    X2 = df[features_m2].copy()
    X2['PCR_OPCR_Diff'] = df['PCR'] - df['OPCR']
    y2 = df[targets].copy()
    
    print(f"   X2 shape: {X2.shape}, y2 shape: {y2.shape}")
    
    # Train-test split for Model 2 (with same random state)
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X2, y2, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"   X2_train shape: {X2_train.shape}, y2_train shape: {y2_train.shape}")
    
    # Scale features for Model 2
    scaler2 = StandardScaler()
    X2_train_scaled = scaler2.fit_transform(X2_train)
    
    # Train Model 2
    model2 = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        n_jobs=-1
    )
    model2.fit(X2_train_scaled, y2_train)
    print("✅ Model 2 trained successfully")
    
    # Save models and scalers
    print("💾 Saving models...")
    joblib.dump(model1, 'model1.pkl')
    joblib.dump(scaler1, 'scaler1.pkl')
    joblib.dump(model2, 'model2.pkl')
    joblib.dump(scaler2, 'scaler2.pkl')
    
    # Also save test data for evaluation in Streamlit app
    test_data = {
        'X1_test': X1_test,
        'y1_test': y1_test,
        'X2_test': X2_test,
        'y2_test': y2_test
    }
    joblib.dump(test_data, 'test_data.pkl')
    
    print("🎉 All models and data saved successfully!")
    print("📁 Saved files:")
    print("   - model1.pkl")
    print("   - scaler1.pkl")
    print("   - model2.pkl")
    print("   - scaler2.pkl")
    print("   - test_data.pkl")
    
    # Show model performance
    print("\n📈 Model Performance on Training Data:")
    
    # Model 1 performance
    X1_test_scaled = scaler1.transform(X1_test)
    y1_pred = model1.predict(X1_test_scaled)
    mae1 = np.mean(np.abs(y1_test.values - y1_pred), axis=0)
    print("Model 1 - Mean Absolute Error:")
    print(f"  CE-Buy: {mae1[0]:.2f}")
    print(f"  PE-Buy: {mae1[1]:.2f}")
    print(f"  CE-Profit: {mae1[2]:.2f}")
    print(f"  PE-Profit: {mae1[3]:.2f}")
    
    # Model 2 performance
    X2_test_scaled = scaler2.transform(X2_test)
    y2_pred = model2.predict(X2_test_scaled)
    mae2 = np.mean(np.abs(y2_test.values - y2_pred), axis=0)
    print("\nModel 2 - Mean Absolute Error:")
    print(f"  CE-Buy: {mae2[0]:.2f}")
    print(f"  PE-Buy: {mae2[1]:.2f}")
    print(f"  CE-Profit: {mae2[2]:.2f}")
    print(f"  PE-Profit: {mae2[3]:.2f}")

if __name__ == "__main__":
    train_and_save_models()