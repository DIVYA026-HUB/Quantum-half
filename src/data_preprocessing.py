import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

def generate_synthetic_cert_data(num_samples=1000, anomaly_ratio=0.05):
    """
    Generates a synthetic dataset mimicking the CERT Insider Threat dataset.
    Normal behavior: 
      - Average login time: between 8 AM and 10 AM.
      - Login frequency: ~1-3 times per day.
      - Number of files accessed: ~10-50 per day.
      - USB usage count: ~0-2 per day.
      - After-hours access: ~0.
      
    Anomalous behavior (Insider Threat):
      - Average login time: unusual (e.g., 2 AM).
      - Login frequency: very high or low.
      - Number of files accessed: unexpectedly high (data exfiltration).
      - USB usage count: high (data exfiltration).
      - After-hours access: high.
    """
    np.random.seed(42)
    
    num_anomalies = int(num_samples * anomaly_ratio)
    num_normal = num_samples - num_anomalies
    
    # ---------------- Normal Data ---------------- #
    # Feature 1: Login Frequency (logins per week)
    norm_login_freq = np.random.normal(15, 3, num_normal)
    # Feature 2: Approx Login Time (Hour of day 0-24)
    norm_avg_login_time = np.random.normal(9, 1, num_normal)  # ~9 AM
    # Feature 3: Number of Files Accessed (per week)
    norm_files_accessed = np.random.normal(150, 30, num_normal)
    # Feature 4: USB Usage Count (per week)
    norm_usb_usage = np.random.poisson(2, num_normal)
    # Feature 5: After-Hours Access Count (per week)
    norm_after_hours = np.random.poisson(0.5, num_normal)
    
    normal_data = pd.DataFrame({
        'login_freq': norm_login_freq,
        'avg_login_time': norm_avg_login_time,
        'files_accessed': norm_files_accessed,
        'usb_usage': norm_usb_usage,
        'after_hours': norm_after_hours,
        'label': 0  # 0 indicates normal
    })
    
    # ---------------- Anomalous Data ---------------- #
    anom_login_freq = np.random.normal(35, 10, num_anomalies)  # High frequency
    anom_avg_login_time = np.random.uniform(0, 5, num_anomalies)  # 12 AM to 5 AM
    anom_files_accessed = np.random.normal(800, 200, num_anomalies) # Mass access
    anom_usb_usage = np.random.poisson(15, num_anomalies) # High USB usage
    anom_after_hours = np.random.poisson(8, num_anomalies) # High after hours
    
    anom_data = pd.DataFrame({
        'login_freq': anom_login_freq,
        'avg_login_time': anom_avg_login_time,
        'files_accessed': anom_files_accessed,
        'usb_usage': anom_usb_usage,
        'after_hours': anom_after_hours,
        'label': 1  # 1 indicates anomaly
    })
    
    data = pd.concat([normal_data, anom_data], ignore_index=True)
    
    # Ensure no negative values where impossible
    features_to_clip = ['login_freq', 'files_accessed', 'usb_usage', 'after_hours']
    data[features_to_clip] = data[features_to_clip].clip(lower=0)
    data['avg_login_time'] = data['avg_login_time'].clip(lower=0, upper=23.99)
    
    # Shuffle dataset
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return data

def load_and_preprocess_data(samples=1000, test_size=0.2, use_synthetic=True, file_path='cert_dataset.csv'):
    """
    Loads and preprocesses the dataset.
    """
    if use_synthetic or not os.path.exists(file_path):
        print(f"Generating synthetic data with {samples} samples...")
        df = generate_synthetic_cert_data(num_samples=samples)
    else:
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        
    X = df.drop(columns=['label'])
    y = df['label'].values
    
    # Mapping labels: SVMs typically use -1 and 1
    y_svm = np.where(y == 0, -1, 1)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y_svm, test_size=test_size, random_state=42, stratify=y_svm)
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(samples=1000)
    print("Data shape:", X_train.shape, X_test.shape)
    print("Class distribution (train):", np.unique(y_train, return_counts=True))
    print("Class distribution (test):", np.unique(y_test, return_counts=True))
    print("Feature 0 train min-max:", X_train[:, 0].min(), X_train[:, 0].max())
