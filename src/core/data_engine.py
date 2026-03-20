import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class BehaviorGenerator:
    def __init__(self, num_users=10):
        self.num_users = num_users
        self.user_ids = [f"USR{i:03d}" for i in range(1, num_users + 1)]
        self.base_profiles = self._init_base_profiles()

    def _init_base_profiles(self):
        """Creates a stable behavioral baseline for each user."""
        profiles = {}
        for uid in self.user_ids:
            profiles[uid] = {
                'avg_login': np.random.uniform(8, 10), # Morning person
                'files_freq': np.random.uniform(20, 50),
                'usb_freq': 0.02, # Reduced noise for clean dashboard
                'failed_logins': 0.01, # Reduced noise
                'email_vol': np.random.uniform(5, 15)
            }
        return profiles

    def generate_timeline(self, days=14, anomaly_uid=None, attack_type="None"):
        """Generates daily activity logs with specific attack signatures."""
        data = []
        start_date = datetime.now() - timedelta(days=days)
        
        for day in range(days):
            current_date = start_date + timedelta(days=day)
            for uid in self.user_ids:
                prof = self.base_profiles[uid]
                
                # Default Normal Behavior
                login_time = np.random.normal(prof['avg_login'], 0.5)
                files = np.random.poisson(prof['files_freq'])
                usb = np.random.poisson(prof['usb_freq'])
                failed = np.random.poisson(prof['failed_logins'])
                email = np.random.normal(prof['email_vol'], 2)
                is_anomaly = 0
                threat_tag = "Normal"

                # Injection logic (Injection affects all logs during active attack for real-time visibility)
                if uid == anomaly_uid:
                    is_anomaly = 1
                    if attack_type == "Data Exfiltration":
                        files *= np.random.uniform(5, 10)
                        usb = np.random.randint(5, 15)
                        threat_tag = "Data Exfiltration"
                    elif attack_type == "Credential Misuse":
                        login_time = np.random.uniform(22, 26) % 24 
                        failed = np.random.randint(5, 12)
                        threat_tag = "Credential Misuse"
                    elif attack_type == "Privilege Escalation":
                        files *= 4
                        email *= 3
                        threat_tag = "Privilege Escalation"
                    elif attack_type == "Abnormal Login":
                        login_time = np.random.uniform(0, 4)
                        threat_tag = "Abnormal Login"

                data.append({
                    'timestamp': current_date.strftime('%Y-%m-%d'),
                    'user_id': uid,
                    'login_time': float(max(0, min(23.9, login_time))),
                    'files_accessed': int(max(0, files)),
                    'usb_usage': int(max(0, usb)),
                    'failed_logins': int(max(0, failed)),
                    'email_volume': float(max(0, email)),
                    'sensitive_access': 1 if is_anomaly and np.random.rand() > 0.4 else 0,
                    'is_anomaly': is_anomaly,
                    'actual_threat': threat_tag
                })
        
        return pd.DataFrame(data)

def get_preprocessed_features(df):
    """Normalizes features for AI/Quantum modules."""
    from sklearn.preprocessing import MinMaxScaler
    cols = ['login_time', 'files_accessed', 'usb_usage', 'failed_logins', 'email_volume', 'sensitive_access']
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = df.copy()
    df_scaled[cols] = scaler.fit_transform(df[cols])
    return df_scaled, scaler
