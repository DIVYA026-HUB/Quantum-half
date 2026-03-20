from sklearn.ensemble import IsolationForest, RandomForestClassifier
import numpy as np
import pandas as pd

class ClassicalDetectionEngine:
    def __init__(self):
        self.iso_forest = IsolationForest(contamination=0.1, random_state=42)
        self.feature_cols = ['login_time', 'files_accessed', 'usb_usage', 'failed_logins', 'email_volume', 'sensitive_access']

    def train_anomaly_detector(self, df):
        """Trains an unsupervised model to detect outliers."""
        self.iso_forest.fit(df[self.feature_cols])

    def get_anomaly_scores(self, df):
        """Returns normalized anomaly scores (0 to 1). Higher means more anomalous."""
        # decision_function returns raw scores (lower is more anomalous)
        raw_scores = self.iso_forest.decision_function(df[self.feature_cols])
        # Normalize to 0-1 (1 being most anomalous)
        normalized_scores = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)
        return normalized_scores

class BehavioralProfiler:
    @staticmethod
    def calculate_deviation(user_df, baseline_df):
        """Calculates distance from a user's average behavior."""
        cols = ['login_time', 'files_accessed', 'usb_usage', 'failed_logins', 'email_volume']
        user_avg = user_df[cols].mean()
        baseline_avg = baseline_df[cols].mean()
        
        # Euclidean distance as simple deviation
        deviation = np.linalg.norm(user_avg - baseline_avg)
        return float(deviation)
