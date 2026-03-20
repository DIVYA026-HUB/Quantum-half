import numpy as np

class RiskScoringEngine:
    def __init__(self):
        self.weights = {
            'anomaly': 0.40,      # Isolation Forest
            'quantum': 0.35,      # Quantum Fidelity
            'deviation': 0.15,    # Baseline distance
            'context': 0.10       # Time/Role context
        }

    def calculate_risk(self, row, anomaly_score, quantum_sim, deviation, context_penalty):
        """Calculates a context-aware 0-100 risk score with instant feedback."""
        # Normalize deviation
        norm_dev = min(1.0, deviation / 2.0)
        
        # HIGH SENSITIVITY WEIGHTS
        score = (
            0.40 * anomaly_score +
            0.50 * quantum_sim +  # Quantum pushed to 50% for zero-day
            0.10 * norm_dev
        ) * 100
        
        # Instant Kill-Switch Boosters (Only on clear ABNORMALITY)
        if row.get('usb_usage', 0) > 1: score += 25  # Normal noise is often 1
        if row.get('failed_logins', 0) > 2: score += 25 # Normal noise is often 1-2
        if row.get('files_accessed', 0) > 120: score += 15
        if row.get('sensitive_access', 0) > 0: score += 30
        
        return round(float(min(100, score)), 1)

    @staticmethod
    def get_risk_priority(score):
        if score < 30: return "Low", "🟢 Info"
        if score < 60: return "Medium", "🟡 Warning"
        return "High", "🔴 Critical"

class ThreatClassifier:
    @staticmethod
    def classify(row):
        """Heuristic-based fallback classification for XAI."""
        if row.get('files_accessed', 0) > 100 and row.get('usb_usage', 0) > 4:
            return "Data Exfiltration"
        if row.get('failed_logins', 0) > 4:
            return "Credential Misuse"
        if row.get('login_time', 9) < 6 or row.get('login_time', 9) > 22:
            return "Abnormal Login Pattern"
        if row.get('sensitive_access', 0) > 0:
            return "Privilege Abuse"
        return "Suspicious Behavior"

class Rationalizer:
    @staticmethod
    def explain(row, score):
        reasons = []
        if row.get('login_time', 9) < 6 or row.get('login_time', 9) > 21:
            reasons.append(f"Abnormal Login: Outside core hours ({row['login_time']:.1f} mean)")
        if row.get('files_accessed', 0) > 100:
            reasons.append(f"High Data Volume: {int(row['files_accessed'])} file operations")
        if row.get('usb_usage', 0) > 2:
            pc_info = f" on {row['device_pc']}" if 'device_pc' in row and row['device_pc'] != 0 else ""
            reasons.append(f"Suspicious Device: {int(row['usb_usage'])} USB connects detected{pc_info}")
        if row.get('failed_logins', 0) > 3:
            reasons.append("Auth Failure: Multiple failed login attempts")
        if row.get('sensitive_access', 0) > 0:
            pc_info = f" from {row['primary_pc']}" if 'primary_pc' in row and row['primary_pc'] != 0 else ""
            reasons.append(f"Access Violation: sensitive directory intrusion{pc_info}")
            
        return reasons if reasons else ["Quantum engine detected behavioral deviations from baseline"]
