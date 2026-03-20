import smtplib
from email.mime.text import MIMEText
from datetime import datetime

class AlertManager:
    def __init__(self, admin_email=None):
        self.admin_email = admin_email
        self.history = []
        self.last_fired = {} # Prevent notification spam

    def trigger_alert(self, user_id, score, threat_type, reasons):
        """Logs alert and sends notifications if thresholds met."""
        alert = {
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'user': user_id,
            'score': score,
            'type': threat_type,
            'reasons': reasons,
            'priority': "High" if score > 70 else "Medium"
        }
        
        self.history.insert(0, alert)
        
        # Simple cooldown: 1 alert per user per minute in a real system
        # For this demo, we just log them all.
        
        if score > 80 and self.admin_email:
            self.send_email_alert(alert)
        
        return alert

    def send_email_alert(self, alert):
        """Placeholder for SMTP logic."""
        msg_body = f"""
        🚨 SOC ALERT: {alert['priority']} PRIORITY
        User: {alert['user']}
        Risk Score: {alert['score']}
        Threat: {alert['type']}
        Details: {', '.join(alert['reasons'])}
        Time: {alert['timestamp']}
        """
        # In a real setup:
        # with smtplib.SMTP('smtp.gmail.com', 587) as server:
        #     server.sendmail(...)
        print(f"DEBUG: Email Alert sent to {self.admin_email}")

    def get_history(self):
        return self.history[:50] # Last 50 alerts

    def clear_history(self):
        self.history = []
        self.last_fired = {}
