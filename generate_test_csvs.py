import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data():
    users = [f"USR{i:03d}" for i in range(1, 11)]
    start_date = datetime(2024, 3, 1)
    
    logon_rows = []
    device_rows = []
    
    # 1. Generate Normal Behavior (USR004 - USR010)
    for user in users[3:]:
        for day in range(7):
            date = start_date + timedelta(days=day)
            # Normal 9-5 behavior
            logon_rows.append({
                'id': f"L-{user}-{day}",
                'date': date.replace(hour=9, minute=np.random.randint(0, 59)),
                'user': user,
                'pc': f"PC-{user}",
                'activity': 'Logon'
            })
            logon_rows.append({
                'id': f"O-{user}-{day}",
                'date': date.replace(hour=17, minute=np.random.randint(0, 59)),
                'user': user,
                'pc': f"PC-{user}",
                'activity': 'Logoff'
            })
            
    # 2. INJECT THREAT: USR001 - Abnormal Login Patterns (Night Shift Anomaly)
    user = "USR001"
    for day in range(7):
        date = start_date + timedelta(days=day)
        # Login at 2 AM
        logon_rows.append({
            'id': f"L-{user}-{day}",
            'date': date.replace(hour=2, minute=np.random.randint(0, 30)),
            'user': user,
            'pc': "PC-9999",
            'activity': 'Logon'
        })
        logon_rows.append({
            'id': f"O-{user}-{day}",
            'date': date.replace(hour=4, minute=np.random.randint(0, 30)),
            'user': user,
            'pc': "PC-9999",
            'activity': 'Logoff'
        })

    # 3. INJECT THREAT: USR002 - Data Exfiltration (Extreme USB usage)
    user = "USR002"
    for day in range(7):
        date = start_date + timedelta(days=day)
        # 30 USB Connect events in one day (Systemic theft)
        for i in range(30):
            device_rows.append({
                'id': f"D-{user}-{day}-{i}",
                'date': date.replace(hour=np.random.randint(9, 17)),
                'user': user,
                'pc': f"PC-{user}",
                'activity': 'Connect'
            })

    # 4. INJECT THREAT: USR003 - Zero-Day Behavioral Spike
    user = "USR003"
    for day in range(7):
        date = start_date + timedelta(days=day)
        # Massive "Logon" spikes
        for i in range(20):
            logon_rows.append({
                'id': f"L-{user}-{day}-{i}",
                'date': date.replace(hour=np.random.randint(0, 23)),
                'user': user,
                'pc': "PC-TEMP",
                'activity': 'Logon'
            })

    # 4. Save to CSV
    logon_df = pd.DataFrame(logon_rows)
    device_df = pd.DataFrame(device_rows)
    
    logon_df.to_csv("sample_logon.csv", index=False)
    device_df.to_csv("sample_device.csv", index=False)
    print("Successfully generated sample_logon.csv and sample_device.csv")

if __name__ == "__main__":
    generate_sample_data()
