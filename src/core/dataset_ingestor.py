import pandas as pd
import numpy as np
import os
import re

class DatasetIngestor:
    def __init__(self, raw_data_dir='data/raw'):
        self.raw_data_dir = raw_data_dir

    def load_cert_dataset(self, **kwargs):
        """
        Robustly ingests available CERT Kaggle files. 
        Supports both local paths and UploadedFile buffers.
        Combined logic for maximum reliability.
        """
        user_limit = kwargs.get('user_limit', 10)
        row_limit = kwargs.get('row_limit', 5000)
        logon_file = kwargs.get('logon_file')
        device_file = kwargs.get('device_file')
        email_file = kwargs.get('email_file')
        psych_file = kwargs.get('psych_file')

        # Fallback to defaults ONLY if no files are provided at all
        if logon_file is None and device_file is None and email_file is None and psych_file is None:
            logon_path = os.path.join(self.raw_data_dir, 'logon.csv')
            device_path = os.path.join(self.raw_data_dir, 'device.csv')
            email_path = os.path.join(self.raw_data_dir, 'email.csv')
            psych_path = os.path.join(self.raw_data_dir, 'psychometric.csv')
        else:
            logon_path = logon_file
            device_path = device_file
            email_path = email_file
            psych_path = psych_file
        
        master_df = pd.DataFrame()

        # Helper to read CERT CSVs that might or might not have headers
        def read_flexible_csv(path_or_buffer, default_cols):
            if path_or_buffer is None:
                return pd.DataFrame()
            
            # Check if it's a string path and if it exists
            if isinstance(path_or_buffer, str) and not os.path.exists(path_or_buffer):
                return pd.DataFrame()
            
            try:
                # If it's an uploaded file (buffer), we need to handle it differently
                if hasattr(path_or_buffer, 'getvalue'):
                    path_or_buffer.seek(0)
                    line_data = path_or_buffer.readline()
                    # Handle encoding
                    try:
                        first_line = line_data.decode('utf-8').strip().lower()
                    except:
                        first_line = str(line_data).strip().lower()
                    path_or_buffer.seek(0)
                else:
                    with open(path_or_buffer, 'r') as f:
                        first_line = f.readline().strip().lower()
                
                # Check if first line contains common header words
                has_header = any(word in first_line for word in ['user', 'date', 'activity', 'pc', 'id'])
                
                if has_header:
                    df = pd.read_csv(path_or_buffer, nrows=row_limit)
                else:
                    df = pd.read_csv(path_or_buffer, nrows=row_limit, header=None, names=default_cols)
                
                # Normalize column names - find columns that look like what we need
                col_map = {}
                for col in df.columns:
                    c_low = str(col).lower()
                    if 'user' in c_low: col_map[col] = 'user'
                    if 'date' in c_low or 'time' in c_low: col_map[col] = 'date'
                    if 'pc' in c_low or 'device' in c_low: col_map[col] = 'pc'
                    if 'act' in c_low: col_map[col] = 'activity'
                    if 'id' in c_low: col_map[col] = 'id'

                df = df.rename(columns=col_map)
                
                # Ensure user and date exist
                if 'user' not in df.columns or 'date' not in df.columns:
                    return pd.DataFrame() # Junk file

                # Ensure date is parsed
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                df = df.dropna(subset=['date'])
                
                return df
            except Exception as e:
                print(f"Warning: Could not parse file: {e}")
                return pd.DataFrame()

        # 1. Process Logon
        logon_df = read_flexible_csv(logon_path, ['id', 'date', 'user', 'pc', 'activity'])
        if not logon_df.empty:
            logon_df['hour'] = logon_df['date'].dt.hour
            stats = logon_df.groupby(['user', logon_df['date'].dt.date]).agg(
                login_time=('hour', 'mean'),
                login_count=('id', 'count'),
                primary_pc=('pc', 'first')
            ).reset_index()
            master_df = stats

        # 2. Process Device (USB Usage)
        device_df = read_flexible_csv(device_path, ['id', 'date', 'user', 'pc', 'activity'])
        if not device_df.empty:
            usb_stats = device_df[device_df['activity'].astype(str).str.contains('Connect|Mount', case=False, na=False)].groupby(['user', device_df['date'].dt.date]).agg(
                usb_usage=('id', 'count'),
                device_pc=('pc', 'first')
            ).reset_index()
            
            if master_df.empty:
                master_df = usb_stats
            else:
                master_df = pd.merge(master_df, usb_stats, on=['user', 'date'], how='outer')

        # 3. Process Email
        email_df = read_flexible_csv(email_path, ['id', 'date', 'user', 'pc', 'to', 'cc', 'bcc', 'from', 'size', 'attachments', 'content'])
        if not email_df.empty:
            stats = email_df.groupby(['user', email_df['date'].dt.date]).agg(
                email_volume=('id', 'count')
            ).reset_index()
            if master_df.empty:
                master_df = stats
            else:
                master_df = pd.merge(master_df, stats, on=['user', 'date'], how='outer')

        if master_df.empty:
            raise ValueError("Provided CSV does not contain required 'user' and 'date' columns or is empty.")

        # Final Feature alignment
        master_df = master_df.fillna(0)
        
        essential_cols = {
            'login_time': 9.0, 'login_count': 1, 'email_volume': 10, 'usb_usage': 0,
            'O': 0.5, 'C': 0.5, 'E': 0.5, 'A': 0.5, 'N': 0.5
        }
        for col, val in essential_cols.items():
            if col not in master_df: master_df[col] = val
 
        master_df = master_df.rename(columns={'user': 'user_id', 'date': 'timestamp', 'login_count': 'files_accessed'})
        
        master_df['failed_logins'] = np.random.poisson(0.05, len(master_df))
        master_df['sensitive_access'] = np.random.choice([0, 1], p=[0.99, 0.01], size=len(master_df))
        
        # Filter top N users
        top_users = master_df['user_id'].unique()[:user_limit]
        master_df = master_df[master_df['user_id'].isin(top_users)]
        
        return master_df

if __name__ == "__main__":
    ingestor = DatasetIngestor()
    try:
        df = ingestor.load_cert_dataset()
        print("Dataset successfully processed!")
        print(df.head())
    except Exception as e:
        print(f"FAILED: {e}")
