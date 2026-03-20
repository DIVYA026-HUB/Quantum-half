import pandas as pd
import os
import streamlit as st
import numpy as np

class StreamEngine:
    def __init__(self, data_dir='data/raw', chunk_size=1):
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        
    def normalize_dataframe(self, df):
        """
        Standardizes column names and adds missing essential features.
        Prevents duplicate column collisions during renaming.
        """
        if df is None or df.empty:
            return None
            
        # 1. Identify best matches for core columns
        col_map = {}
        seen_targets = set()
        
        # Priority mapping
        for col in df.columns:
            c_low = str(col).lower()
            target = None
            if 'user' in c_low and 'user_id' not in seen_targets: target = 'user_id'
            elif ('date' in c_low or 'time' in c_low) and 'timestamp' not in seen_targets: target = 'timestamp'
            elif ('pc' in c_low or 'device' in c_low) and 'pc' not in seen_targets: target = 'pc'
            elif 'act' in c_low and 'activity' not in seen_targets: target = 'activity'
            
            # Psychometric traits
            elif c_low in ['o', 'openness'] and 'O' not in seen_targets: target = 'O'
            elif c_low in ['c', 'conscientiousness'] and 'C' not in seen_targets: target = 'C'
            elif c_low in ['e', 'extraversion'] and 'E' not in seen_targets: target = 'E'
            elif c_low in ['a', 'agreeableness'] and 'A' not in seen_targets: target = 'A'
            elif c_low in ['n', 'neuroticism'] and 'N' not in seen_targets: target = 'N'
            
            if target and target not in df.columns: # Only map if it doesn't already exist
                col_map[col] = target
                seen_targets.add(target)
            elif target and target in df.columns: # If it exists, we just use it
                seen_targets.add(target)

        # 2. Rename without collisions
        df = df.rename(columns=col_map)
        
        # 3. Handle duplicates (the "duplicate keys" fix)
        # If we still have duplicate user_id etc after rename, keep first
        df = df.loc[:, ~df.columns.duplicated()]

        # 4. Ensure essential columns exist
        if 'user_id' not in df.columns:
            df['user_id'] = [f"USR{i:03d}" for i in range(1, len(df)+1)]
        
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        else:
            df['timestamp'] = pd.Timestamp.now()

        # 5. Fill missing behavioral columns expected by detection models
        essential_cols = {
            'login_time': 9.0, 'files_accessed': 5, 'email_volume': 10, 
            'usb_usage': 0, 'failed_logins': 0, 'sensitive_access': 0
        }
        for col, val in essential_cols.items():
            if col not in df.columns:
                df[col] = val
            elif df[col].isnull().any():
                df[col] = df[col].fillna(val)
                
        return df

    def get_next_batch(self, index, filename='logon.csv', override_chunk=None):
        """
        Reads a small chunk from a specific file and normalizes it.
        """
        c_size = override_chunk if override_chunk is not None else self.chunk_size
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            st.error(f"⚠️ Source file not found: {path}")
            return None
            
        try:
            skip = index * c_size
            df = pd.read_csv(path, skiprows=range(1, skip+1) if skip > 0 else 0, nrows=c_size)
            return self.normalize_dataframe(df)
        except Exception as e:
            st.error(f"Stream Engine Error: {e}")
            return None
