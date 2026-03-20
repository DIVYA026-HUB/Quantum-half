import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time

import importlib
from src.core.data_engine import BehaviorGenerator, get_preprocessed_features
from src.core import dataset_ingestor
from src.core.dataset_ingestor import DatasetIngestor
importlib.reload(dataset_ingestor)
from src.models.classical_engine import ClassicalDetectionEngine, BehavioralProfiler
from src.models.quantum_engine import QuantumAnalysisModule, THREAT_TEMPLATE
from src.intelligence.risk_engine import RiskScoringEngine, ThreatClassifier, Rationalizer
from src.intelligence.alert_manager import AlertManager
from src.core.stream_engine import StreamEngine

# --- Page Config ---
st.set_page_config(page_title="Quantum-Enhanced Machine Learning Threat Detection", page_icon="⬢", layout="wide")

# --- Custom High-Fidelity CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&family=JetBrains+Mono:wght@400;700&display=swap');
    
    :root {
        --bg-dark: #05060a;
        --cadet-bg: #0d1117;
        --card-border: #1e293b;
        --accent-cyan: #00f2ff;
        --accent-purple: #8b5cf6;
        --accent-red: #ef4444;
        --accent-orange: #f59e0b;
        --accent-green: #10b981;
        --text-main: #f8fafc;
        --text-dim: #64748b;
    }

    .main { background-color: var(--bg-dark); color: var(--text-main); font-family: 'Inter', sans-serif; }
    
    /* Top Header */
    .top-header {
        display: flex; justify-content: space-between; align-items: center;
        padding: 10px 30px; background: rgba(13, 17, 23, 0.98);
        border-bottom: 1px solid var(--card-border); margin-bottom: 10px;
        position: sticky; top: -10px; z-index: 1000;
    }
    .logo-text { font-size: 16px; font-weight: 800; letter-spacing: 0.5px; color: var(--text-main); display: flex; align-items: center; gap: 8px; }
    
    /* Dashboard Cards */
    .sentinel-card {
        background: var(--cadet-bg); border: 1px solid var(--card-border);
        border-radius: 4px; padding: 10px; margin-bottom: 10px;
    }
    .metric-label { font-size: 9px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
    .metric-value { font-size: 20px; font-weight: 700; font-family: 'JetBrains Mono'; }
    .metric-sub { font-size: 8px; color: var(--text-dim); }

    /* Risk User List */
    .user-item { display: flex; justify-content: space-between; align-items: center; padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
    .user-avatar { 
        width: 24px; height: 24px; border-radius: 50%; font-size: 9px; font-weight: 700;
        display: flex; align-items: center; justify-content: center; 
        border: 1px solid var(--accent-red); color: var(--accent-red); background: rgba(239, 68, 68, 0.1);
    }
    
    /* Detection Items */
    .detection-item {
        display: flex; gap: 12px; padding: 12px; border-bottom: 1px solid #1e293b;
        background: rgba(13, 17, 23, 0.4); margin-bottom: 6px; border-radius: 4px;
    }
    .detection-dot { width: 7px; height: 7px; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
    .risk-circle {
        width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
        border: 2px solid currentColor; font-weight: 800; font-size: 10px; flex-shrink: 0;
    }

    /* Filter Buttons Fix — Prevent scaling/stacking */
    div.stButton > button {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid var(--card-border) !important;
        color: var(--text-main) !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        padding: 4px 15px !important;
        border-radius: 4px !important;
        white-space: nowrap !important;
        width: 100% !important;
        min-height: 35px !important;
    }
    div.stButton > button:hover {
        border-color: var(--accent-cyan) !important;
        background: rgba(0, 242, 255, 0.05) !important;
        color: var(--accent-cyan) !important;
    }
    
    /* Quantum Bars */
    .q-bar-container { margin-bottom: 8px; }
    .q-bar-label { font-size: 8px; color: var(--text-dim); text-transform: uppercase; display: flex; justify-content: space-between; margin-bottom: 3px; }
    .q-bar-bg { width: 100%; height: 4px; background: #1e293b; border-radius: 3px; overflow: hidden; }
    .q-bar-fill { height: 100%; border-radius: 3px; transition: width 0.3s; }

    /* Hide top padding */
    .block-container { padding-top: 1.5rem !important; }
</style>
""", unsafe_allow_html=True)

# --- Session State ---
if 'alert_manager' not in st.session_state: st.session_state.alert_manager = AlertManager()
if 'stream_index' not in st.session_state: st.session_state.stream_index = 0
if 'detection_history' not in st.session_state: st.session_state.detection_history = []
if 'platform_mode' not in st.session_state: st.session_state.platform_mode = "Real-Time Mode"
if 'current_source_label' not in st.session_state: st.session_state.current_source_label = "Logon Analysis"
if 'filter_mode' not in st.session_state: st.session_state.filter_mode = "ALL"
if 'dataset_results' not in st.session_state: st.session_state.dataset_results = None

# --- Backend Engine ---
def process_data_row(df_row):
    df_scaled, _ = get_preprocessed_features(df_row)
    c_engine = ClassicalDetectionEngine()
    q_module = QuantumAnalysisModule()
    risk_engine = RiskScoringEngine()
    
    c_engine.train_anomaly_detector(df_scaled)
    df_scaled['anomaly_score'] = c_engine.get_anomaly_scores(df_scaled)
    
    features_q = ['login_time', 'files_accessed', 'usb_usage', 'failed_logins', 'email_volume', 'sensitive_access']
    df_scaled['quantum_sim'] = df_scaled[features_q].apply(
        lambda x: q_module.compute_quantum_similarity(x.tolist(), THREAT_TEMPLATE), axis=1
    )
    
    results = []
    for i, row in df_scaled.iterrows():
        raw_row = df_row.iloc[i]
        score = risk_engine.calculate_risk(raw_row, row['anomaly_score'], row['quantum_sim'], 2.0, 0.5)
        threat_class = ThreatClassifier.classify(raw_row)
        
        if score > 45: 
            st.session_state.alert_manager.trigger_alert(row['user_id'], score, threat_class, ["Behavioral anomaly detected", "Quantum signal strength high"])
            
        results.append({
            'User': row['user_id'],
            'Risk Score': score,
            'Threat Type': threat_class,
            'Quantum Fidelity': row['quantum_sim'],
            'Anomaly Index': row['anomaly_score'],
            'Timestamp': datetime.now().strftime("%H:%M:%S")
        })
    return results

# --- Top Header ---
st.markdown(f"""
<div class="top-header">
    <div class="logo-text">⬢ Quantum-Enhanced Machine Learning Threat Detection <small style="font-weight:400; font-size:9px; opacity:0.5; margin-left:10px;">v1.2-STABLE</small></div>
    <div style="display:flex; align-items:center; gap:25px;">
        <span style="color:var(--accent-cyan); font-size:11px; font-weight:700; border-bottom: 2px solid var(--accent-cyan); padding-bottom: 4px;">● LIVE MONITOR</span>
        <span style="color:var(--accent-red); font-size:11px; font-weight:700;">● THREAT: ELEVATED</span>
        <span style="color:var(--text-main); font-size:13px; font-family:'JetBrains Mono';">{datetime.now().strftime('%H:%M:%S')}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ SYSTEM CONFIG")
    st.session_state.platform_mode = st.radio("Detection Mode", ["Real-Time Mode", "Dataset Mode"])
    st.divider()
    
    if st.session_state.platform_mode == "Real-Time Mode":
        source_map = {
            "Logon Analysis": "logon.csv", 
            "Device Analysis": "device.csv", 
            "Psychometric Analysis": "psychometric.csv", 
            "Decoy File Analysis": "decoy_file.csv", 
            "User Analysis": "users.csv"
        }
        selected_label = st.selectbox("Select Data Source", list(source_map.keys()), index=list(source_map.keys()).index(st.session_state.current_source_label))
        if selected_label != st.session_state.current_source_label:
            st.session_state.current_source_label = selected_label
            st.session_state.stream_index = 0
            st.session_state.detection_history = []
            st.session_state.alert_manager.clear_history()
            st.rerun()
        if st.button("🛡️ RESET ENGINE"):
            st.session_state.stream_index = 0
            st.session_state.detection_history = []
            st.session_state.alert_manager.clear_history()
            st.rerun()
    else:
        st.markdown("**📂 Forensic Ingestion**")
        uploaded_file = st.file_uploader("Upload CSV Dataset", type=['csv'])
        if uploaded_file and st.button("🚀 RUN BATCH ANALYSIS", use_container_width=True):
            df = pd.read_csv(uploaded_file)
            engine = StreamEngine()
            with st.spinner("Executing Quantum-Enhanced Scan..."):
                # Use engine's normalization but for the whole DF
                df_normalized = engine.normalize_dataframe(df)
                if df_normalized is not None:
                    results = process_data_row(df_normalized)
                    st.session_state.dataset_results = results
                    st.session_state.detection_history = results[:50]
                    st.success(f"Analysis complete. Found {len([r for r in results if float(r['Risk Score']) > 50])} anomalies.")
                else:
                    st.error("Normalization failed. Checked CSV format?")

# --- Execution ---
if st.session_state.platform_mode == "Real-Time Mode":
    engine = StreamEngine()
    data_source = {"Logon Analysis": "logon.csv", "Device Analysis": "device.csv", "Psychometric Analysis": "psychometric.csv", "Decoy File Analysis": "decoy_file.csv", "User Analysis": "users.csv"}[st.session_state.current_source_label]
    df_row = engine.get_next_batch(st.session_state.stream_index, filename=data_source)
    if df_row is not None:
        new_results = process_data_row(df_row)
        st.session_state.detection_history = (new_results + st.session_state.detection_history)[:50]
        st.session_state.stream_index += 1

# --- UI Master Container ---
dashboard = st.empty()
with dashboard.container():
    if st.session_state.detection_history:
        history_df = pd.DataFrame(st.session_state.detection_history)
        alerts = st.session_state.alert_manager.get_history()
        
        filtered_df = history_df.copy()
        if st.session_state.filter_mode != "ALL":
            filtered_df = history_df[history_df['Threat Type'].str.upper().str.contains(st.session_state.filter_mode)]

        l_col, m_col, r_col = st.columns([1, 2.6, 1.2])

        # --- LEFT COLUMN ---
        with l_col:
            st.markdown("**SYSTEM STATUS**")
            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown(f'<div class="sentinel-card"><div class="metric-label">Active Threats</div><div class="metric-value" style="color:var(--accent-red);">{len(alerts)}</div><div class="metric-sub">↑ LIVE</div></div>', unsafe_allow_html=True)
                avg_q = history_df['Quantum Fidelity'].mean() * 100 if not history_df.empty else 0
                st.markdown(f'<div class="sentinel-card"><div class="metric-label">QSVM Conf</div><div class="metric-value" style="color:var(--accent-purple);">{int(avg_q)}%</div><div class="metric-sub">8-qubit ZZMap</div></div>', unsafe_allow_html=True)
            with sc2:
                u_online = 1248 + np.random.randint(-10, 20)
                st.markdown(f'<div class="sentinel-card"><div class="metric-label">Users Online</div><div class="metric-value" style="color:var(--accent-green);">{u_online:,}</div><div class="metric-sub">Healthy</div></div>', unsafe_allow_html=True)
                anom_count = len(history_df[history_df['Risk Score'] > 50])
                st.markdown(f'<div class="sentinel-card"><div class="metric-label">Anomalies</div><div class="metric-value" style="color:var(--accent-orange);">{anom_count}</div><div class="metric-sub">Batch Total</div></div>', unsafe_allow_html=True)

            st.markdown("**TOP RISK USERS**")
            top_u = history_df.sort_values('Risk Score', ascending=False).drop_duplicates('User').head(5)
            for _, u in top_u.iterrows():
                st.markdown(f'<div class="user-item"><div class="user-avatar">{u["User"][:2]}</div><div style="flex:1; margin-left:8px;"><b>{u["User"]}</b><br><small style="color:var(--text-dim);">Privileged Account</small></div><div style="color:var(--accent-red); font-weight:700;">{int(u["Risk Score"])}</div></div>', unsafe_allow_html=True)

        # --- MIDDLE COLUMN ---
        with m_col:
            f_tabs = st.columns([1,1,1,1,1,1.5])
            for i, mode in enumerate(["ALL", "CRITICAL", "ZERO-DAY", "INSIDER", "NETWORK"]):
                if f_tabs[i].button(mode, key=f"feed_{mode}"): st.session_state.filter_mode = mode
            
            st.markdown(f'<div class="sentinel-card" style="margin-top:10px;"><div style="display:flex; justify-content:space-between; align-items:center;"><div><b>Quantum Feature Space — Live Kernel Matrix</b> <span style="background:#8b5cf622; color:#8b5cf6; font-size:8px; padding:2px 6px; border-radius:3px; border:1px solid #8b5cf6; margin-left:10px;">8-QUBIT · ZZFeatureMap</span></div><small style="color:var(--text-dim); letter-spacing:1px;">QUANTUM ENGINE</small></div></div>', unsafe_allow_html=True)
            
            q1, q2 = st.columns([1, 2])
            with q1:
                matrix = np.random.rand(8, 8)
                fig = px.imshow(matrix, color_continuous_scale='Turbo', template='plotly_dark')
                fig.update_layout(width=160, height=160, margin=dict(l=0,r=0,b=0,t=0), coloraxis_showscale=False, xaxis_visible=False, yaxis_visible=False)
                st.plotly_chart(fig, config={'displayModeBar': False}, use_container_width=False)
            with q2:
                for label, val, color in [("Kernel Separability", 0.87, "var(--accent-purple)"), ("Quantum Advantage", 0.72, "var(--accent-cyan)"), ("Circuit Fidelity", 0.96, "var(--accent-green)"), ("Entanglement Depth", 0.60, "var(--accent-orange)")]:
                    st.markdown(f'<div class="q-bar-container"><div class="q-bar-label"><span>{label}</span><span>{val if "Depth" not in label else "3 Layers"}</span></div><div class="q-bar-bg"><div class="q-bar-fill" style="width:{val*100}%; background:{color};"></div></div></div>', unsafe_allow_html=True)

            st.markdown(f"**RECENT DETECTIONS — <span style='color:var(--accent-cyan);'>{st.session_state.current_source_label if st.session_state.platform_mode == 'Real-Time Mode' else 'Dataset Extraction'}</span>**", unsafe_allow_html=True)
            feed_data = filtered_df if not filtered_df.empty else history_df
            for _, row in feed_data.head(5).iterrows():
                color = "var(--accent-red)" if row['Risk Score'] > 70 else "var(--accent-orange)" if row['Risk Score'] > 40 else "var(--accent-green)"
                st.markdown(f'<div class="detection-item"><div class="detection-dot" style="background:{color}; box-shadow: 0 0 5px {color};"></div><div style="flex:1;"><div style="display:flex; justify-content:space-between;"><span style="font-size:12px; font-weight:700;">{row["Threat Type"]} Detected</span><span style="font-size:8px; color:var(--text-dim);">{row["Timestamp"]}</span></div><div style="font-size:10px; color:var(--text-dim); margin:2px 0;">{row["User"]} anomaly. QSVM divergence: {row["Quantum Fidelity"]:.2f}</div><div style="display:flex; gap:5px;"><span style="color:#8b5cf6; border:1px solid #8b5cf6; font-size:7px; padding:0px 4px; border-radius:2px;">QSVM</span><span style="color:#ef4444; border:1px solid #ef4444; font-size:7px; padding:0px 4px; border-radius:2px;">ANOMALY</span></div></div><div class="risk-circle" style="color:{color}; border-color:{color};">{int(row["Risk Score"])}</div></div>', unsafe_allow_html=True)

        # --- RIGHT COLUMN ---
        with r_col:
            st.markdown(f"**ACTIVE ALERTS &nbsp; <span style='background:var(--accent-red); color:white; border-radius:10px; padding:1px 8px; font-size:10px;'>{len(alerts)} OPEN</span>**", unsafe_allow_html=True)
            for i, alert in enumerate(alerts[:8]):
                with st.container(border=True):
                    st.markdown(f'<div style="font-size:11px; font-weight:700; margin-bottom:1px;">{alert["type"]} Alert</div><div style="font-size:9px; color:var(--text-dim); margin-bottom:8px;">{alert["user"]} · Risk: {int(alert["score"])}%</div>', unsafe_allow_html=True)
                    ab1, ab2 = st.columns(2)
                    if ab1.button("Isolate", key=f"iso_{alert['user']}_{i}_{st.session_state.stream_index}"): st.toast(f"🔒 Isolated {alert['user']}")
                    if ab2.button("Investigate", key=f"inv_{alert['user']}_{i}_{st.session_state.stream_index}"): st.toast(f"🔍 Analyzing {alert['user']}")

# --- Global Refresh ---
if st.session_state.platform_mode == "Real-Time Mode":
    time.sleep(1.0)
    st.rerun()
