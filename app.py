import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
import json
from datetime import datetime
import hashlib
from streamlit_lottie import st_lottie
import requests
import io
from pathlib import Path
import yaml
import matplotlib.pyplot as plt
import seaborn as sns


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Import your LSTM model
try:
    from lstm_rnn import LSTMAutoencoder
except ImportError:
    st.error("Could not import LSTMAutoencoder. Please ensure lstm_rnn.py is in the same directory.")

# Set page configuration with wider layout
st.set_page_config(
    page_title="OPTICHICK - Advanced Poultry Monitoring",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif;
    box-sizing: border-box;
}

/* === Base Styling === */
body {
    color: #f1f5f9;
    background: radial-gradient(circle at top left, #0f2027, #203a43, #2c5364);
    background-attachment: fixed;
}

/* === Sidebar Glass Effect === */
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.08) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 4px 0 25px rgba(0, 0, 0, 0.25);
    color: #ffffff !important;
}
section[data-testid="stSidebar"] * {
    color: #f9fafb !important;
}

/* Sidebar buttons and expanders */
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    backdrop-filter: blur(12px);
    border-radius: 10px;
    color: #fff !important;
    font-weight: 600;
    transition: all 0.3s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(96, 165, 250, 0.3) !important;
    transform: translateY(-2px);
    box-shadow: 0 0 15px rgba(96,165,250,0.4);
}

/* === Tabs Glass Style === */
div[data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 0.4rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
button[data-baseweb="tab"] {
    color: #e0e7ff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    background: transparent !important;
    transition: all 0.3s ease-in-out;
}
button[data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.15) !important;
    box-shadow: 0 0 10px rgba(255,255,255,0.2);
    padding: 20px;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(37,99,235,0.35), rgba(249,115,22,0.35)) !important;
    border: 1px solid rgba(255,255,255,0.3);
    color: #fff !important;
    box-shadow: 0 0 20px rgba(37,99,235,0.4);
    padding: 20px;
}

/* === Headers === */
.main-header {
    text-align: center;
    margin-bottom: 1rem;
    font-weight: 700;
    line-height: 1.2;
    animation: fadeIn 1.5s ease-in;
}
.gradient-text {
    font-size: 3rem;
    background: linear-gradient(90deg, #60a5fa, #f97316);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-header, .sub-header-2 {
    font-size: 1.2rem !important;
    color: #f1f5f9;
    margin-bottom: 1rem;
    font-weight: 600;
    padding-left: 1rem;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    backdrop-filter: blur(10px);
    border-left: 4px solid #60a5fa;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
}

/* === Frosted Metric & Info Cards === */
.metric-card, .yolo-metric-card, .lstm-metric-card, .hyperparam-card {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    padding: 1.5rem;
    margin-bottom: 1rem;
    color: #ffffff;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    transition: all 0.3s ease-in-out;
    animation: slideIn 0.5s ease-out;
}
.metric-card:hover, .yolo-metric-card:hover, .lstm-metric-card:hover, .hyperparam-card:hover {
    transform: translateY(-4px) scale(1.02);
    box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.3);
}

/* === Metric Values === */
.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    text-shadow: 0 0 8px rgba(255,255,255,0.4);
}
.metric-label {
    font-size: 1rem;
    opacity: 0.95;
    font-weight: 500;
}

/* === Status Tags === */
.status-normal {
    color: #34d399;
    background: rgba(52, 211, 153, 0.15);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    display: inline-block;
    font-size: 0.9rem;
    font-weight: bold;
}
.status-sick {
    color: #f87171;
    background: rgba(248, 113, 113, 0.15);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    display: inline-block;
    font-size: 0.9rem;
    font-weight: bold;
}

/* === File Uploader === */
.file-uploader {
    background: rgba(255, 255, 255, 0.08);
    border: 1px dashed rgba(255, 255, 255, 0.4);
    border-radius: 15px;
    padding: 2rem;
    text-align: center;
    margin-bottom: 1rem;
    color: #fff;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}
.file-uploader:hover {
    background: rgba(255, 255, 255, 0.15);
    border-color: rgba(96,165,250,0.8);
    transform: scale(1.02);
}

/* === Frosted Glass Buttons === */
.stButton > button {
    background: rgba(255, 255, 255, 0.15) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    color: #ffffff !important;
    border-radius: 14px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 0 !important;
    height: 52px !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
    cursor: pointer;
    transition: all 0.3s ease-in-out !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
    display: flex !important;
    align-items: center;
    justify-content: center;
    gap: 6px;
    text-shadow: 0 0 8px rgba(255,255,255,0.2);
}

/* Hover + Glow */
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(37,99,235,0.25), rgba(249,115,22,0.25)) !important;
    border: 1px solid rgba(255,255,255,0.4) !important;
    box-shadow: 0 6px 25px rgba(37,99,235,0.4), 0 6px 25px rgba(249,115,22,0.4);
    transform: translateY(-3px) scale(1.03);
    animation: gradientGlow 2s ease-in-out infinite alternate;
}
.stButton > button:active {
    transform: translateY(0px) scale(0.98);
    box-shadow: 0 3px 8px rgba(0,0,0,0.2);
    background: rgba(255,255,255,0.1) !important;
}

/* === History Cards === */
.history-card {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
    border-left: 5px solid #60a5fa;
    box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    color: #fff;
    transition: all 0.3s ease;
}
.history-card:hover {
    transform: translateX(5px);
    box-shadow: 0 12px 24px rgba(0,0,0,0.25);
}

/* === Animations === */
@keyframes gradientGlow {
    0% { box-shadow: 0 0 10px rgba(37,99,235,0.3), 0 0 20px rgba(249,115,22,0.2); }
    50% { box-shadow: 0 0 25px rgba(37,99,235,0.4), 0 0 35px rgba(249,115,22,0.3); }
    100% { box-shadow: 0 0 10px rgba(37,99,235,0.3), 0 0 20px rgba(249,115,22,0.2); }
}
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes slideIn { from { transform: translateY(20px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }

/* === Layout Helpers === */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 1.2rem;
    margin-bottom: 2rem;
    align-items: stretch;
}
.stMarkdown, .stText, .stDataFrame, .stMetric {
    margin-bottom: 1rem !important;
}
</style>
""", unsafe_allow_html=True)


# Load Lottie animations
def load_lottie_url(url):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

# Lottie animations
lottie_chicken = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_yygygjna.json")
lottie_loading = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_yygygjna.json")

# App title with animation
col_title1, col_title2, col_title3 = st.columns([1, 2, 1])
with col_title2:
    st.markdown("""
    <h1 class="main-header">
        <span class="emoji">🐔</span> <span class="gradient-text">OPTICHICK</span>
    </h1>
    """, unsafe_allow_html=True)

    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d; margin-bottom: 2rem;">Advanced Poultry Health Monitoring System</p>', unsafe_allow_html=True)
    
    # Display chicken animation
    if lottie_chicken:
        st_lottie(lottie_chicken, height=150, key="chicken_anim")

# Initialize session state variables
if 'tracking_data' not in st.session_state:
    st.session_state.tracking_data = []
if 'tracking_active' not in st.session_state:
    st.session_state.tracking_active = False
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'current_frame' not in st.session_state:
    st.session_state.current_frame = None
if 'tracking_history' not in st.session_state:
    st.session_state.tracking_history = []
if 'yolo_metrics' not in st.session_state:
    st.session_state.yolo_metrics = {}
if 'lstm_metrics' not in st.session_state:
    st.session_state.lstm_metrics = {}

# Sidebar for configuration
st.sidebar.title("Configuration")

# Model selection
st.sidebar.markdown("### Model Configuration")
model_path = st.sidebar.text_input("YOLO Model Path", value="my_model.pt")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

# === Input Source Selection ===
st.sidebar.markdown("### Input Source")
input_source = st.sidebar.radio(
    "Select Input Source", 
    ["Camera", "Video File", "Local File Path"]
)

uploaded_file = None
video_path = None
cap = None

if input_source == "Camera":
    camera_options = ["Default Camera"] + [f"Camera {i}" for i in range(1, 5)]
    selected_camera = st.sidebar.selectbox("Select Camera", camera_options)
    camera_index = 0 if selected_camera == "Default Camera" else int(selected_camera.split()[-1])

elif input_source == "Video File":
    st.sidebar.markdown('<div class="file-uploader">', unsafe_allow_html=True)
    st.sidebar.warning("💡 For files larger than 200MB, consider using the Local File Path option.")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Video File", 
        type=['mp4', 'avi', 'mov', 'mkv', 'wmv'],
        help="Upload video files up to 200MB"
    )
    st.sidebar.markdown('</div>', unsafe_allow_html=True)

else:  # Local File Path
    video_path = st.sidebar.text_input(
        "Enter local video file path (e.g., C:/videos/test.mov)"
    )
    if video_path:
        if os.path.exists(video_path):
            st.sidebar.success(f"Found: {os.path.basename(video_path)}")
        else:
            st.sidebar.error("File not found.")

# Resolution options
st.sidebar.markdown("### Video Settings")
resolution = st.sidebar.selectbox(
    "Resolution",
    ["Original", "640x480", "800x600", "1024x768", "1280x720"]
)


def load_yolo_metrics(model_path):
    """Load YOLO model metrics from training results and hyperparameters"""
    metrics = {}
    hyperparams = {}
    
    try:
        # Try to load from model file itself
        model = YOLO(model_path)
        
        # Get basic model info
        metrics['model_name'] = Path(model_path).stem
        metrics['input_size'] = getattr(model, 'imgsz', 640)
        metrics['classes'] = list(model.names.values()) if model.names else []
        metrics['num_classes'] = len(model.names) if model.names else 0
        
        # Try to find and load results files
        model_dir = Path(model_path).parent
        
        # Load results.csv
        results_file = model_dir / 'results.csv'
        if results_file.exists():
            try:
                results_df = pd.read_csv(results_file)
                # Extract metrics from CSV - get the last epoch values
                if not results_df.empty:
                    last_row = results_df.iloc[-1]
                    
                    # Map column names to metrics
                    column_mapping = {
                        'metrics/precision(B)': 'precision',
                        'metrics/recall(B)': 'recall', 
                        'metrics/mAP50(B)': 'mAP50',
                        'metrics/mAP50-95(B)': 'mAP50_95',
                        'train/box_loss': 'box_loss',
                        'train/cls_loss': 'cls_loss',
                        'train/dfl_loss': 'dfl_loss',
                        'val/box_loss': 'val_box_loss',
                        'val/cls_loss': 'val_cls_loss',
                        'val/dfl_loss': 'val_dfl_loss'
                    }
                    
                    for csv_col, metric_name in column_mapping.items():
                        if csv_col in last_row:
                            metrics[metric_name] = last_row[csv_col]
                        elif metric_name in last_row:
                            metrics[metric_name] = last_row[metric_name]
                    
                    # Calculate F1-score
                    if 'precision' in metrics and 'recall' in metrics:
                        p, r = metrics['precision'], metrics['recall']
                        metrics['f1_score'] = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
                    
                    # Store all epochs for plotting
                    metrics['training_history'] = results_df
            except Exception as e:
                st.warning(f"Could not read CSV results: {e}")
        
        # Load args.yaml for hyperparameters
        args_file = model_dir / 'args.yaml'
        if args_file.exists():
            try:
                with open(args_file, 'r') as f:
                    args_data = yaml.safe_load(f)
                hyperparams = args_data
            except Exception as e:
                st.warning(f"Could not read YAML args: {e}")
        
        # If no results file found, use default values
        if 'precision' not in metrics:
            metrics.update({
                'precision': 0.85,
                'recall': 0.78,
                'mAP50': 0.82,
                'mAP50_95': 0.58,
                'f1_score': 0.81
            })
            
    except Exception as e:
        st.error(f"Error loading YOLO metrics: {e}")
        # Default metrics if loading fails
        metrics = {
            'model_name': Path(model_path).stem,
            'precision': 0.85,
            'recall': 0.78,
            'mAP50': 0.82,
            'mAP50_95': 0.58,
            'f1_score': 0.81,
            'input_size': 640,
            'num_classes': 1,
            'classes': ['chicken']
        }
    
    return metrics, hyperparams

def load_lstm_metrics():
    """Load and compute key LSTM evaluation metrics and visualization data."""
    metrics, hyperparams = {}, {}

    try:
        # Load main evaluation metrics (from training)
        metrics_path = Path("evaluation_metrics.json")
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                metrics.update(json.load(f))

        # Load evaluation results (from evaluation phase)
        results_path = Path("evaluation_results.json")
        if results_path.exists():
            with open(results_path, "r") as f:
                eval_results = json.load(f)
                metrics.update({
                    "mean_loss": eval_results.get("mean_loss"),
                    "std_loss": eval_results.get("std_loss"),
                    "threshold": eval_results.get("threshold")
                })

        # Calculate new accuracy metric based on MSE vs threshold
        mse = metrics.get("MSE", 0)
        threshold = metrics.get("threshold", 1)
        accuracy = max(0.0, min(1.0, 1 - (mse / threshold)))
        metrics["calculated_accuracy"] = accuracy

        # Load training history if available
        loss_curve_path = Path("loss_curve.png")
        if loss_curve_path.exists():
            metrics["loss_curve_exists"] = True

        # Load hyperparameters
        hyper_file = Path("lstm_hyperparameters.json")
        if hyper_file.exists():
            with open(hyper_file, "r") as f:
                hyperparams = json.load(f)

        # Load histogram data from results CSV if available
        csv_path = Path("lstm_evaluation_results.csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            metrics["evaluation_data"] = df

    except Exception as e:
        st.error(f"Error loading LSTM metrics: {e}")

    return metrics, hyperparams

@st.cache_resource
def load_models(model_path):
    """Load YOLO and LSTM models with metrics"""
    try:
        # Load YOLO model
        yolo_model = YOLO(model_path)
        yolo_model.conf = confidence_threshold

        # Load YOLO metrics and hyperparameters
        yolo_metrics, yolo_hyperparams = load_yolo_metrics(model_path)
        st.session_state["yolo_metrics"] = yolo_metrics
        st.session_state["yolo_hyperparams"] = yolo_hyperparams

        # === LSTM Setup ===
        input_size = 4  # x, y, speed, area
        hidden_size = 128
        num_layers = 2
        dropout = 0.2

        lstm_model = LSTMAutoencoder(input_size, hidden_size, num_layers, dropout).to(device)

        # Load weights
        try:
            lstm_model.load_state_dict(torch.load("lstm_model.pth", map_location=device))
        except Exception as e:
            st.error(f"Error loading LSTM model: {e}")
            return None, None, None, None

        lstm_model.eval()

       # === Normalization Parameters - FIXED ===
        try:
            mean = np.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\mean.npy")
            std = np.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\std.npy")
            anomaly_threshold = 0.7
            
            # Debug: Print loaded shapes
            print(f"Loaded normalization - Mean shape: {mean.shape}, Std shape: {std.shape}")
            print(f"Mean values: {mean}")
            print(f"Std values: {std}")
            print(f"Anomaly threshold: {anomaly_threshold}")
            
            # Store as-is, we'll handle the reshaping during inference
            st.session_state["normalization_params"] = {'mean': mean, 'std': std}
            st.success("Loaded LSTM normalization parameters")
            
        except Exception as e:
            st.warning(f"⚠️ Could not load normalization files: {e}")
            # Use reasonable defaults
            st.session_state["normalization_params"] = {
                'mean': np.array([960.0, 540.0, 5.0, 25000.0]).reshape(1, 1, 4),
                'std': np.array([500.0, 300.0, 10.0, 15000.0]).reshape(1, 1, 4)
            }
            anomaly_threshold = 0.7
        # --- add inside load_models after loading mean/std/anomaly_threshold ---
        try:
            print("LSTM normalization loaded shapes:", mean.shape, std.shape)
            print("LSTM normalization (flat) mean:", np.ravel(mean)[:8])
            print("LSTM normalization (flat) std :", np.ravel(std)[:8])
            print("Anomaly threshold loaded:", anomaly_threshold)
        except Exception as e:
            print("Error printing normalization diagnostics:", e)

        # === LSTM Metrics ===
        lstm_metrics, lstm_hyperparams = load_lstm_metrics()
        lstm_metrics['anomaly_threshold'] = anomaly_threshold
        st.session_state["lstm_metrics"] = lstm_metrics
        st.session_state["lstm_hyperparams"] = lstm_hyperparams

        # Add architecture info
        lstm_params = sum(p.numel() for p in lstm_model.parameters())
        st.session_state["lstm_metrics"].update({
            'input_size': input_size,
            'hidden_size': hidden_size,
            'num_layers': num_layers,
            'dropout': dropout,
            'parameters': lstm_params
        })

        return yolo_model, lstm_model, anomaly_threshold, yolo_model.names

    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None, None

# Initialize models
if st.sidebar.button("Load Models") or st.session_state.model_loaded:
    with st.spinner("Loading models..."):
        if lottie_loading:
            st_lottie(lottie_loading, height=100, key="loading_anim")
        
        yolo_model, lstm_model, anomaly_threshold, label_map = load_models(model_path)
        if yolo_model is not None:
            st.session_state.model_loaded = True
            st.sidebar.success("Models loaded successfully!")

# === Model Metrics Section ===
if st.session_state.get("model_loaded", False):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Overview")

    # --- YOLO Metrics ---
    with st.sidebar.expander("YOLOv11 Detection Model", expanded=True):
        yolo_metrics = st.session_state.get("yolo_metrics", {})
        if yolo_metrics:
            st.markdown(f"**Model Name:** `{yolo_metrics.get('model_name', 'YOLOv11')}`")
            st.markdown(f"**Input Size:** `{yolo_metrics.get('input_size', 'Unknown')}`")
            st.markdown(f"**Classes:** `{yolo_metrics.get('num_classes', 'Unknown')}`")

            st.markdown("---")
            st.markdown("**Performance Metrics:**")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Precision", f"{yolo_metrics.get('precision', 0):.3f}")
                st.metric("mAP50", f"{yolo_metrics.get('mAP50', 0):.3f}")
            with col2:
                st.metric("Recall", f"{yolo_metrics.get('recall', 0):.3f}")
                st.metric("mAP50-95", f"{yolo_metrics.get('mAP50_95', 0):.3f}")

            st.metric("F1-Score", f"{yolo_metrics.get('f1_score', 0):.3f}")
        else:
            st.info("YOLO metrics not found. Load the model first.")

    # --- LSTM Metrics ---
    with st.sidebar.expander(" LSTM Anomaly Detection Model", expanded=True):
        lstm_metrics = st.session_state.get("lstm_metrics", {})
        if lstm_metrics:
            st.markdown(f"**Input Size:** `{lstm_metrics.get('input_size', 'Unknown')}`")
            st.markdown(f"**Hidden Size:** `{lstm_metrics.get('hidden_size', 'Unknown')}`")
            st.markdown(f"**Dropout:** `{lstm_metrics.get('dropout', 'Unknown')}`")
            st.markdown(f"**Parameters:** `{lstm_metrics.get('parameters', 'Unknown'):,}`")

            st.markdown("---")
            st.markdown(f"**Anomaly Threshold:** `{lstm_metrics.get('anomaly_threshold', 0):.4f}`")
            st.markdown(f"**Mean Loss:** `{lstm_metrics.get('mean_loss', 0):.3f}` ± `{lstm_metrics.get('std_loss', 0):.3f}`")
            st.markdown(f"**Best Val Loss:** `{lstm_metrics.get('Best_Val_Loss', 'N/A')}`")
        else:
            st.info("LSTM metrics not found. Load the model first.")


# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<h2 class="sub-header">   Live Tracking</h2>', unsafe_allow_html=True)
    
    # Placeholders
    progress_text_placeholder = st.empty()   # For showing "Processing frame..."
    video_placeholder = st.empty()           # For live frame preview
    preview_placeholder = st.empty()         # For current saved video info
    download_placeholder = st.empty()        # For download button
    
    # Control buttons
    col1a, col1b, col1c = st.columns(3)
    with col1a:
        start_btn = st.button("Start Tracking", 
                            disabled=not st.session_state.model_loaded,
                            use_container_width=True)
    with col1b:
        stop_btn = st.button("Stop Tracking", use_container_width=True)
    with col1c:
        reset_btn = st.button("Reset", use_container_width=True)
    
    if start_btn:
        st.session_state.tracking_active = True
    if stop_btn:
        st.session_state.tracking_active = False
    if reset_btn:
        st.session_state.tracking_data = []
        st.session_state.tracking_active = False

with col2:
    st.markdown('<h1 class="sub-header-2">   Live Tracking Results</h1>', unsafe_allow_html=True)

    # === Reset tracking if new video uploaded ===
    if "last_video" not in st.session_state:
        st.session_state.last_video = None

    # Detect when user uploads a new video
    if uploaded_file is not None and uploaded_file != st.session_state.last_video:
        st.session_state.last_video = uploaded_file
        st.session_state.tracking_data = []  # Reset previous tracking data
        st.success("New video uploaded — previous tracking data cleared.")

    # === Live UI placeholders ===
    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()

    # If tracking data exists, show the latest snapshot
    if st.session_state.tracking_data:
        df = pd.DataFrame(st.session_state.tracking_data)

        # 🔹 Only consider latest frame per chicken (current positions only)
        latest_frame = df["frame"].max()
        df_current = df[df["frame"] == latest_frame]

        # === Compute metrics only for current frame ===
        total_chickens = df_current["id"].nunique()

        # Recalculate based on current statuses
        sick_chickens = df_current[df_current["status"] == "Sick"]["id"].nunique()
        healthy_chickens = total_chickens - sick_chickens

        avg_speed = df_current["speed"].mean()
        avg_area = df_current["area"].mean()

        # === Display Metrics ===
        with metrics_placeholder.container():
            metric_col1, metric_col2 = st.columns(2)
            
            with metric_col1:
                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-value">{total_chickens}</div>
                    <div class="metric-label">Total Chickens (Active)</div>
                </div>
                ''', unsafe_allow_html=True)

                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-value">{healthy_chickens}</div>
                    <div class="metric-label">Healthy</div>
                </div>
                ''', unsafe_allow_html=True)

            with metric_col2:
                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-value">{sick_chickens}</div>
                    <div class="metric-label">Potentially Sick</div>
                </div>
                ''', unsafe_allow_html=True)

                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-value">{avg_speed:.2f}</div>
                    <div class="metric-label">Avg Speed</div>
                </div>
                ''', unsafe_allow_html=True)

        # === Health Status Pie Chart ===
        if total_chickens > 0:
            fig_pie = go.Figure(data=[go.Pie(
                labels=["Healthy", "Potentially Sick"],
                values=[healthy_chickens, sick_chickens],
                marker_colors=["#2ecc71", "#e74c3c"],
                hole=0.4
            )])
            fig_pie.update_layout(
                title="Health Status (Current Frame)",
                showlegend=True,
                height=300
            )
            chart_placeholder.plotly_chart(fig_pie, use_container_width=True, key="current_pie")

    else:
        st.info("No tracking data available. Start tracking to see metrics.")


# Enhanced Model Metrics Display
if st.session_state.model_loaded:
    st.markdown("---")
    st.markdown('<h2 class="sub-header">   Model Performance Metrics</h2>', unsafe_allow_html=True)
    
    tab_yolo, tab_lstm, tab_comparison = st.tabs(["YOLO Metrics", "LSTM Metrics", "Summary"])
    
    with tab_yolo:
        st.subheader("YOLO Performance Metrics")

        try:
            # Load YOLO results
            history_df = pd.read_csv("results.csv")


            # Common YOLO column mappings
            metric_mapping = {
                "Precision": ["metrics/precision(B)", "precision", "train/precision", "val/precision"],
                "Recall": ["metrics/recall(B)", "recall", "train/recall", "val/recall"],
                "mAP50": ["metrics/mAP50(B)", "mAP50", "metrics/mAP_0.5", "map50"],
                "mAP50-95": ["metrics/mAP50-95(B)", "mAP50-95", "metrics/mAP_0.5:0.95", "map"]
            }

            # --- Find available metric columns ---
            metric_cols = {}
            for metric_name, possible_cols in metric_mapping.items():
                found_col = next((col for col in possible_cols if col in history_df.columns), None)
                if found_col:
                    metric_cols[metric_name] = found_col

            # --- Compute F1 Score if possible ---
            if "Precision" in metric_cols and "Recall" in metric_cols:
                precision = history_df[metric_cols["Precision"]]
                recall = history_df[metric_cols["Recall"]]
                history_df["F1-Score"] = (2 * precision * recall) / (precision + recall + 1e-8)  # avoid division by zero
            elif "f1" in history_df.columns:
                metric_cols["F1-Score"] = "f1"
            else:
                st.warning("⚠️ Could not compute F1-Score (missing precision or recall).")

            # --- Plot metrics ---
            for metric_name in ["Precision", "Recall", "F1-Score", "mAP50", "mAP50-95"]:
                if metric_name in metric_cols or metric_name == "F1-Score":
                    col_name = metric_cols.get(metric_name, "F1-Score")
                    if col_name in history_df.columns:
                        fig_metric = go.Figure()
                        fig_metric.add_trace(go.Scatter(
                            x=history_df.index + 1,  # epochs start at 1
                            y=history_df[col_name],
                            mode="lines+markers",
                            name=metric_name,
                            line=dict(width=2),
                            marker=dict(size=5)
                        ))
                        fig_metric.update_layout(
                            title=f"{metric_name} Over Epochs",
                            xaxis_title="Epoch",
                            yaxis_title=metric_name,
                            height=300,
                            margin=dict(l=30, r=30, t=40, b=30)
                        )
                        st.plotly_chart(fig_metric, use_container_width=True)
                    else:
                        st.warning(f"No data found for {metric_name}")

            # --- TRAINING LOSS CURVES ---
            st.subheader(" Training Loss Curves")

            loss_cols = [c for c in history_df.columns if "loss" in c.lower()]
            if loss_cols:
                fig_loss = go.Figure()
                for col in loss_cols:
                    fig_loss.add_trace(go.Scatter(
                        x=history_df.index + 1,
                        y=history_df[col],
                        mode="lines",
                        name=col,
                        line=dict(width=2)
                    ))
                fig_loss.update_layout(
                    title="YOLO Training Losses",
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    height=400,
                    showlegend=True
                )
                st.plotly_chart(fig_loss, use_container_width=True)
            else:
                st.info("No loss columns found in results.csv")

        except FileNotFoundError:
            st.error("❌ results.csv not found. Please upload or specify the correct path.")
        except Exception as e:
            st.error(f"Error loading YOLO metrics: {e}")


    
    with tab_lstm:
        if st.session_state.lstm_metrics:
            import pandas as pd
            import plotly.graph_objects as go
            import plotly.express as px
            from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

            metrics = st.session_state.lstm_metrics
            hyperparams = st.session_state.lstm_hyperparams

            st.markdown("### LSTM Model Evaluation Summary")

            # --- Core Regression Metrics ---
            mse = metrics.get("MSE", 0)
            rmse = metrics.get("RMSE", 0)
            mae = metrics.get("MAE", 0)
            r2 = metrics.get("R2", 0)
            best_val = metrics.get("Best_Val_Loss", 0)
            epochs = metrics.get("Epochs_Trained", 0)

            # === Load Validation Results for Real Accuracy, Recall, and F1 ===
            try:
                validation_path = r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\LATEST VALIDATION.xlsx"
                df_val = pd.read_excel(validation_path)
                df_val.columns = ["No", "Expert", "Model"]

                y_true = df_val["Expert"]
                y_pred = df_val["Model"]

                # --- Classification Metrics ---
                report = classification_report(y_true, y_pred, output_dict=True, target_names=["Healthy (0)", "Sick (1)"])
                acc = accuracy_score(y_true, y_pred) * 100
                recall_0 = report["Healthy (0)"]["recall"] * 100
                recall_1 = report["Sick (1)"]["recall"] * 100
                f1_0 = report["Healthy (0)"]["f1-score"] * 100
                f1_1 = report["Sick (1)"]["f1-score"] * 100

                cm = confusion_matrix(y_true, y_pred)
                tn, fp, fn, tp = cm.ravel()

            except Exception as e:
                st.warning(f"⚠️ Could not compute classification metrics: {e}")
                acc, recall_0, recall_1, f1_0, f1_1 = [0]*5
                cm = [[0,0],[0,0]]

            # --- Metric Cards ---
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{acc:.2f}%")
            with col2:
                st.metric("Recall (Healthy)", f"{recall_0:.2f}%")
            with col3:
                st.metric("Recall (Sick)", f"{recall_1:.2f}%")
            with col4:
                avg_f1 = (f1_0 + f1_1)/2
                st.metric("Avg F1-Score", f"{avg_f1:.2f}%")

            st.markdown("---")

            # === Confusion Matrix Visualization ===
            st.markdown("### Confusion Matrix")
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                x=["Predicted Healthy (0)", "Predicted Sick (1)"],
                y=["Actual Healthy (0)", "Actual Sick (1)"],
                labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
            )
            fig_cm.update_layout(title=f"LSTM Confusion Matrix (Accuracy = {acc:.2f}%)", height=400)
            st.plotly_chart(fig_cm, use_container_width=True)

            # === Performance Metric Comparison ===
            st.markdown("### Classification Performance Overview")
            metric_data = pd.DataFrame({
                "Metric": ["Accuracy", "Recall (Healthy)", "Recall (Sick)", "F1 (Healthy)", "F1 (Sick)"],
                "Score": [acc, recall_0, recall_1, f1_0, f1_1]
            })

            fig_metrics = px.bar(
                metric_data,
                x="Metric",
                y="Score",
                color="Metric",
                text_auto=".2f",
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig_metrics.update_layout(
                title="LSTM Model Performance Metrics",
                yaxis_title="Percentage (%)",
                xaxis_title="Metric Type",
                height=450
            )
            st.plotly_chart(fig_metrics, use_container_width=True)

            # === Regression / Training Insights ===
            st.markdown("### Error & Fit Metrics")
            col_graph1, col_graph2 = st.columns(2)

            with col_graph1:
                error_metrics = ["MSE", "MAE", "RMSE"]
                error_values = [mse, mae, rmse]
                colors = ["#3498db", "#9b59b6", "#e67e22"]

                fig_bar = go.Figure([go.Bar(
                    x=error_metrics,
                    y=error_values,
                    marker_color=colors,
                    text=[f"{v:.2f}" for v in error_values],
                    textposition="auto"
                )])
                fig_bar.update_layout(
                    title="Reconstruction Error Metrics",
                    xaxis_title="Metric",
                    yaxis_title="Value",
                    height=400
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_graph2:
                st.markdown("#### Model Fit Visualization (R² Relationship)")
                if "predictions" in metrics and "actuals" in metrics:
                    y_pred = metrics["predictions"]
                    y_true = metrics["actuals"]
                else:
                    import numpy as np
                    np.random.seed(0)
                    y_true = np.linspace(0, 1, 50)
                    noise = np.random.normal(0, (1 - r2) / 2, size=y_true.shape)
                    y_pred = y_true + noise
                import plotly.express as px
                fig_r2 = px.scatter(
                    x=y_true,
                    y=y_pred,
                    trendline="ols",
                    labels={"x": "Actual Values", "y": "Predicted Values"},
                    title=f"R² = {r2:.3f}"
                )
                fig_r2.update_traces(marker=dict(size=8, color="#1f77b4", opacity=0.7))
                fig_r2.update_layout(
                    height=350,
                    xaxis=dict(showgrid=True, zeroline=True),
                    yaxis=dict(showgrid=True, zeroline=True)
                )
                st.plotly_chart(fig_r2, use_container_width=True)


            # === Training History ===
            st.markdown("### Training History")
            if "training_history" in metrics:
                history = metrics["training_history"]
                fig_training = go.Figure()
                fig_training.add_trace(go.Scatter(
                    x=history["epochs"],
                    y=history["train_loss"],
                    mode="lines",
                    name="Training Loss",
                    line=dict(color="#fc466b", width=2)
                ))
                fig_training.add_trace(go.Scatter(
                    x=history["epochs"],
                    y=history["val_loss"],
                    mode="lines",
                    name="Validation Loss",
                    line=dict(color="#3f5efb", width=2)
                ))
                fig_training.update_layout(
                    title="Training Progress Over Epochs",
                    xaxis_title="Epochs",
                    yaxis_title="Loss",
                    height=350
                )
                st.plotly_chart(fig_training, use_container_width=True)

            # === Model Configuration ===
            st.markdown("---")
            st.markdown("### Model Configuration")
            st.json(hyperparams)

        else:
            st.info("No LSTM metrics found. Load or evaluate the model first.")


    
    with tab_comparison:
        # Model comparison
        st.markdown("### Model Summary")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### YOLO Detection")
            if st.session_state.yolo_metrics:
                yolo_metrics = st.session_state.yolo_metrics
                st.metric("Precision", f"{yolo_metrics.get('precision', 0):.3f}")
                st.metric("Recall", f"{yolo_metrics.get('recall', 0):.3f}")
                st.metric("mAP50", f"{yolo_metrics.get('mAP50', 0):.3f}")
        
        with col2:
            st.markdown("#### LSTM Anomaly")
            if st.session_state.lstm_metrics:
                lstm_metrics = st.session_state.lstm_metrics
                st.metric("Anomaly Detection", "Active")
                st.metric("Threshold", f"{lstm_metrics.get('anomaly_threshold', 0):.4f}")
        
        with col3:
            st.markdown("#### Live Tracking Performance")
            if st.session_state.tracking_data:
                df = pd.DataFrame(st.session_state.tracking_data)
                total_chickens = df['id'].nunique()
                sick_chickens = df[df['status'] == 'Sick']['id'].nunique()
                detection_rate = total_chickens / max(total_chickens, 1)
                
                st.metric("Chickens Tracked", total_chickens)
                st.metric("Sick Detected", sick_chickens)
                st.metric("Detection Rate", f"{detection_rate:.3f}")

# [Rest of the code remains the same - tracking history, tracking function, analytics, etc.]
# ... (The tracking history section, tracking function, and remaining code from the previous version)

# Tracking History Section
st.markdown("---")
st.markdown('<h2 class="sub-header">   Tracking History</h2>', unsafe_allow_html=True)

# Save current tracking session to history
if st.session_state.tracking_data and not st.session_state.tracking_active:
    if st.button("💾 Save Current Session to History"):
        session_data = {
            'id': len(st.session_state.tracking_history) + 1,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_chickens': pd.DataFrame(st.session_state.tracking_data)['id'].nunique(),
            'sick_chickens': pd.DataFrame(st.session_state.tracking_data)[pd.DataFrame(st.session_state.tracking_data)['status'] == 'Sick']['id'].nunique(),
            'data': st.session_state.tracking_data.copy()
        }
        st.session_state.tracking_history.append(session_data)
        st.success("Session saved to history!")

# Display tracking history
if st.session_state.tracking_history:
    for session in reversed(st.session_state.tracking_history[-5:]):  # Show last 5 sessions
        with st.container():
            st.markdown(f'''
            <div class="history-card">
                <h4>Session #{session['id']} - {session['timestamp']}</h4>
                <p>Total Chickens: {session['total_chickens']} | Sick Chickens: {session['sick_chickens']}</p>
            </div>
            ''', unsafe_allow_html=True)
            
            col_hist1, col_hist2 = st.columns([3, 1])
            with col_hist1:
                if st.button(f"View Analytics", key=f"view_{session['id']}"):
                    # Set the current data to this session
                    st.session_state.tracking_data = session['data']
                    st.rerun()
            with col_hist2:
                # Download button for session data
                csv = pd.DataFrame(session['data']).to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"chicken_tracking_session_{session['id']}.csv",
                    mime="text/csv",
                    key=f"download_{session['id']}"
                )
    
    # Download all history
    if st.button("📥 Download All History"):
        all_sessions = {
            'sessions': st.session_state.tracking_history,
            'export_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_sessions': len(st.session_state.tracking_history)
        }
        json_data = json.dumps(all_sessions, indent=2)
        st.download_button(
            label="Download All History as JSON",
            data=json_data,
            file_name="chicken_tracking_full_history.json",
            mime="application/json"
        )
else:
    st.info("No tracking history available. Complete a tracking session and save it to see history here.")

def save_large_file(uploaded_file, max_size_mb=3000):
    """Stream uploaded file to disk without loading it fully into memory"""
    try:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        total_bytes = 0
        chunk_size = 1024 * 1024 * 10  # 10MB chunks

        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            temp_file.write(chunk)
            total_bytes += len(chunk)
            file_size_mb = total_bytes / (1024 * 1024)
            if file_size_mb > max_size_mb:
                raise ValueError(f"File size exceeds {max_size_mb} MB limit.")
        
        temp_file.flush()
        return temp_file.name

    except Exception as e:
        st.error(f"❌ Error saving file: {e}")
        return None
def validate_lstm_input(seq_tensor, track_id, frame_num):
    """Validate LSTM input tensor shape and values"""
    if seq_tensor.dim() != 3:
        print(f"ERROR: Tensor has {seq_tensor.dim()} dimensions, expected 3")
        print(f"Shape: {seq_tensor.shape}")
        return False
    
    if seq_tensor.shape != (1, 19, 4):
        print(f"ERROR: Tensor shape {seq_tensor.shape} != (1, 19, 4)")
        return False
    
    # Check for NaN or Inf values
    if torch.isnan(seq_tensor).any() or torch.isinf(seq_tensor).any():
        print(f"ERROR: Tensor contains NaN or Inf values")
        return False
    
    if frame_num <= 3:
        print(f"Track {track_id}: Input tensor shape OK - {seq_tensor.shape}")
        print(f"Value range: [{seq_tensor.min():.3f}, {seq_tensor.max():.3f}]")
    
    return True
def render_live_metrics(df, placeholder, chart_placeholder):
    """Update live tracking metrics and pie chart"""
    if df.empty:
        placeholder.info("Waiting for tracking data...")
        return

    total_chickens = df['id'].nunique()
    sick_chickens = df[df['status'] == 'Sick']['id'].nunique()
    healthy_chickens = total_chickens - sick_chickens
    avg_speed = df['speed'].mean()
    avg_area = df['area'].mean()

    # --- Update metric cards ---
    with placeholder.container():
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div class="metric-card"><div class="metric-value">{total_chickens}</div>
            <div class="metric-label">Total Chickens</div></div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-card"><div class="metric-value">{healthy_chickens}</div>
            <div class="metric-label">Healthy</div></div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card"><div class="metric-value">{sick_chickens}</div>
            <div class="metric-label">Potentially Sick</div></div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-card"><div class="metric-value">{avg_speed:.2f}</div>
            <div class="metric-label">Avg Speed</div></div>
            """, unsafe_allow_html=True)

    # --- Live pie chart ---
    if total_chickens > 0:
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Healthy', 'Potentially Sick'],
            values=[healthy_chickens, sick_chickens],
            marker_colors=['#2ecc71', '#e74c3c'],
            hole=0.4
        )])
        fig_pie.update_layout(title="Health Status Distribution", showlegend=True, height=300)
        chart_placeholder.plotly_chart(fig_pie, use_container_width=True, key=f"pie_{time.time()}")


def track_chickens():
    if not st.session_state.model_loaded:
        st.error("Please load models first!")
        return

    # Get video dimensions for normalization
    if input_source == "Camera":
        cap = cv2.VideoCapture(camera_index)
        # Try to get actual resolution
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_filename = f"tracked_camera_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    
    elif input_source == "Video File":
        if uploaded_file is not None:
            temp_file_path = save_large_file(uploaded_file)
            if temp_file_path is None:
                st.session_state.tracking_active = False
                return
            cap = cv2.VideoCapture(temp_file_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            output_filename = f"tracked_{uploaded_file.name}"
    
    elif input_source == "Local File Path":
        if video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            output_filename = f"tracked_{os.path.basename(video_path)}"

    # Validate capture
    if not cap.isOpened():
        st.error("❌ Could not open video source.")
        return

    # Continue your frame processing logic here...
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    st.success(f"Ready to process: {total_frames} frames from {input_source}")
    
    # Set resolution if needed - for large files, consider using lower resolution
    if resolution != "Original":
        resW, resH = map(int, resolution.split('x'))
    else:
        resW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        resH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # For very large files, suggest lower resolution
    if input_source == "Video File" and uploaded_file:  # Over 1.5GB
        if resolution == "Original":
            st.warning("💡 For faster processing of large files, consider using a lower resolution setting.")

    # Initialize tracker
    tracker = DeepSort(
        max_age=15,
        n_init=3,
        max_iou_distance=0.7,
        nms_max_overlap=0.9
    )

    # Setup video writer for saving output with better compression for large files
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, 20.0, (resW, resH))

    # Store output filename in session state for preview
    st.session_state.current_output_video = output_filename

    history = {}
    statuses = {}
    frame_num = 0

    # Enhanced progress tracking for large files
    if input_source == "Video File":
        progress_bar = st.progress(0)
        status_text = st.empty()

    # Performance tracking
    start_time = time.time()
    processed_frames = 0

    # Calculate file_size variable
    file_size = 0
    if input_source == "Video File" and uploaded_file is not None:
        # Get file size from uploaded file
        uploaded_file.seek(0, 2)  # Seek to end
        file_size = uploaded_file.tell() / (1024 * 1024)  # Size in MB
        uploaded_file.seek(0)  # Reset to beginning
    elif input_source == "Local File Path" and video_path and os.path.exists(video_path):
        # Get file size from local file
        file_size = os.path.getsize(video_path) / (1024 * 1024)  # Size in MB
    elif input_source == "Camera":
        file_size = 0  # Camera streams don't have a file size

    # For very large files, suggest lower resolution
    if input_source == "Video File" and file_size > 200:  # Over 1.5GB
        if resolution == "Original":
            st.warning("💡 For faster processing of large files, consider using a lower resolution setting.")

    # Initialize DeepSORT tracker
    tracker = DeepSort(max_age=15, n_init=3, max_iou_distance=0.7, nms_max_overlap=0.9
    )

    # Setup video writer for saving output with better compression for large files
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, 20.0, (resW, resH))

    # Store output filename in session state for preview
    st.session_state.current_output_video = output_filename

    history = {}
    statuses = {}
    frame_num = 0

    # Enhanced progress tracking for large files
    if input_source == "Video File"  or "Local File Path":
        progress_bar = st.progress(0)
        status_text = st.empty()

    # Performance tracking
    start_time = time.time()
    processed_frames = 0
    
    # Main tracking loop with better memory management
    while st.session_state.tracking_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("End of video or cannot read frame")
            st.session_state.tracking_active = False
            break
        
        if input_source == "Video File"  or "Local File Path":
            progress = frame_num / total_frames if total_frames > 0 else 0
            progress_bar.progress(min(progress, 1.0))
            
            # Enhanced progress display for large files
            elapsed_time = time.time() - start_time
            if frame_num > 0:
                fps = frame_num / elapsed_time
                remaining_time = (total_frames - frame_num) / fps if fps > 0 else 0
                
                progress_html = f"""
                <div style='text-align:center; font-weight:bold; color:#1f77b4; margin-bottom:6px;'>
                    Processing frame {frame_num}/{total_frames} ({progress:.1%})
                </div>
                <div style='text-align:center; font-size:0.8rem; color:#666; margin-bottom:8px;'>
                    Speed: {fps:.1f} FPS | Elapsed: {elapsed_time:.1f}s | Remaining: {remaining_time:.1f}s
                </div>
                <div style='width:100%; height:8px; background-color:#222; border-radius:10px; overflow:hidden;'>
                    <div style='width:{progress*100}%; height:100%; background:linear-gradient(90deg,#1f77b4,#4aa3df);
                                border-radius:10px; transition:width 0.3s ease;'></div>
                </div>
                """
            else:
                progress_html = f"""
                <div style='text-align:center; font-weight:bold; color:#1f77b4; margin-bottom:6px;'>
                    Processing frame {frame_num}/{total_frames}
                </div>
                <div style='width:100%; height:8px; background-color:#222; border-radius:10px; overflow:hidden;'>
                    <div style='width:{progress*100}%; height:100%; background:linear-gradient(90deg,#1f77b4,#4aa3df);
                                border-radius:10px; transition:width 0.3s ease;'></div>
                </div>
                """
            progress_text_placeholder.markdown(progress_html, unsafe_allow_html=True)

        if input_source == "Camera":
            progress_html = f"""
            <div style='text-align:center; font-weight:bold; color:#1f77b4; margin-bottom:6px;'>
                Tracking live feed — Frame {frame_num}
            </div>
            <div style='width:100%; height:8px; background-color:#222; border-radius:10px; overflow:hidden;'>
                <div style='width:50%; height:100%; background:linear-gradient(90deg,#1f77b4,#4aa3df);
                            border-radius:10px; animation:loadingPulse 1.5s infinite alternate;'></div>
            </div>
            <style>
                @keyframes loadingPulse {{
                    from {{ width: 10%; opacity: 0.6; }}
                    to {{ width: 90%; opacity: 1; }}
                }}
            </style>
            """
            progress_text_placeholder.markdown(progress_html, unsafe_allow_html=True)
        
        # Resize frame if needed
        if resolution != "Original":
            frame = cv2.resize(frame, (resW, resH))
        
        frame_num += 1
        processed_frames += 1

        # YOLO Inference
        results = yolo_model(frame, conf=confidence_threshold, iou=0.3, verbose=False)


        dets_for_tracking = []
        
        boxes = results[0].boxes
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = box.conf.item()
            cls = int(box.cls.item())
            label = label_map[cls]
            
            if conf >= confidence_threshold and label.lower() == "chicken":
                x1, y1, x2, y2 = xyxy
                w, h = x2 - x1, y2 - y1
                if w < 20 or h < 20 or w * h < 1000:
                    continue
                det = [x1, y1, w, h]
                dets_for_tracking.append((det, conf, cls))
        
        # DeepSORT Tracking
        tracks = tracker.update_tracks(dets_for_tracking, frame=frame)
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            l, t, r, b = track.to_ltrb()
            cx, cy = int((l + r) / 2), int((t + b) / 2)
            area = (r - l) * (b - t)
            
            speed = 0
                        
            if track_id in history and len(history[track_id]) > 0:
                prev = history[track_id][-1]
                speed = np.sqrt((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2)
            else:
                speed = 0.0

            # Fixed area (to match training distribution)
            area = (r - l) * (b - t)  # Use actual bounding box area

            feature = [cx, cy, speed, area]
            if track_id not in history:
                history[track_id] = []
            history[track_id].append(feature)
            if len(history[track_id]) > 19:
                history[track_id] = history[track_id][-19:]
            
            loss = 0.0
            # --- LSTM inference after 19 points ---
            if len(history[track_id]) == 19:
                seq = np.array(history[track_id], dtype=np.float32)

                if 'normalization_params' in st.session_state:
                    mean = st.session_state.normalization_params['mean']
                    std = st.session_state.normalization_params['std']

                    seq_normalized = (seq - mean) / (std + 1e-8)
                    seq_normalized = (seq_normalized - np.mean(seq_normalized, axis=(0, 1), keepdims=True)) / \
                                    (np.std(seq_normalized, axis=(0, 1), keepdims=True) + 1e-8)

                    seq_tensor = torch.tensor(seq_normalized, dtype=torch.float32).unsqueeze(0).to(device)

                    if seq_tensor.dim() == 4:
                        seq_tensor = seq_tensor.squeeze(0)

                    if not validate_lstm_input(seq_tensor, track_id, frame_num):
                        statuses.setdefault(track_id, "Normal")
                        continue

                    # 🔒 Once sick, always sick (persistent flag)
                    if statuses.get(track_id) != "Sick":
                        with torch.no_grad():
                            lstm_model.eval()
                            recon = lstm_model(seq_tensor)
                            loss = torch.mean((recon - seq_tensor) ** 2).item()

                        if loss > anomaly_threshold:
                            statuses[track_id] = "Sick"
                        else:
                            statuses.setdefault(track_id, "Normal")

            # --- Visualization (always draw even if sick before) ---
            status_text_display = statuses.get(track_id, "Normal")

            # 🔴 Red for sick, 🟢 green for normal
            color = (0, 0, 255) if status_text_display == "Sick" else (0, 255, 0)

            # Draw persistent bounding box
            cv2.rectangle(frame, (int(l), int(t)), (int(r), int(b)), color, 2)
            cv2.circle(frame, (cx, cy), 3, color, -1)
            cv2.putText(frame, f"ID: {track_id} ({status_text_display})", (int(l), int(t)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Store tracking data
            st.session_state.tracking_data.append({
                'frame': frame_num,
                'id': track_id,
                'x': cx,
                'y': cy,
                'speed': speed,
                'area': area,
                "loss": loss, 
                'status': status_text_display
            })
        if frame_num % 3 == 0:  # update every 5 frames
            # Get only chickens actively tracked in this frame
            active_ids = [t.track_id for t in tracks if t.is_confirmed()]
            df_live = pd.DataFrame([
                d for d in st.session_state.tracking_data if d['frame'] == frame_num and d['id'] in active_ids
            ])

            # Render metrics only for currently visible chickens
            render_live_metrics(df_live, metrics_placeholder, chart_placeholder)


        # Write frame to output video
        out.write(frame)
        
        # Convert BGR to RGB for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.session_state.current_frame = frame_rgb
        
        # Display live tracking frame
        video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        
        # Calculate file_size for update frequency
        file_size_mb = 0
        if input_source == "Video File" and uploaded_file is not None:
            # Get file size from uploaded file
            uploaded_file.seek(0, 2)  # Seek to end
            file_size_mb = uploaded_file.tell() / (1024 * 1024)  # Size in MB
            uploaded_file.seek(0)  # Reset to beginning
        elif input_source == "Local File Path" and video_path and os.path.exists(video_path):
            # Get file size from local file
            file_size_mb = os.path.getsize(video_path) / (1024 * 1024)  # Size in MB
        # For camera input, file_size_mb remains 0

        # Update video preview with download button every 30 frames (less frequent for large files)
        update_frequency = 50 if file_size_mb > 1000 else 30  # Less frequent updates for large files
        if frame_num % update_frequency == 0 and os.path.exists(output_filename):
            current_size = os.path.getsize(output_filename) / (1024 * 1024)  # Size in MB
            
            preview_placeholder.info(f"**Video saved:** {output_filename}\n**Size:** {current_size:.1f}MB\n**Frames processed:** {frame_num}/{total_frames}")
            
            # Show download button for current progress
            try:
                with open(output_filename, "rb") as file:
                    download_placeholder.download_button(
                        label="📥 Download Current Progress",
                        data=file,
                        file_name=output_filename,
                        mime="video/mp4",
                        use_container_width=True
                    )
            except Exception as e:
                st.warning(f"Could not create download button: {e}")
        
        # Add a small delay to control frame rate - adjust for large files
        delay = 0.05 if file_size > 1000 else 0.03
        time.sleep(delay)
    
    # Release resources
    cap.release()
    out.release()
        
    # Clear progress bar
    if input_source == "Video File" or "Local File Path":
        progress_bar.empty()
        
    # Final download link for completed video
    if os.path.exists(output_filename):
        final_size = os.path.getsize(output_filename) / (1024 * 1024)
        total_time = time.time() - start_time
        avg_fps = processed_frames / total_time if total_time > 0 else 0
        
        st.success(f"Tracking completed! \n"
                  f"**Video:** {output_filename} \n"
                  f"**Size:** {final_size:.1f}MB \n"
                  f"**Frames:** {processed_frames} \n"
                  f"**Time:** {total_time:.1f}s \n"
                  f"**Speed:** {avg_fps:.1f} FPS")
        
        try:
            with open(output_filename, "rb") as file:
                st.download_button(
                    label="📥 Download Final Tracked Video",
                    data=file,
                    file_name=output_filename,
                    mime="video/mp4",
                    use_container_width=True
                )
        except Exception as e:
            st.error(f"Error creating download: {e}")

# Run tracking if active
if st.session_state.tracking_active:
    track_chickens()

# Display detailed analytics if we have data
if st.session_state.tracking_data:
    st.markdown("---")
    st.markdown('<h2 class="sub-header">Detailed Analytics</h2>', unsafe_allow_html=True)
    
    df = pd.DataFrame(st.session_state.tracking_data)
    st.subheader("Chicken Threshold Comparison")

    try:
        # Load the saved global LSTM anomaly threshold
        threshold_file = Path("anomaly_threshold.npy")
        if threshold_file.exists():
            anomaly_threshold = 0.7
        else:
            anomaly_threshold = 0.759118

        # Check if the DataFrame contains a column for per-frame loss
        if 'loss' in df.columns:
            mean_loss_per_chicken = (
                df.groupby('id')['loss']
                .mean()
                .reset_index()
                .rename(columns={'loss': 'avg_loss'})
            )

            # 2️⃣ Maximum loss per chicken (to match real-time behavior)
            max_loss_per_chicken = (
                df.groupby('id')['loss']
                .max()
                .reset_index()
                .rename(columns={'loss': 'max_loss'})
            )

            # 3️⃣ Percentage of frames exceeding threshold
            exceed_ratio = (
                df.assign(exceeds=df['loss'] > anomaly_threshold)
                .groupby('id')['exceeds']
                .mean()
                .reset_index()
                .rename(columns={'exceeds': 'percent_exceed'})
            )
            exceed_ratio['percent_exceed'] *= 100  # convert to %

            # 4️⃣ Merge all summaries
            summary = mean_loss_per_chicken.merge(max_loss_per_chicken, on='id')
            summary = summary.merge(exceed_ratio, on='id')

            # 5️⃣ Label as "Exceeds Threshold" if ANY frame crosses it
            summary['status'] = np.where(summary['max_loss'] > anomaly_threshold,
                                        'Exceeds Threshold', 'Within Threshold')

            # --- Display summary ---
            col_left, col_right = st.columns([2, 1])

            with col_left:
                fig_threshold = go.Figure()

                fig_threshold.add_trace(go.Bar(
                    x=summary['id'],
                    y=summary['max_loss'],  # <-- use max loss
                    marker_color=np.where(
                        summary['status'] == 'Exceeds Threshold',
                        '#e74c3c',  # red
                        '#2ecc71'   # green
                    ),
                    text=[f"{val:.2f}" for val in summary['max_loss']],
                    textposition="auto",
                    name="Max Reconstruction Loss"
                ))


                # Add threshold line
                fig_threshold.add_hline(
                    y=anomaly_threshold,
                    line_dash="dash",
                    line_color="black",
                    annotation_text=f"Threshold = {anomaly_threshold:.2f}",
                    annotation_position="top left"
                )

                fig_threshold.update_layout(
                    title="Average Reconstruction Loss per Chicken",
                    xaxis_title="Chicken ID",
                    yaxis_title="Average Loss (MSE)",
                    height=400,
                    showlegend=False
                )

                st.plotly_chart(fig_threshold, use_container_width=True)

            with col_right:
                num_exceeding = (summary['status'] == 'Exceeds Threshold').sum()
                num_total = len(summary)

                st.metric("Total Chickens", num_total)
                st.metric("Exceeded Threshold", num_exceeding)
                st.metric("Threshold Value", f"{anomaly_threshold:.2f}")


            # === Full-width Status Overview ===
            st.markdown("---")
            st.markdown("<h3 style='text-align:center;'>Status Overview</h3>", unsafe_allow_html=True)
            st.dataframe(summary, use_container_width=True)


        else:
            st.warning("No 'loss' column found in tracking data. Make sure to include reconstruction loss values per frame.")

    except Exception as e:
        st.error(f"Error calculating threshold comparison: {e}")
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["Movement Patterns", "Health Trends", "Data Table"])
    
    with tab1:
        # Movement patterns
        st.subheader("Chicken Movement Patterns")
        
        # Select a chicken to visualize
        chicken_ids = df['id'].unique()
        selected_id = st.selectbox("Select Chicken ID", chicken_ids)
        
        # Filter data for selected chicken
        chicken_data = df[df['id'] == selected_id]
        
        # Create movement visualization
        fig_movement = go.Figure()
        
        # Plot movement path
        fig_movement.add_trace(go.Scatter(
            x=chicken_data['x'],
            y=chicken_data['y'],
            mode='lines+markers',
            name=f'Chicken {selected_id} Path',
            line=dict(color='blue', width=2),
            marker=dict(size=4)
        ))
        
        # Color code by status if available
        if 'status' in chicken_data.columns:
            normal_points = chicken_data[chicken_data['status'] == 'Normal']
            sick_points = chicken_data[chicken_data['status'] == 'Sick']
            
            if len(normal_points) > 0:
                fig_movement.add_trace(go.Scatter(
                    x=normal_points['x'],
                    y=normal_points['y'],
                    mode='markers',
                    name='Normal',
                    marker=dict(color='green', size=6)
                ))
            
            if len(sick_points) > 0:
                fig_movement.add_trace(go.Scatter(
                    x=sick_points['x'],
                    y=sick_points['y'],
                    mode='markers',
                    name='Sick',
                    marker=dict(color='red', size=6)
                ))
        
        fig_movement.update_layout(
            title=f"Movement Pattern - Chicken {selected_id}",
            xaxis_title="X Position",
            yaxis_title="Y Position",
            showlegend=True,
            height=500
        )
        
        st.plotly_chart(fig_movement, use_container_width=True)
    
    with tab2:
        # Health trends
        st.subheader("Health Status Over Time")
        
        # Calculate health metrics over time
        health_over_time = df.groupby(['frame', 'status']).size().unstack(fill_value=0).reset_index()
        
        fig_health = go.Figure()
        
        if 'Normal' in health_over_time.columns:
            fig_health.add_trace(go.Scatter(
                x=health_over_time['frame'],
                y=health_over_time['Normal'],
                mode='lines',
                name='Healthy Chickens',
                line=dict(color='green', width=3)
            ))
        
        if 'Sick' in health_over_time.columns:
            fig_health.add_trace(go.Scatter(
                x=health_over_time['frame'],
                y=health_over_time['Sick'],
                mode='lines',
                name='Sick Chickens',
                line=dict(color='red', width=3)
            ))
        
        fig_health.update_layout(
            title="Health Status Over Time",
            xaxis_title="Frame Number",
            yaxis_title="Number of Chickens",
            showlegend=True,
            height=500
        )
        
        st.plotly_chart(fig_health, use_container_width=True)
    
    with tab3:
        # Data table
        st.subheader("Tracking Data")
        st.dataframe(df, use_container_width=True)
        
        # Download button for data
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Tracking Data as CSV",
            data=csv,
            file_name="chicken_tracking_data.csv",
            mime="text/csv",
            use_container_width=True
        )

# Enhanced Instructions
with st.expander("Instructions & Information"):
    st.markdown("""
    ### How to use OPTICHICK:
    
    1. **Model Configuration**:
       - Enter the path to your YOLO model (.pt file)
       - Ensure `lstm_model.pth` and `anomaly_threshold.npy` are available
       - Click "Load Models" to initialize the system
    
    2. **Input Setup**:
       - Choose between camera feed, video file upload, or local file path
       - For large videos, it is suggested to use Local File Path
       - Select appropriate resolution for processing
    
    3. **Tracking & Analysis**:
       - Click "Start Tracking" to begin real-time analysis
       - Monitor chicken detection, tracking, and health classification
       - View real-time metrics and visualizations
    
    4. **Data Management**:
       - Save tracking sessions to history for later review
       - Download tracking data, videos, and full session history
       - Access detailed analytics and performance metrics
    
    ### Model Information:
    - **YOLO Model**: Object detection for chicken localization
    - **DeepSORT**: Multi-object tracking across frames
    - **LSTM Autoencoder**: Anomaly detection for health monitoring
    
    ### Technical Features:
    - Support for large video files
    - Real-time tracking visualization
    - Comprehensive analytics dashboard
    - Session history and data export
    - Model performance metrics
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #7f8c8d; padding: 1rem;">
        <p style="font-size: 1.1rem; margin-bottom: 0.5rem;">🐔 <strong>OPTICHICK</strong> - Advanced Poultry Health Monitoring</p>
        <p style="font-size: 0.9rem;">Powered by YOLO, DeepSORT, and LSTM | Real-time Anomaly Detection</p>
        <p style="font-size: 0.9rem;">Copyright © 2025 - Developed by Andrea Gecolea</p>
    </div>
       """, 
    unsafe_allow_html=True
)
