import streamlit as st
import requests
import os
import pandas as pd
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Sentira - Advanced Sentiment Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
        background: linear-gradient(90deg, #4f46e5 0%, #9333ea 100%);
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 2rem;
    }
    
    .sentiment-positive {
        color: #4ade80;
        font-weight: 800;
        font-size: 2.5rem;
        text-shadow: 0 0 20px rgba(74, 222, 128, 0.3);
    }
    
    .sentiment-negative {
        color: #f87171;
        font-weight: 800;
        font-size: 2.5rem;
        text-shadow: 0 0 20px rgba(248, 113, 113, 0.3);
    }
    
    .confidence-value {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #0f172a;
    }
    
    h1 {
        font-weight: 800 !important;
        letter-spacing: -0.05em !important;
        background: linear-gradient(90deg, #fff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# API URL from environment or default
API_URL = os.getenv("API_URL", "http://api:8000")

# Header
col_title, col_logo = st.columns([4, 1])
with col_title:
    st.title("Sentira Intelligence")
    st.markdown("#### Real-time Deep Learning Sentiment Analysis")

st.markdown("---")

# Main Content
col_input, col_result = st.columns([1, 1], gap="large")

with col_input:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Input Stream")
    text_input = st.text_area(
        "Enter text for neural processing:",
        height=200,
        placeholder="E.g., 'The performance was absolutely breathtaking and exceeded all my expectations...'",
        help="Type or paste any text content here."
    )
    
    analyze_btn = st.button("Initialize Analysis")
    st.markdown('</div>', unsafe_allow_html=True)

with col_result:
    if analyze_btn:
        if not text_input.strip():
            st.warning("Neural link requires input text.")
        else:
            with st.spinner("Processing through BERT layers..."):
                try:
                    start_time = datetime.now()
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"text": text_input},
                        timeout=10
                    )
                    latency = (datetime.now() - start_time).total_seconds() * 1000
                    
                    if response.status_code == 200:
                        result = response.json()
                        sentiment = result["sentiment"]
                        confidence = result["confidence"]
                        
                        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                        st.subheader("Analysis Results")
                        
                        # Sentiment Label
                        if sentiment.lower() == "positive":
                            st.markdown(f'<p class="sentiment-positive">{sentiment.upper()}</p>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<p class="sentiment-negative">{sentiment.upper()}</p>', unsafe_allow_html=True)
                        
                        # Confidence Metric
                        st.markdown(f'<p class="confidence-value">{confidence:.1%}</p>', unsafe_allow_html=True)
                        st.caption("Model Confidence Score")
                        
                        st.progress(confidence)
                        
                        st.markdown("---")
                        # Metadata
                        m_col1, m_col2 = st.columns(2)
                        with m_col1:
                            st.write(f"**Latency:** {latency:.0f}ms")
                        with m_col2:
                            st.write(f"**Engine:** DistilBERT")
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                    else:
                        st.error(f"Engine Fault: {response.status_code}")
                except requests.exceptions.ConnectionError:
                    st.error("API Connection Offline. Ensure the backend cluster is operational.")
                except Exception as e:
                    st.error(f"System Error: {e}")
    else:
        st.markdown('<div class="glass-card" style="display:flex; align-items:center; justify-content:center; height:350px; opacity:0.5;">', unsafe_allow_html=True)
        st.write("Awaiting Input for Analysis...")
        st.markdown('</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=80)
    st.title("Sentira Dashboard")
    st.markdown("---")
    
    st.subheader("System Status")
    if st.button("Run Diagnostics"):
        try:
            health_resp = requests.get(f"{API_URL}/health")
            if health_resp.status_code == 200:
                st.success("Core Cluster: ONLINE")
                st.json(health_resp.json())
            else:
                st.error("Core Cluster: DEGRADED")
        except:
            st.error("Core Cluster: UNREACHABLE")
            
    st.markdown("---")
    st.subheader("Project Specs")
    st.info("""
    **Model:** Fine-tuned DistilBERT  
    **Architecture:** Transformers  
    **Deployment:** Docker Compose  
    **Backend:** FastAPI  
    """)
    
    st.markdown("---")
    st.caption("© 2026 Sentira AI Systems")
