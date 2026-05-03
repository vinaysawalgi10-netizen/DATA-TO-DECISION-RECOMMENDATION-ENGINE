import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

# Import our custom modules
from modules.data_loader import load_data, get_data_profile, preprocess_data, feature_engineering, auto_detect_target
from modules.ml_engine import run_ml_pipeline
from modules.genai_engine import generate_insights

# Set page config for maximum width and title
st.set_page_config(page_title="Data-to-Decision Engine", layout="wide", page_icon="🚀")

# Ensure .env is loaded if it exists
load_dotenv()

# --- Custom CSS for Premium UI ---
st.markdown("""
<style>
    /* Global font and background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.7);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.5);
    }
    
    /* Metrics styling */
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700;
        color: #38bdf8 !important;
        text-shadow: 0 0 10px rgba(56, 189, 248, 0.5);
    }
    
    /* Gradient Headings */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Custom Button */
    div.stButton > button {
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #d946ef);
        background-size: 200% auto;
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 25px;
        font-weight: 600;
        letter-spacing: 1px;
        transition: 0.5s;
    }
    div.stButton > button:hover {
        background-position: right center;
        transform: scale(1.05);
        box-shadow: 0 0 15px rgba(139, 92, 246, 0.6);
    }
    
    /* DataFrame styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --- Title Header ---
st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'>🚀 Auto ML & GenAI Decision Engine</h1>", unsafe_allow_html=True)

# --- Session State Initialization ---
if 'df_raw' not in st.session_state:
    st.session_state.df_raw = None
if 'df_clean' not in st.session_state:
    st.session_state.df_clean = None
if 'df_processed' not in st.session_state:
    st.session_state.df_processed = None
if 'ml_results' not in st.session_state:
    st.session_state.ml_results = None

# --- Sidebar Configuration ---
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    uploaded_file = st.file_uploader("📂 Upload Dataset (CSV/Excel)", type=['csv', 'xls', 'xlsx'])
    
    cohere_key_input = st.text_input("🔑 Cohere API Key", type="password", help="Needed for GenAI Insights")
    API_KEY = cohere_key_input if cohere_key_input else os.getenv("COHERE_API_KEY")
    
    if uploaded_file is not None:
        try:
            with st.spinner("Loading and pre-processing data..."):
                df = load_data(uploaded_file)
                st.session_state.df_raw = df.copy()
                
                # Preprocess Data
                df_clean = preprocess_data(df)
                st.session_state.df_clean = df_clean.copy()
                
                # Auto-Detect Target Column (No UI prompt)
                auto_target = auto_detect_target(df)
                st.session_state.target = auto_target
                
                df_final = feature_engineering(df_clean, target_col=st.session_state.target)
                st.session_state.df_processed = df_final
                
            st.success("Data successfully loaded!")
            
            if auto_target:
                st.info(f"🎯 Target Variable Auto-Detected: **{auto_target}**")
            else:
                st.info("🧩 No target variable detected. Running in **Unsupervised (Clustering)** mode.")
            
            if st.button("🚀 Run ML Engine"):
                with st.spinner("Training Auto-ML models... This might take a minute."):
                    results = run_ml_pipeline(st.session_state.df_processed, st.session_state.target)
                    st.session_state.ml_results = results
                st.success("Machine Learning completed!")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")

# --- Main App Tabs ---
if st.session_state.df_raw is not None:
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Data Overview", 
        "🧹 Data Preprocessing", 
        "🛠️ Feature Engineering", 
        "📈 Exploratory Data Analysis", 
        "🤖 Machine Learning", 
        "🧠 GenAI Insights"
    ])
    
    # ── Tab 1: Data Overview ──────────────────────────────────────────
    with tab1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Raw Data Preview")
        st.dataframe(st.session_state.df_raw.head(15), use_container_width=True)
        
        profile = get_data_profile(st.session_state.df_raw)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", profile['n_rows'])
        col2.metric("Columns", profile['n_cols'])
        col3.metric("Missing Cells", profile['missing_cells'])
        col4.metric("Duplicates", profile['duplicates'])
        st.markdown("</div>", unsafe_allow_html=True)
        
    # ── Tab 2: Data Preprocessing ─────────────────────────────────────
    with tab2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Data Preprocessing")
        st.write("Missing values imputed (KNN/Mode), outliers capped (IQR), and duplicates removed.")
        if st.session_state.df_clean is not None:
            st.dataframe(st.session_state.df_clean.head(15), use_container_width=True)
            col1, col2 = st.columns(2)
            col1.metric("Rows Remaining", st.session_state.df_clean.shape[0])
            col2.metric("Missing Cells Remaining", st.session_state.df_clean.isnull().sum().sum())
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab 3: Feature Engineering ────────────────────────────────────
    with tab3:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Feature Engineering")
        st.write("Dates converted, skewed data log-transformed, rare categories grouped, and categorical features one-hot encoded.")
        if st.session_state.df_processed is not None:
            st.dataframe(st.session_state.df_processed.head(15), use_container_width=True)
            col1, col2 = st.columns(2)
            col1.metric("Total Final Features", st.session_state.df_processed.shape[1])
            col2.metric("Ready for ML?", "✅ Yes (Fully Numeric)")
        st.markdown("</div>", unsafe_allow_html=True)
        
    # ── Tab 4: Exploratory Data Analysis ──────────────────────────────
    with tab4:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Professional Automated EDA")
        df_raw = st.session_state.df_raw
        df_p = st.session_state.df_processed
        
        # Row 1: Missing Values and Correlation
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Missing Value Heatmap (Raw Data)**")
            if df_raw.isnull().sum().sum() > 0:
                fig_miss, ax_miss = plt.subplots(figsize=(8, 6))
                fig_miss.patch.set_alpha(0.0)
                sns.heatmap(df_raw.isnull(), yticklabels=False, cbar=False, cmap='viridis', ax=ax_miss)
                ax_miss.tick_params(colors='white')
                st.pyplot(fig_miss)
            else:
                st.success("No missing values in the raw dataset!")

        with col2:
            st.write("**Feature Correlation Heatmap (Top 15 Features)**")
            fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
            fig_corr.patch.set_alpha(0.0)
            ax_corr.patch.set_alpha(0.0)
            
            num_df = df_p.select_dtypes(include=[np.number])
            if num_df.shape[1] > 1:
                corr = num_df.iloc[:, :15].corr()
                sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr, cbar=False)
                ax_corr.tick_params(colors='white')
                st.pyplot(fig_corr)
            else:
                st.info("Not enough numerical columns for correlation heatmap.")
                
        # Row 2: Target Distribution & Relationships
        if st.session_state.target and st.session_state.target in df_raw.columns:
            target = st.session_state.target
            st.markdown("---")
            
            col3, col4 = st.columns(2)
            
            with col3:
                st.write(f"**Target Distribution: {target}**")
                fig_dist, ax_dist = plt.subplots()
                fig_dist.patch.set_alpha(0.0)
                ax_dist.patch.set_alpha(0.0)
                
                if pd.api.types.is_numeric_dtype(df_raw[target]) and df_raw[target].nunique() > 20:
                    sns.histplot(df_raw[target], kde=True, color="#8b5cf6", ax=ax_dist)
                else:
                    sns.countplot(x=df_raw[target], palette="magma", ax=ax_dist)
                
                ax_dist.tick_params(colors='white')
                ax_dist.xaxis.label.set_color('white')
                ax_dist.yaxis.label.set_color('white')
                st.pyplot(fig_dist)
                
            with col4:
                st.write(f"**Feature Impact on {target}**")
                fig_box, ax_box = plt.subplots()
                fig_box.patch.set_alpha(0.0)
                ax_box.patch.set_alpha(0.0)
                
                # Pick a continuous feature to plot against the target
                cont_cols = df_p.drop(columns=[target], errors='ignore').select_dtypes(include=[np.number]).columns
                if len(cont_cols) > 0 and df_raw[target].nunique() <= 20:
                    # Categorical target: Boxplot of top continuous feature vs target
                    sns.boxplot(x=df_raw[target], y=df_p[cont_cols[0]], palette="Set2", ax=ax_box)
                elif len(cont_cols) > 0:
                    # Numerical target: Scatterplot of top continuous feature vs target
                    sns.scatterplot(x=df_p[cont_cols[0]], y=df_raw[target], color="#38bdf8", ax=ax_box)
                
                ax_box.tick_params(colors='white')
                ax_box.xaxis.label.set_color('white')
                ax_box.yaxis.label.set_color('white')
                st.pyplot(fig_box)
                
        # Row 3: Pairplot (Limited to avoid lag)
        st.markdown("---")
        st.write("**Feature Pairplot (Top 4 Features)**")
        if num_df.shape[1] > 1:
            # Pairplot can be extremely slow, so limit to top 4 features
            cols_to_plot = num_df.columns[:4].tolist()
            if st.session_state.target in df_raw.columns and df_raw[st.session_state.target].nunique() <= 10:
                # Add target for hue if classification
                hue_col = st.session_state.target
                plot_df = pd.concat([df_p[cols_to_plot], df_raw[hue_col]], axis=1)
                fig_pair = sns.pairplot(plot_df, hue=hue_col, corner=True, palette="husl")
            else:
                fig_pair = sns.pairplot(df_p[cols_to_plot], corner=True)
                
            fig_pair.fig.patch.set_alpha(0.0)
            for ax in fig_pair.axes.flatten():
                if ax is not None:
                    ax.patch.set_alpha(0.0)
                    ax.tick_params(colors='white')
                    ax.xaxis.label.set_color('white')
                    ax.yaxis.label.set_color('white')
            st.pyplot(fig_pair)
            
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab 5: Machine Learning ───────────────────────────────────────
    with tab5:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        if st.session_state.ml_results:
            res = st.session_state.ml_results
            if "error" in res:
                st.error(res["error"])
            else:
                st.subheader(f"Optimal Model Selected: {res.get('best_model_name', res.get('best_model', 'Unknown'))}")
                st.write(f"**Task Detected:** {res.get('task_type')}")
                
                st.markdown("### Performance Metrics")
                mets = res.get('metrics', {})
                cols = st.columns(len(mets))
                for i, (k, v) in enumerate(mets.items()):
                    cols[i].metric(k, f"{v:.4f}")
                
                if res.get('feature_importances'):
                    st.markdown("### Top Feature Drivers")
                    importances = res['feature_importances']
                    fig3, ax3 = plt.subplots(figsize=(8, 4))
                    fig3.patch.set_alpha(0.0)
                    ax3.patch.set_alpha(0.0)
                    
                    sns.barplot(x=list(importances.values()), y=list(importances.keys()), palette="viridis", ax=ax3)
                    ax3.tick_params(colors='white')
                    st.pyplot(fig3)
        else:
            st.info("👈 Please select a Target Column and click 'Run ML Engine' in the sidebar.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab 6: GenAI Insights ─────────────────────────────────────────
    with tab6:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        if st.session_state.ml_results:
            if not API_KEY:
                st.warning("⚠️ Please provide a Cohere API Key in the sidebar to generate insights.")
            else:
                if st.button("✨ Generate AI Business Report", key="genai_btn"):
                    with st.spinner("Consulting GenAI for Business Insights..."):
                        profile = get_data_profile(st.session_state.df_raw)
                        report = generate_insights(profile, st.session_state.ml_results, API_KEY)
                        st.markdown("### Executive AI Report")
                        st.markdown(report)
        else:
            st.info("👈 Run the ML Engine first before generating insights.")
        st.markdown("</div>", unsafe_allow_html=True)

else:
    # Landing page UI when no data is uploaded
    st.markdown("""
    <div style="text-align: center; padding: 50px; margin-top: 50px;" class="glass-card">
        <h2>Welcome to the Future of Data Analysis</h2>
        <p style="font-size: 1.2rem; color: #cbd5e1; max-width: 600px; margin: 0 auto;">
            Upload your messy, raw datasets in the sidebar. Our Auto-ML pipeline will instantly clean it, engineer features, select the absolute best predictive algorithms, and present actionable business insights via Cohere GenAI.
        </p>
        <p style="font-size: 4rem; margin-top: 20px;">🚀 📊 🤖</p>
    </div>
    """, unsafe_allow_html=True)
