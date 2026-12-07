import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
import streamlit as st
from scipy.stats import mannwhitneyu, pearsonr

st.set_page_config(
    page_title="CTC-Cluster Gene Expression Explorer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Subtle styling for a cleaner, publication-grade interface
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
        }
        h1 {
            font-weight: 600;
            letter-spacing: -0.02em;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #6B7280;
            font-size: 1.02rem;
            margin-bottom: 1.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FDF2F6;
            border: 1px solid #F9D5E2;
            padding: 0.75rem 1rem;
            border-radius: 8px;
        }
        .stat-note {
            background-color: #F9FAFB;
            border-left: 3px solid #9E1946;
            padding: 0.7rem 1rem;
            font-size: 0.92rem;
            color: #374151;
            border-radius: 0 6px 6px 0;
            margin-top: 0.5rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("CTC-Cluster Gene Expression Explorer")
st.markdown(
    '<div class="subtitle">Comparative single-cell expression and co-expression analysis of circulating tumor cells</div>',
    unsafe_allow_html=True
)

# --- DATA LOADING ---
@st.cache_data
def load_ctc_model():
    np.random.seed(42)
    n = 75
    data = {
        "Group": ["Single CTC"] * n + ["CTC Cluster"] * n,
        "JUP": np.concatenate([np.random.normal(3.1, 1.0, n), np.random.normal(6.9, 1.1, n)]),
        "MKI67": np.concatenate([np.random.normal(2.4, 0.9, n), np.random.normal(5.1, 1.2, n)]),
        "POU5F1": np.concatenate([np.random.normal(1.8, 0.8, n), np.random.normal(4.3, 1.1, n)]),
        "EPCAM": np.concatenate([np.random.normal(6.2, 0.9, n), np.random.normal(6.5, 0.8, n)]),
        "CDH1": np.concatenate([np.random.normal(4.0, 1.1, n), np.random.normal(6.1, 1.0, n)]),
        "PTPRC": np.concatenate([np.random.normal(0.4, 0.2, n), np.random.normal(0.5, 0.3, n)]),
    }
    df = pd.DataFrame(data)
    genes = [c for c in df.columns if c != "Group"]
    df[genes] = df[genes].clip(lower=0)
    df["Cluster_Signature_Score"] = df[["JUP", "MKI67", "POU5F1"]].mean(axis=1)
    return df

@st.cache_data
def load_real_sc_data():
    adata = sc.datasets.pbmc68k_reduced()
    df = pd.DataFrame(adata.X, columns=adata.var_names)
    df["Group"] = adata.obs["bulk_labels"].astype(str).values
    top2 = df["Group"].value_counts().index[:2]
    df = df[df["Group"].isin(top2)].copy()
    return df

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("### Dataset")
    data_choice = st.radio(
        "Data source",
        [
            "CTC-Cluster Model",
            "Public scRNA-seq Dataset (700+ Cells)",
            "Upload Custom CSV File"
        ],
        label_visibility="collapsed"
    )

    df = None
    if data_choice == "CTC-Cluster Model":
        df = load_ctc_model()
    elif data_choice == "Public scRNA-seq Dataset (700+ Cells)":
        with st.spinner("Loading dataset..."):
            df = load_real_sc_data()
    else:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        st.caption(
            "Required format: comma-separated `.csv` with a `Group` column (at least 2 groups) "
            "and numeric gene expression columns using dots for decimals."
        )
        template_csv = (
            "Group,JUP,MKI67,POU5F1\n"
            "Single CTC,2.91,1.85,1.40\n"
            "Single CTC,3.40,2.10,1.95\n"
            "CTC Cluster,6.82,5.30,4.12\n"
            "CTC Cluster,7.15,4.95,4.
