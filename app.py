import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, pearsonr
import scanpy as sc
import io

st.set_page_config(page_title="CTC-Cluster Explorer", layout="wide")

st.title("CTC-Cluster Gene Expression Explorer")
st.markdown(
    "Interactive single-cell analysis comparing **Single CTCs** vs. **CTC Clusters**"
)

# --- LOAD DATA ---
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
    # Cluster Signature Score (mean expression of JUP, MKI67, POU5F1)
    df["Cluster_Signature_Score"] = df[["JUP", "MKI67", "POU5F1"]].mean(axis=1)
    return df

@st.cache_data
def load_real_sc_data():
    # Loads a publicly verified single-cell dataset via Scanpy
    adata = sc.datasets.pbmc68k_reduced()
    df = pd.DataFrame(adata.X, columns=adata.var_names)
    # Convert categorical labels to plain strings to drop unused categories
    df["Group"] = adata.obs["bulk_labels"].astype(str).values
    # Select the two most abundant cell populations for a clean 2-group comparison
    top2 = df["Group"].value_counts().index[:2]
    df = df[df["Group"].isin(top2)].copy()
    return df

# --- SIDEBAR ---
st.sidebar.header("1. Select Data Source")
data_choice = st.sidebar.radio(
    "Choose dataset to analyze:",
    [
        "CTC-Cluster Model",
        "Public scRNA-seq Dataset (700+ Cells)",
        "Upload Custom CSV File"
    ]
)

df = None
if data_choice == "CTC-Cluster Model":
    df = load_ctc_model()
elif data_choice == "Public scRNA-seq Dataset (700+ Cells)":
    with st.spinner("Loading single-cell dataset..."):
        df = load_real_sc_data()
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV table", type=["csv"])
    st.sidebar.caption("Format: One column named 'Group' (or 'Gruppe') followed by numeric gene expression columns.")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

if df is None:
    st.info("Please upload a CSV file in the sidebar or select one of the built-in datasets.")
    st.stop()

# Identify group column and numeric gene columns
if "Group" in df.columns:
    group_col = "Group"
elif "Gruppe" in df.columns:
    group_col = "Gruppe"
else:
    group_col = df.columns[0]

df[group_col] = df[group_col].astype(str)
gene_list = [c for c in df.select_dtypes(include=[np.number]).columns if c != group_col]
group_names = df[group_col].unique()

# Dynamic color palette supporting 2, 3, or more groups cleanly
base_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
palette = base_colors[:len(group_names)] if len(group_names) <= len(base_colors) else "Set2"

st.sidebar.header("2. Select Genes")
gene_1 = st.sidebar.selectbox("Gene 1 (Violin Plot & X-Axis):", gene_list, index=0)
gene_2 = st.sidebar.selectbox("Gene 2 (Correlation Y-Axis):", gene_list, index=min(1, len(gene_list) - 1))

# --- MAIN PANEL ---
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Expression: {gene_1}")
    g1_vals = df[df[group_col] == group_names[0]][gene_1].dropna()
    g2_vals = df[df[group_col] == group_names[1]][gene_1].dropna()
    _, p_val = mannwhitneyu(g1_vals, g2_vals)
    diff = g2_vals.median() - g1_vals.median()

    fig1, ax1 = plt.subplots(figsize=(6, 4.5))
    sns.violinplot(
        data=df, x=group_col, y=gene_1, hue=group_col,
        palette=palette, inner="box", legend=False, ax=ax1
    )
    sns.stripplot(data=df, x=group_col, y=gene_1, color="black", alpha=0.4, size=4, ax=ax1)
    ax1.set_title(f"{gene_1} ({group_names[0]} vs. {group_names[1]})\nMann-Whitney U p = {p_val:.2e}", fontsize=10)
    ax1.set_ylabel("Normalized Expression")
    ax1.set_xlabel("")
    plt.xticks(rotation=10)
    plt.tight_layout()
    st.pyplot(fig1)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Median {group_names[0]}", f"{g1_vals.median():.2f}")
    m2.metric(f"Median {group_names[1]}", f"{g2_vals.median():.2f}")
    m3.metric("Difference (Median)", f"{diff:+.2f}")

    buf = io.BytesIO()
    fig1.savefig(buf, format="png", dpi=300)
    st.download_button(
        "Download Expression Plot (300 DPI PNG)",
        data=buf.getvalue(),
        file_name=f"{gene_1}_expression.png",
        mime="image/png"
    )

with col2:
    st.subheader(f"Correlation: {gene_1} vs. {gene_2}")
    r_val, p_corr = pearsonr(df[gene_1], df[gene_2])

    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    sns.scatterplot(
        data=df, x=gene_1, y=gene_2, hue=group_col,
        palette=palette, s=50, alpha=0.8, ax=ax2
    )
    ax2.set_title(f"Pearson Correlation: r = {r_val:.2f} (p = {p_corr:.2e})", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig2)

    st.info(f"**Statistical Summary:** Pearson correlation coefficient **r = {r_val:.2f}** (p = {p_corr:.2e}).")
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=300)
    st.download_button(
        "Download Correlation Plot (300 DPI PNG)",
        data=buf2.getvalue(),
        file_name=f"{gene_1}_vs_{gene_2}_correlation.png",
        mime="image/png"
    )

with st.expander("View Data Table & Export Example CSV"):
    st.dataframe(df.head(50))
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Current Table as CSV",
        data=csv_data,
        file_name="ctc_expression_data.csv",
        mime="text/csv"
    )
