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
        template_rows = [
            "Group,JUP,MKI67,POU5F1",
            "Single CTC,2.91,1.85,1.40",
            "Single CTC,3.40,2.10,1.95",
            "CTC Cluster,6.82,5.30,4.12",
            "CTC Cluster,7.15,4.95,4.60"
        ]
        template_csv = "\n".join(template_rows) + "\n"
        st.download_button(
            "Download example CSV template",
            data=template_csv.encode("utf-8"),
            file_name="example_template.csv",
            mime="text/csv"
        )
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)

    if df is None:
        st.info("Upload a CSV file or select one of the built-in datasets to begin.")
        st.stop()

    if "Group" in df.columns:
        group_col = "Group"
    elif "Gruppe" in df.columns:
        group_col = "Gruppe"
    else:
        group_col = df.columns[0]

    df[group_col] = df[group_col].astype(str)
    gene_list = [c for c in df.select_dtypes(include=[np.number]).columns if c != group_col]
    group_names = df[group_col].unique()

    st.divider()
    st.markdown("### Parameters")
    gene_1 = st.selectbox("Primary gene (expression & X-axis)", gene_list, index=0)
    gene_2 = st.selectbox("Comparison gene (Y-axis)", gene_list, index=min(1, len(gene_list) - 1))

    if data_choice == "CTC-Cluster Model":
        st.caption(
            "**Cluster_Signature_Score** represents the mean expression of *JUP* (cell-cell adhesion), "
            "*MKI67* (proliferation), and *POU5F1* (stemness)."
        )

    st.divider()
    st.caption(f"Loaded {len(df)} cells across {len(gene_list)} features.")

# --- COLOR PALETTE (Light Pink & Deep Pink) ---
pink_palette = ["#F4A6C1", "#9E1946", "#D95F8C", "#6B0F2F", "#F8C8DC"]
palette = pink_palette[:len(group_names)] if len(group_names) <= len(pink_palette) else "RdPu"

# Global matplotlib styling
plt.rcParams.update({
    "axes.edgecolor": "#D1D5DB",
    "axes.linewidth": 0.8,
    "font.size": 9.5
})

# --- MAIN WORKSPACE ---
tab_analysis, tab_data = st.tabs(["Expression & Correlation", "Data Table & Export"])

with tab_analysis:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(f"#### {gene_1} Distribution")
        g1_vals = df[df[group_col] == group_names[0]][gene_1].dropna()
        g2_vals = df[df[group_col] == group_names[1]][gene_1].dropna()
        _, p_val = mannwhitneyu(g1_vals, g2_vals)
        diff = g2_vals.median() - g1_vals.median()

        fig1, ax1 = plt.subplots(figsize=(6, 4.3), dpi=150)
        sns.violinplot(
            data=df, x=group_col, y=gene_1, hue=group_col,
            palette=palette, inner="box", legend=False,
            linewidth=1.1, saturation=0.95, ax=ax1
        )
        sns.stripplot(
            data=df, x=group_col, y=gene_1,
            color="#2D142C", alpha=0.45, size=4, jitter=0.18, ax=ax1
        )
        ax1.set_title(
            f"{group_names[0]} vs. {group_names[1]}  |  Mann-Whitney U p = {p_val:.2e}",
            loc="left", fontsize=9.5, color="#374151", pad=10
        )
        ax1.set_ylabel("Normalized Expression")
        ax1.set_xlabel("")
        ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#D1D5DB")
        sns.despine(ax=ax1, top=True, right=True)
        plt.tight_layout()
        st.pyplot(fig1)

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Median ({group_names[0]})", f"{g1_vals.median():.2f}")
        m2.metric(f"Median ({group_names[1]})", f"{g2_vals.median():.2f}")
        m3.metric("Median Shift", f"{diff:+.2f}")

        buf = io.BytesIO()
        fig1.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        st.download_button(
            "Export figure (PNG, 300 DPI)",
            data=buf.getvalue(),
            file_name=f"{gene_1}_expression.png",
            mime="image/png"
        )

    with col2:
        st.markdown(f"#### {gene_1} vs. {gene_2} Co-expression")
        r_val, p_corr = pearsonr(df[gene_1], df[gene_2])

        fig2, ax2 = plt.subplots(figsize=(6, 4.3), dpi=150)
        sns.scatterplot(
            data=df, x=gene_1, y=gene_2, hue=group_col,
            palette=palette, s=55, alpha=0.85, edgecolor="white", linewidth=0.5, ax=ax2
        )
        ax2.set_title(
            f"Pearson r = {r_val:.2f}  |  p = {p_corr:.2e}",
            loc="left", fontsize=9.5, color="#374151", pad=10
        )
        ax2.legend(title="", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.5)
        ax2.grid(True, linestyle="--", alpha=0.35, color="#D1D5DB")
        sns.despine(ax=ax2, top=True, right=True)
        plt.tight_layout()
        st.pyplot(fig2)

        st.markdown(
            f'<div class="stat-note">Linear correlation between <b>{gene_1}</b> and <b>{gene_2}</b>: '
            f'<b>r = {r_val:.2f}</b> (two-tailed p = {p_corr:.2e}).</div>',
            unsafe_allow_html=True
        )

        buf2 = io.BytesIO()
        fig2.savefig(buf2, format="png", dpi=300, bbox_inches="tight")
        st.download_button(
            "Export figure (PNG, 300 DPI)",
            data=buf2.getvalue(),
            file_name=f"{gene_1}_vs_{gene_2}_correlation.png",
            mime="image/png"
        )

with tab_data:
    st.markdown("#### Expression Matrix Preview")
    st.dataframe(df.head(100), use_container_width=True)
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download full dataset (CSV)",
        data=csv_data,
        file_name="ctc_expression_data.csv",
        mime="text/csv"
    )
