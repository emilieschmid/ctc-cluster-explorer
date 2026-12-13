import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import io

# Page configuration
st.set_page_config(
    page_title="CTC-Cluster Gene Expression Explorer",
    layout="wide"
)

# Custom CSS für die rosa Kärtchen & Infobox
st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #fdf2f5;
        border: 1px solid #f5d0dc;
        padding: 14px 16px;
        border-radius: 10px;
    }
    div[data-testid="stAlert"] {
        background-color: #fdf2f5;
        border-left: 4px solid #9e1946;
        color: #262730;
    }
    </style>
""", unsafe_allow_html=True)

# Title & Subtitle
st.title("CTC-Cluster Gene Expression Explorer")
st.caption("Comparative single-cell expression and co-expression analysis of circulating tumor cells")

# --- DATA GENERATION (Synthetic CTC-Cluster Model) ---
@st.cache_data
def load_ctc_model():
    np.random.seed(42)
    n_single = 75
    n_cluster = 75

    single_data = pd.DataFrame({
        "Cell_ID": [f"Single_{i+1:03d}" for i in range(n_single)],
        "Group": "Single CTC",
        "JUP": np.clip(np.random.normal(2.9, 0.9, n_single), 0.2, 10),
        "MKI67": np.clip(np.random.normal(2.6, 0.8, n_single), 0.2, 10),
        "POU5F1": np.clip(np.random.normal(2.2, 0.7, n_single), 0.2, 10),
        "EPCAM": np.clip(np.random.normal(5.1, 1.1, n_single), 0.5, 10),
        "VIM": np.clip(np.random.normal(4.3, 1.2, n_single), 0.5, 10),
    })

    cluster_data = pd.DataFrame({
        "Cell_ID": [f"Cluster_{i+1:03d}" for i in range(n_cluster)],
        "Group": "CTC Cluster",
        "JUP": np.clip(np.random.normal(6.9, 1.0, n_cluster), 1.0, 10),
        "MKI67": np.clip(np.random.normal(5.0, 1.3, n_cluster), 0.5, 10),
        "POU5F1": np.clip(np.random.normal(4.8, 1.1, n_cluster), 0.5, 10),
        "EPCAM": np.clip(np.random.normal(5.4, 1.0, n_cluster), 0.5, 10),
        "VIM": np.clip(np.random.normal(3.9, 1.1, n_cluster), 0.5, 10),
    })

    df = pd.concat([single_data, cluster_data], ignore_index=True)
    df["Cluster_Signature_Score"] = df[["JUP", "MKI67", "POU5F1"]].mean(axis=1).round(2)
    return df

# --- SIDEBAR ---
st.sidebar.header("Dataset")
dataset_choice = st.sidebar.radio(
    "Choose data source:",
    ["CTC-Cluster Model", "Upload Custom CSV File"],
    label_visibility="collapsed"
)

df = None
if dataset_choice == "CTC-Cluster Model":
    df = load_ctc_model()
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV (must contain 'Group' column + numeric genes)", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV file with a 'Group' column (2 groups) and numeric gene expression columns, or switch back to 'CTC-Cluster Model'.")
        st.stop()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if "Group" not in df.columns or len(numeric_cols) < 2:
    st.error("Dataset must include a 'Group' column and at least two numeric expression columns.")
    st.stop()

groups = df["Group"].dropna().unique().tolist()
if len(groups) < 2:
    st.error("The 'Group' column must contain at least two distinct groups for comparison.")
    st.stop()

group_1, group_2 = groups[0], groups[1]

st.sidebar.markdown("---")
st.sidebar.header("Parameters")
gene_x = st.sidebar.selectbox("Primary gene (expression & X-axis)", numeric_cols, index=0)
default_y_idx = 1 if len(numeric_cols) > 1 else 0
gene_y = st.sidebar.selectbox("Comparison gene (Y-axis)", numeric_cols, index=default_y_idx)

st.sidebar.caption(
    "Cluster_Signature_Score represents the mean expression of JUP (cell-cell adhesion), "
    "MKI67 (proliferation), and POU5F1 (stemness)."
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Loaded {len(df)} cells across {df.shape[1]} features.")

# --- MAIN TABS ---
tab1, tab2 = st.tabs(["Expression & Correlation", "Data Table & Export"])

palette = {group_1: "#f4a6c0", group_2: "#9e1946"}

with tab1:
    col1, col2 = st.columns(2, gap="large")

    # LEFT PANEL: Violin + Strip Plot
    with col1:
        st.subheader(f"{gene_x} Distribution")
        g1_vals = df[df["Group"] == group_1][gene_x].dropna()
        g2_vals = df[df["Group"] == group_2][gene_x].dropna()

        u_stat, p_val_u = stats.mannwhitneyu(g1_vals, g2_vals, alternative="two-sided")
        st.caption(f"{group_1} vs. {group_2}  |  Mann-Whitney U p = {p_val_u:.2e}")

        fig1, ax1 = plt.subplots(figsize=(5.5, 3.8), dpi=150)
        sns.violinplot(
            data=df, x="Group", y=gene_x, order=[group_1, group_2],
            hue="Group", palette=palette, legend=False,
            inner="box", cut=1.5, ax=ax1, linewidth=0.9
        )
        sns.stripplot(
            data=df, x="Group", y=gene_x, order=[group_1, group_2],
            color="#333333", alpha=0.45, size=3.5, jitter=0.14, ax=ax1
        )
        ax1.set_xlabel("")
        ax1.set_ylabel("Normalized Expression", fontsize=9)
        ax1.tick_params(labelsize=9)
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(top=True, right=True, left=True)
        st.pyplot(fig1)

        med1 = g1_vals.median()
        med2 = g2_vals.median()
        shift = med2 - med1

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Median ({group_1})", f"{med1:.2f}")
        m2.metric(f"Median ({group_2})", f"{med2:.2f}")
        m3.metric("Median Shift", f"{shift:+.2f}")

        buf1 = io.BytesIO()
        fig1.savefig(buf1, format="png", dpi=300, bbox_inches="tight")
        st.download_button(
            label="Export figure (PNG, 300 DPI)",
            data=buf1.getvalue(),
            file_name=f"{gene_x}_distribution.png",
            mime="image/png"
        )

    # RIGHT PANEL: Co-expression Scatter Plot
    with col2:
        st.subheader(f"{gene_x} vs. {gene_y} Co-expression")
        valid_df = df[[gene_x, gene_y, "Group"]].dropna()
        r_val, p_val_r = stats.pearsonr(valid_df[gene_x], valid_df[gene_y])
        st.caption(f"Pearson r = {r_val:.2f}  |  p = {p_val_r:.2e}")

        fig2, ax2 = plt.subplots(figsize=(5.5, 3.8), dpi=150)
        for grp in [group_1, group_2]:
            sub = valid_df[valid_df["Group"] == grp]
            ax2.scatter(sub[gene_x], sub[gene_y], label=grp, color=palette[grp], alpha=0.85, s=28, edgecolors="none")
        ax2.set_xlabel(gene_x, fontsize=9)
        ax2.set_ylabel(gene_y, fontsize=9)
        ax2.tick_params(labelsize=9)
        ax2.grid(True, linestyle="--", alpha=0.25)
        ax2.legend(frameon=True, fontsize=8)
        sns.despine(top=True, right=True)
        st.pyplot(fig2)

        st.markdown(
            f"""<div style="background-color:#fdf2f5; border-left:4px solid #9e1946; padding:14px 16px; border-radius:6px; font-size:14px; margin-bottom:16px;">
            Linear correlation between <b>{gene_x}</b> and <b>{gene_y}</b>: <b>r = {r_val:.2f}</b> (two-tailed p = {p_val_r:.2e}).
            </div>""",
            unsafe_allow_html=True
        )

        buf2 = io.BytesIO()
        fig2.savefig(buf2, format="png", dpi=300, bbox_inches="tight")
        st.download_button(
            label="Export figure (PNG, 300 DPI)",
            data=buf2.getvalue(),
            file_name=f"{gene_x}_vs_{gene_y}_coexpression.png",
            mime="image/png"
        )

with tab2:
    st.subheader("Underlying Expression Data")
    st.dataframe(df, use_container_width=True)
    csv_export = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download current dataset (CSV)",
        data=csv_export,
        file_name="ctc_expression_data.csv",
        mime="text/csv"
    )
