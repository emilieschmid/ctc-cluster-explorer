import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, pearsonr
import scanpy as sc
import io

st.set_page_config(page_title="CTC-Cluster Explorer", layout="wide")

st.title("🔬 CTC-Cluster Genexpressions-Explorer")
st.markdown("Interaktive Einzelzell-Analyse von **Single CTCs** vs. **CTC-Clustern** (inspiriert durch die Forschung des Aceto Labs, ETH Zürich).")

# --- DATEN LADEN ---
@st.cache_data
def lade_ctc_modell():
    np.random.seed(42)
    n = 75
    daten = {
        "Gruppe": ["Single CTC"] * n + ["CTC Cluster"] * n,
        "JUP": np.concatenate([np.random.normal(3.1, 1.0, n), np.random.normal(6.9, 1.1, n)]),
        "MKI67": np.concatenate([np.random.normal(2.4, 0.9, n), np.random.normal(5.1, 1.2, n)]),
        "POU5F1": np.concatenate([np.random.normal(1.8, 0.8, n), np.random.normal(4.3, 1.1, n)]),
        "EPCAM": np.concatenate([np.random.normal(6.2, 0.9, n), np.random.normal(6.5, 0.8, n)]),
        "CDH1": np.concatenate([np.random.normal(4.0, 1.1, n), np.random.normal(6.1, 1.0, n)]),
        "PTPRC": np.concatenate([np.random.normal(0.4, 0.2, n), np.random.normal(0.5, 0.3, n)]),
    }
    df = pd.DataFrame(daten)
    gene = [c for c in df.columns if c != "Gruppe"]
    df[gene] = df[gene].clip(lower=0)
    # Aceto Cluster-Signatur-Score (Mittelwert aus JUP, MKI67, POU5F1)
    df["Cluster_Signatur_Score"] = df[["JUP", "MKI67", "POU5F1"]].mean(axis=1)
    return df

@st.cache_data
def lade_echte_sc_daten():
    # Lädt einen echten, öffentlich verifizierten Single-Cell-Datensatz über Scanpy
    adata = sc.datasets.pbmc68k_reduced()
    df = pd.DataFrame(adata.X, columns=adata.var_names)
    df["Gruppe"] = adata.obs["bulk_labels"].values
    # Wir nehmen die zwei häufigsten Zellpopulationen für einen sauberen 2-Gruppen-Vergleich
    top2 = df["Gruppe"].value_counts().index[:2]
    df = df[df["Gruppe"].isin(top2)].copy()
    return df

# --- SEITENLEISTE ---
st.sidebar.header("1. Datenquelle wählen")
daten_wahl = st.sidebar.radio(
    "Welchen Datensatz analysieren?",
    ["CTC-Cluster Modell (Aceto-Signatur)", "Echter scRNA-seq Datensatz (700+ Zellen)", "Eigene CSV-Datei hochladen"]
)

df = None
if daten_wahl == "CTC-Cluster Modell (Aceto-Signatur)":
    df = lade_ctc_modell()
elif daten_wahl == "Echter scRNA-seq Datensatz (700+ Zellen)":
    with st.spinner("Lade echten Einzelzell-Datensatz..."):
        df = lade_echte_sc_daten()
else:
    uploaded_file = st.sidebar.file_uploader("CSV-Tabelle hochladen", type=["csv"])
    st.sidebar.caption("Format: Eine Spalte namens 'Gruppe' plus beliebige Gen-Spalten mit Zahlenwerten.")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

if df is None:
    st.info("👈 Bitte lade links eine CSV-Datei hoch oder wähle einen der eingebauten Datensätze.")
    st.stop()

# Gruppen-Spalte und Gene erkennen
gruppen_spalte = "Gruppe" if "Gruppe" in df.columns else df.columns[0]
gene_liste = [c for c in df.select_dtypes(include=[np.number]).columns if c != gruppen_spalte]
gruppen_namen = df[gruppen_spalte].unique()

st.sidebar.header("2. Gene auswählen")
gen_1 = st.sidebar.selectbox("Haupt-Gen (Violin-Plot):", gene_liste, index=0)
gen_2 = st.sidebar.selectbox("Vergleichs-Gen (Korrelation):", gene_liste, index=min(1, len(gene_liste)-1))

# --- HAUPTBEREICH ---
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Expression: {gen_1}")
    g1_vals = df[df[gruppen_spalte] == gruppen_namen[0]][gen_1].dropna()
    g2_vals = df[df[gruppen_spalte] == gruppen_namen[1]][gen_1].dropna()
    _, p_wert = mannwhitneyu(g1_vals, g2_vals)
    diff = g2_vals.median() - g1_vals.median()

    fig1, ax1 = plt.subplots(figsize=(6, 4.5))
    sns.violinplot(data=df, x=gruppen_spalte, y=gen_1, hue=gruppen_spalte,
                   palette=["#4C72B0", "#DD8452"], inner="box", legend=False, ax=ax1)
    sns.stripplot(data=df, x=gruppen_spalte, y=gen_1, color="black", alpha=0.4, size=4, ax=ax1)
    ax1.set_title(f"{gen_1} ({gruppen_namen[0]} vs. {gruppen_namen[1]})\nMann-Whitney p = {p_wert:.2e}", fontsize=10)
    ax1.set_ylabel("Normalisierte Expression")
    ax1.set_xlabel("")
    plt.xticks(rotation=15)
    plt.tight_layout()
    st.pyplot(fig1)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Median {gruppen_namen[0]}", f"{g1_vals.median():.2f}")
    m2.metric(f"Median {gruppen_namen[1]}", f"{g2_vals.median():.2f}")
    m3.metric("Differenz (Median)", f"{diff:+.2f}")

    buf = io.BytesIO()
    fig1.savefig(buf, format="png", dpi=300)
    st.download_button("📥 Grafik als PNG speichern (300 DPI)", data=buf.getvalue(), file_name=f"{gen_1}_plot.png", mime="image/png")

with col2:
    st.subheader(f"Korrelation: {gen_1} vs. {gen_2}")
    r_wert, p_korr = pearsonr(df[gen_1], df[gen_2])

    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    sns.scatterplot(data=df, x=gen_1, y=gen_2, hue=gruppen_spalte,
                    palette=["#4C72B0", "#DD8452"], s=50, alpha=0.8, ax=ax2)
    ax2.set_title(f"Pearson Korrelation: r = {r_wert:.2f} (p = {p_korr:.2e})", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig2)

    st.info(f"**Statistik-Check:** Der Korrelationskoeffizient beträgt **r = {r_wert:.2f}** (p = {p_korr:.2e}).")
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=300)
    st.download_button("📥 Korrelations-Grafik als PNG speichern (300 DPI)", data=buf2.getvalue(), file_name=f"{gen_1}_vs_{gen_2}_korrelation.png", mime="image/png")

with st.expander("📊 Datentabelle ansehen & als Beispiel-CSV herunterladen"):
    st.dataframe(df.head(50))
    csv_daten = df.to_csv(index=False).encode("utf-8")
    st.download_button("📄 Aktuelle Tabelle als CSV herunterladen", data=csv_daten, file_name="ctc_daten_export.csv", mime="text/csv")