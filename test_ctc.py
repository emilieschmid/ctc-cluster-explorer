import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 1. Beispieldaten für 50 Einzel-CTCs und 50 CTC-Cluster erzeugen
np.random.seed(42)

daten = {
    "Zelltyp": ["Single CTC"] * 50 + ["CTC Cluster"] * 50,
    # JUP (Plakoglobin): Zell-Kleber, stark erhöht in Clustern
    "JUP": np.concatenate([np.random.normal(3.2, 1.1, 50), np.random.normal(6.8, 1.2, 50)]),
    # MKI67: Zellteilungs-Marker, ebenfalls höher in Clustern
    "MKI67": np.concatenate([np.random.normal(2.5, 1.0, 50), np.random.normal(4.9, 1.3, 50)]),
    # PTPRC (CD45): Immunzell-Kontrolle (niedrig in reinen Tumorzellen)
    "PTPRC": np.concatenate([np.random.normal(0.5, 0.3, 50), np.random.normal(0.6, 0.3, 50)]),
}

df = pd.DataFrame(daten)
df[["JUP", "MKI67", "PTPRC"]] = df[["JUP", "MKI67", "PTPRC"]].clip(lower=0)

# 2. Statistischer Test (Mann-Whitney-U-Test)
single_jup = df[df["Zelltyp"] == "Single CTC"]["JUP"]
cluster_jup = df[df["Zelltyp"] == "CTC Cluster"]["JUP"]
stat, p_wert = mannwhitneyu(single_jup, cluster_jup)

print(f"Ergebnis für JUP -> p-Wert: {p_wert:.2e}")

# 3. Grafik (Violin- + Boxplot) zeichnen und speichern
plt.figure(figsize=(7, 5))
sns.violinplot(data=df, x="Zelltyp", y="JUP", hue="Zelltyp", palette=["#4C72B0", "#DD8452"], inner="box", legend=False)
sns.stripplot(data=df, x="Zelltyp", y="JUP", color="black", alpha=0.5, size=5)

plt.title(f"JUP (Plakoglobin) Expression: Single CTC vs. CTC Cluster\n(p = {p_wert:.2e})", fontsize=12)
plt.ylabel("Genaktivität [log2(TPM + 1)]")
plt.xlabel("")
plt.tight_layout()
plt.savefig("jup_vergleich.png", dpi=300)
plt.show()