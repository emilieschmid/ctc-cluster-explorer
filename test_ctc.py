import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 1. Generate synthetic single-cell data for 50 Single CTCs and 50 CTC Clusters
np.random.seed(42)

data = {
    "Cell_Type": ["Single CTC"] * 50 + ["CTC Cluster"] * 50,
    # JUP (Plakoglobin): Cell-cell adhesion protein, strongly upregulated in clusters
    "JUP": np.concatenate([np.random.normal(3.2, 1.1, 50), np.random.normal(6.8, 1.2, 50)]),
    # MKI67: Proliferation marker, elevated in clusters
    "MKI67": np.concatenate([np.random.normal(2.5, 1.0, 50), np.random.normal(4.9, 1.3, 50)]),
    # PTPRC (CD45): Pan-leukocyte control (low in pure tumor cells)
    "PTPRC": np.concatenate([np.random.normal(0.5, 0.3, 50), np.random.normal(0.6, 0.3, 50)]),
}

df = pd.DataFrame(data)
df[["JUP", "MKI67", "PTPRC"]] = df[["JUP", "MKI67", "PTPRC"]].clip(lower=0)

# 2. Statistical test (Mann-Whitney U test)
single_jup = df[df["Cell_Type"] == "Single CTC"]["JUP"]
cluster_jup = df[df["Cell_Type"] == "CTC Cluster"]["JUP"]
stat, p_val = mannwhitneyu(single_jup, cluster_jup)

print(f"Results for JUP -> p-value: {p_val:.2e}")

# 3. Plot (Violin + Boxplot) and export high-resolution figure
plt.figure(figsize=(7, 5))
sns.violinplot(
    data=df, x="Cell_Type", y="JUP", hue="Cell_Type",
    palette=["#4C72B0", "#DD8452"], inner="box", legend=False
)
sns.stripplot(data=df, x="Cell_Type", y="JUP", color="black", alpha=0.5, size=5)

plt.title(f"JUP (Plakoglobin) Expression: Single CTC vs. CTC Cluster\n(p = {p_val:.2e})", fontsize=12)
plt.ylabel("Gene Expression [log2(TPM + 1)]")
plt.xlabel("")
plt.tight_layout()
plt.savefig("jup_comparison.png", dpi=300)
plt.show()
