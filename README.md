# CTC-Cluster Gene Expression Explorer

Interactive Python and Streamlit dashboard for comparative single-cell gene expression analysis of **Single CTCs** vs. **CTC Clusters** (inspired by metastasis research at the Aceto Lab, ETH Zurich).

**Live App:** [https://ctc-cluster-explorer-emilie.streamlit.app](https://ctc-cluster-explorer-emilie.streamlit.app)

## Features
- **Differential Expression:** Compare single cells vs. cell clusters using violin/box plots and automated Mann-Whitney U testing.
- **Cluster Signature Score:** Composite score derived from key cluster and proliferation markers (*JUP*, *MKI67*, *POU5F1*).
- **Correlation Analysis:** Pearson correlation between any two selected genes with an interactive scatter plot.
- **Flexible Data Import:** Supports built-in scRNA-seq datasets as well as drag-and-drop uploads of custom CSV tables.
- **Publication Export:** One-click download of high-resolution figures (300 DPI PNG) and filtered data tables.

## Installation & Usage
```bash
pip install -r requirements.txt
streamlit run app.py
