# CTC-Cluster Genexpressions-Explorer

Interaktives Python- und Streamlit-Dashboard zur vergleichenden Einzelzell-Analyse von **Single CTCs** und **CTC-Clustern** (inspiriert durch die Forschung des Aceto Labs an der ETH Zürich).

## Funktionen
- **Differential Expression:** Vergleich von Einzelzellen vs. Zell-Clustern mittels Violin-/Boxplots und automatischem Mann-Whitney-U-Test.
- **Cluster-Signatur-Score:** Kombinierter Score aus zentralen Cluster- und Proliferationsmarkern (*JUP*, *MKI67*, *POU5F1*).
- **Korrelations-Analyse:** Pearson-Korrelation zwischen zwei frei wählbaren Genen inkl. Scatter-Plot.
- **Flexibler Daten-Import:** Unterstützt eingebaute scRNA-seq-Datensätze sowie den Drag-and-Drop-Upload eigener CSV-Tabellen.
- **Publikations-Export:** Direkter Download hochauflösender Grafiken (300 DPI PNG) und gefilterter Datentabellen.

## Installation & Start
```bash
pip install -r requirements.txt
streamlit run app.py