# Post-COVID Digital Use and Well-Being (N=622)

This repository contains the analysis of digital device and internet usage, online purposes, and health effects in relation to psychological well-being (PWB) across recent post-COVID survey periods.

## 📊 Core Findings
- **Digital Breadth vs. Health**: A strong positive association exists between the breadth of online purposes and self-reported health effects.
- **Physical Activity**: High online-purpose users report slightly lower physical activity levels.
- **Well-Being Strains**: Significant negative correlations between well-being and reported health effects ($r_s = -0.32$).
- **User Segments**: Identified three distinct behavioral profiles:
    1. **Low Usage**: Minimal digital footprint and health effects.
    2. **High Integration**: Multi-device, high-purpose users with moderate health effects.
    3. **Strained Users**: Moderate usage but higher health effects and lower PWB/exercise.

---

## 📂 Repository Structure

### Data Files (CSV)
- **[normalized_merged.csv](file:///e:/Research/Covid%202026/normalized_merged.csv)**: The primary, cleaned, and normalized dataset containing 622 responses across 89 variables.
- **[merged_survey_normalized.csv](file:///e:/Research/Covid%202026/merged_survey_normalized.csv)**: Alternative normalized dataset.
- **[Old.csv](file:///e:/Research/Covid%202026/Old.csv)** & **[New.csv](file:///e:/Research/Covid%202026/New.csv)**: Raw survey data files.

### Notebooks (IPYNB)
1. **[merge.ipynb](file:///e:/Research/Covid%202026/submission/merge.ipynb)**: Handles the data cleaning, normalization, and merging logic.
2. **[eda.ipynb](file:///e:/Research/Covid%202026/submission/eda.ipynb)**: Exploratory Data Analysis, demographics, and prevalence mapping.
3. **[high_level_analysis.ipynb](file:///e:/Research/Covid%202026/submission/high_level_analysis.ipynb)**: Statistical inference, effect sizing, and K-means clustering.

### Reports
- **[final_report.md](file:///e:/Research/Covid%202026/submission/final_report.md)**: Full summary of findings and research novelties.
- **[q1_report.md](file:///e:/Research/Covid%202026/submission/q1_report.md)**: Technical report with statistical details.

---

## 🖼️ Visualizations

### 1. Missingness & Data Quality
![Missingness Overview](eda_outputs/figures/missingness_top25.png)

### 2. Prevalence of Online Purposes
![Purpose Prevalence](eda_outputs/figures/purpose_prevalence.png)

### 3. Correlation Heatmap
![Correlation Heatmap](eda_outputs/figures/keyvars_spearman_heatmap.png)

### 4. Psychological Well-Being (PWB) Distribution
![PWB Distribution](eda_outputs/figures/pwb_total_hist.png)

---

## 🛠️ Implementation Details
- **Normalization**: Standardized disparate survey scales into a unified format.
- **Statistical Rigor**: Permutation tests and FDR correction for robust signals.
- **ML Clustering**: K-means ($k=3$) after PCA reduction.

---
*Created as part of the Research: Covid 2026 project.*
