# Final Report: Post-COVID Digital Use and Well-Being (N=622)

## Executive summary
- Dataset contains 622 responses across 89 variables split across two recent survey periods (covid_era_2022_2025 and post_covid_2024).
- Strongest adjusted associations are between well-being and health effects (negative), and between online purpose breadth and health effects (positive).
- High online-purpose users report substantially higher health effects (delta +1.60; d=0.55) and slightly lower physical activity (d=-0.24).
- K-means clustering suggests three segments: low-usage, high multi-device/high-internet, and higher health-effects/low PWB.

## Research topic
How digital device and internet usage, online purposes, and health effects relate to psychological well-being across post-COVID survey periods.

PWB (Psychological Well-Being) reflects self-reported well-being across purpose, autonomy, relationships, and personal growth.

## Research gap
- Many COVID-era studies focus on early-pandemic behavior without tracking post-2023 usage patterns.
- Limited evidence links multi-purpose online behavior with health outcomes alongside PWB in a single, normalized dataset.
- Few analyses triangulate prevalence, period changes, significance testing, and unsupervised segmentation in one pass.

## Novelty
- Uses a normalized survey dataset spanning recent post-COVID periods with rich usage, purpose, gadget, health, and PWB measures.
- Combines EDA visuals with permutation-based inference and FDR control for robust significance screening.
- Adds light ML segmentation to profile behavior-and-health patterns without heavy model assumptions.

## Contributions
- Clean dataset summary with missingness, prevalence, and period-wise usage trends.
- Statistically tested associations and group differences with effect sizes and bootstrap CIs.
- Clustering-based segmentation to support persona-style insights for downstream research or policy.

## Dataset details
- Source file: `normalized_merged.csv`
- Rows/columns: 622 x 89
- Types: 52 float, 35 int, 2 object
- Survey periods:
  - covid_era_2022_2025: 323
  - post_covid_2024: 299
- Missingness highlights (highest proportions):
  - computer_internet_post_2023_num: 0.416
  - computer_post_2023_num: 0.413
  - phone_post_2023_num: 0.412
  - internet_post_2023_num: 0.410
  - age_num: 0.064

![Missingness overview](eda_outputs/figures/missingness_top25.png)
![Missingness by period](eda_outputs/figures/missingness_post_items_by_period.png)

## Demographic overview

![Gender distribution](eda_outputs/figures/gender_distribution.png)
![Age distribution](eda_outputs/figures/age_distribution.png)
![Education distribution](eda_outputs/figures/education_distribution.png)

## EDA highlights

### Prevalence snapshots
- Online purposes, gadgets, internet connection types, and health effects prevalence are summarized below.

![Online purposes prevalence](eda_outputs/figures/purpose_prevalence.png)
![Gadgets prevalence](eda_outputs/figures/gadget_prevalence.png)
![Internet types prevalence](eda_outputs/figures/internet_type_prevalence.png)
![Health effects prevalence](eda_outputs/figures/health_prevalence.png)

### Usage by period
- Period-wise mean usage shows how device and internet usage shift across survey periods.
_Usage-by-period figure not generated in the current EDA run._

### Change indicators
- Distribution of change indicators (phone pre-to-during COVID) across respondents.

![Change indicator 1](eda_outputs/figures/phone_chg_pre_to_during.png)

### Well-being distribution

![PWB total distribution](eda_outputs/figures/pwb_total_hist.png)

### Well-being and health patterns (correlation heatmap)

![Correlation heatmap](eda_outputs/figures/keyvars_spearman_heatmap.png)

Key correlations with FDR control:

| var_a | var_b | Spearman rho | p_fdr |
|---|---|---:|---:|
| pwb_total | health_effects_count | -0.319 | 0.0105 |
| pwb_total | physical_exercise_num | 0.250 | 0.0105 |
| health_effects_count | online_purposes_count | 0.202 | 0.0105 |
| physical_exercise_num | health_effects_count | -0.197 | 0.0105 |
| online_purposes_count | gadgets_count | 0.177 | 0.0105 |
| health_effects_count | gadgets_count | 0.119 | 0.0105 |
| physical_exercise_num | online_purposes_count | -0.108 | 0.0195 |

## Statistical tests

### Low vs high online purposes (top vs bottom quartiles)

| variable | delta (high-low) | p_fdr |
|---|---:|---:|
| health_effects_count | 1.602 | 0.0020 |
| physical_exercise_num | -0.111 | 0.0470 |
| pwb_total | -0.040 | 0.8263 |
| sleep_duration_num | -0.004 | 1.0000 |

### Effect sizes (Cohen d, 95% bootstrap CI)

| variable | d (high-low) | ci_low | ci_high |
|---|---:|---:|---:|
| health_effects_count | 0.547 | 0.340 | 0.745 |
| physical_exercise_num | -0.244 | -0.461 | -0.053 |
| pwb_total | -0.049 | -0.264 | 0.145 |
| sleep_duration_num | -0.009 | -0.226 | 0.196 |

Interpretation:
- High online-purpose users report materially higher health effects (moderate effect size).
- Physical activity is modestly lower among high online-purpose users.
- PWB and sleep differences are small and not statistically robust after FDR.

## ML segmentation (k-means + PCA)

Cluster sizes:
- cluster_0: 264
- cluster_1: 133
- cluster_2: 225

Cluster profiles (standardized centers):
- cluster_0: Lower usage across devices/internet, fewer online purposes and lower health effects.
- cluster_1: High internet/computer usage, higher gadgets and purposes; relatively neutral health effects.
- cluster_2: Higher health effects and lower PWB/exercise with moderate usage levels.

## Limitations
- Cross-sectional self-report data limits causal inference.
- Some post-2023 usage variables have high missingness (~41%).
- Clustering is exploratory and sensitive to feature selection and scaling.

## Q1-ready takeaways
- The data supports a clear association between breadth of online activity and reported health effects.
- Physical activity is inversely related to health effects and slightly lower in high online-purpose users.
- Segmentation suggests at least three behavioral profiles worth targeted follow-up in Q2.

## Why this matters now (management/policy lens)
The positive link between online purpose breadth and health effects is not just a statistical signal; it points to a risk channel. As people diversify online activities, reported health effects rise and physical activity falls slightly, which can translate into higher well-being strain at population scale. This creates a clear, actionable target for prevention and support programs during the post-COVID recovery window.

## Actionable next step
Design a focused follow-up for cluster_2 (higher health effects, lower PWB/exercise): a short qualitative study to identify stressors and a pilot intervention that pairs digital hygiene guidance with physical-activity prompts.
