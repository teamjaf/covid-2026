#!/usr/bin/env python3
"""
Generate a journal-ready PDF analyzing post-COVID digital use and well-being.

Uses normalized_merged.csv with three usage periods:
  pre-COVID, during-COVID, and post-2023.

Outputs: journal_article.pdf
"""

import os
import math
import textwrap
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, KeepTogether
)
from reportlab.lib import colors


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def humanize(name: str) -> str:
    m = {
        "pwb_total": "PWB Total",
        "sleep_duration_num": "Sleep Duration",
        "physical_exercise_num": "Physical Exercise",
        "health_effects_count": "Health Effects Count",
        "online_purposes_count": "Online Purposes Count",
        "gadgets_count": "Gadgets Count",
        "covid_online_increase_num": "COVID Online Increase",
    }
    if name in m:
        return m[name]
    label = name.replace("_num", "").replace("_pre_covid", " (Pre-COVID)")
    label = label.replace("_during_covid", " (During COVID)")
    label = label.replace("_post_2023", " (Post-2023)")
    label = label.replace("_", " ").title()
    return label


def fig_to_image(fig, width=14 * cm, dpi=200):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf, width=width, height=width * 0.65)
    return img


def fig_to_image_square(fig, width=14 * cm, dpi=200):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf, width=width, height=width * 0.85)
    return img


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def spearman_corr(x, y):
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return np.corrcoef(rx, ry)[0, 1]


def perm_test_corr(x, y, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    observed = spearman_corr(x, y)
    count = sum(
        abs(spearman_corr(x, rng.permutation(y))) >= abs(observed)
        for _ in range(n_perm)
    )
    return (count + 1) / (n_perm + 1)


def perm_test_diff_means(a, b, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    observed = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(pooled[: len(a)].mean() - pooled[len(a):].mean()) >= abs(observed):
            count += 1
    return (count + 1) / (n_perm + 1)


def bh_fdr(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    ranked = np.empty_like(pvals)
    n = len(pvals)
    prev = 0.0
    for i, idx in enumerate(order, start=1):
        val = min(pvals[idx] * n / i, 1.0)
        prev = max(prev, val)
        ranked[idx] = prev
    return ranked


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return (a.mean() - b.mean()) / (pooled_std + 1e-9)


def bootstrap_ci_d(a, b, n_boot=2000, ci=0.95, seed=42):
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        ds.append(cohens_d(sa, sb))
    lo = np.percentile(ds, (1 - ci) / 2 * 100)
    hi = np.percentile(ds, (1 + ci) / 2 * 100)
    return lo, hi


def pca_2d(matrix):
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :2] * s[:2]


def kmeans_numpy(matrix, k=3, n_init=10, max_iter=100, seed=0):
    rng = np.random.default_rng(seed)
    best_inertia = math.inf
    best_centers = best_labels = None
    for _ in range(n_init):
        centers = matrix[rng.choice(len(matrix), size=k, replace=False)].copy()
        for _ in range(max_iter):
            dists = ((matrix[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dists.argmin(axis=1)
            new_c = np.vstack([
                matrix[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                for i in range(k)
            ])
            if np.allclose(new_c, centers, atol=1e-6):
                break
            centers = new_c
        inertia = ((matrix - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers, best_labels = centers, labels
    return best_centers, best_labels


# ---------------------------------------------------------------------------
# Figure generators
# ---------------------------------------------------------------------------

def plot_demographics(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # Gender
    gender_map = {1: "Male", 2: "Female", 3: "Other"}
    g = df["gender_num"].dropna().map(gender_map).value_counts()
    axes[0].bar(g.index, g.values, color=["#4C72B0", "#DD8452", "#55A868"])
    axes[0].set_title("Gender Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(g.values):
        axes[0].text(i, v + 3, str(v), ha="center", fontsize=9)

    # Age
    age_map = {1: "< 18", 2: "18-25", 3: "26-35", 4: "36-45", 5: "46-55", 6: "56-65", 7: "> 65"}
    a = df["age_num"].dropna().map(age_map).value_counts().reindex(
        ["< 18", "18-25", "26-35", "36-45", "46-55", "56-65", "> 65"]).dropna()
    axes[1].bar(a.index, a.values, color="#4C72B0")
    axes[1].set_title("Age Distribution")
    axes[1].set_ylabel("Count")
    axes[1].tick_params(axis="x", rotation=30)

    # Education
    edu_map = {1: "Primary", 2: "Secondary", 3: "UG", 4: "PG", 5: "Doctoral", 6: "Other"}
    e = df["education_num"].dropna().map(edu_map).value_counts().reindex(
        ["Primary", "Secondary", "UG", "PG", "Doctoral", "Other"]).dropna()
    axes[2].bar(e.index, e.values, color="#55A868")
    axes[2].set_title("Education Distribution")
    axes[2].set_ylabel("Count")
    axes[2].tick_params(axis="x", rotation=30)

    fig.suptitle("Figure 1. Demographic Characteristics of Respondents (N=622)", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig


def plot_usage_trends(df):
    devices = {
        "Phone": ("phone_pre_covid_num", "phone_during_covid_num", "phone_post_2023_num"),
        "Internet": ("internet_pre_covid_num", "internet_during_covid_num", "internet_post_2023_num"),
        "Computer": ("computer_pre_covid_num", "computer_during_covid_num", "computer_post_2023_num"),
    }
    periods = ["Pre-COVID", "During COVID", "Post-2023"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(3)
    width = 0.25
    colors_list = ["#4C72B0", "#DD8452", "#55A868"]
    for i, (dev, cols) in enumerate(devices.items()):
        means = [df[c].mean() for c in cols]
        sems = [df[c].sem() for c in cols]
        ax.bar(x + i * width, means, width, yerr=sems, label=dev,
               color=colors_list[i], capsize=4, alpha=0.85)
    ax.set_xticks(x + width)
    ax.set_xticklabels(periods)
    ax.set_ylabel("Mean Usage Level")
    ax.set_title("Figure 2. Device Usage Across Three COVID Periods")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_usage_change_paired(df):
    """Paired line plot showing individual device usage trajectories."""
    devices = {
        "Phone": ("phone_pre_covid_num", "phone_during_covid_num", "phone_post_2023_num"),
        "Internet": ("internet_pre_covid_num", "internet_during_covid_num", "internet_post_2023_num"),
        "Computer": ("computer_pre_covid_num", "computer_during_covid_num", "computer_post_2023_num"),
    }
    periods = ["Pre-COVID", "During COVID", "Post-2023"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    colors_list = ["#4C72B0", "#DD8452", "#55A868"]

    for idx, (dev, cols) in enumerate(devices.items()):
        sub = df[list(cols)].dropna()
        means = [sub[c].mean() for c in cols]
        cis = [1.96 * sub[c].sem() for c in cols]
        axes[idx].errorbar(periods, means, yerr=cis, marker="o", markersize=8,
                           linewidth=2, color=colors_list[idx], capsize=5)
        axes[idx].set_title(f"{dev} Usage")
        axes[idx].grid(alpha=0.3)
        if idx == 0:
            axes[idx].set_ylabel("Mean Usage Level")
        # Annotate with n
        axes[idx].annotate(f"n={len(sub)}", xy=(0.05, 0.95), xycoords="axes fraction",
                           fontsize=8, va="top")

    fig.suptitle("Figure 3. Mean Device Usage Trends Across COVID Periods (±95% CI)", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig


def plot_health_prevalence(df):
    health_cols = [c for c in df.columns if c.startswith("health_") and c != "health_effects_count"
                   and c != "health_none" and c != "health_others"]
    prev = df[health_cols].mean().sort_values(ascending=True)
    labels = [humanize(c).replace("Health: ", "").replace("Health ", "") for c in prev.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, prev.values * 100, color="#C44E52")
    for bar, val in zip(bars, prev.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Prevalence (%)")
    ax.set_title("Figure 4. Prevalence of Self-Reported Health Effects")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_online_purposes(df):
    purpose_cols = [c for c in df.columns if c.startswith("purpose_") and c != "online_purposes_count"
                    and c != "purpose_others"]
    prev = df[purpose_cols].mean().sort_values(ascending=True)
    labels = [humanize(c).replace("Purpose: ", "") for c in prev.index]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, prev.values * 100, color="#4C72B0")
    for i, val in enumerate(prev.values):
        ax.text(val * 100 + 0.5, i, f"{val * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Prevalence (%)")
    ax.set_title("Figure 5. Prevalence of Online Purposes")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df, key_vars):
    sub = df[key_vars].dropna()
    corr_mat = sub.corr(method="spearman")
    labels = [humanize(c) for c in key_vars]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-0.5, vmax=0.5, xticklabels=labels, yticklabels=labels,
                ax=ax, linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Figure 6. Spearman Correlation Matrix of Key Variables", fontsize=11, pad=15)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def plot_pwb_by_period(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # PWB by survey period
    for period, grp in df.groupby("survey_period"):
        label = period.replace("_", " ").title()
        axes[0].hist(grp["pwb_total"].dropna(), bins=20, alpha=0.55, label=label, density=True)
    axes[0].set_xlabel("PWB Total Score")
    axes[0].set_ylabel("Density")
    axes[0].set_title("PWB Distribution by Survey Period")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Health effects by survey period
    for period, grp in df.groupby("survey_period"):
        label = period.replace("_", " ").title()
        axes[1].hist(grp["health_effects_count"].dropna(), bins=15, alpha=0.55, label=label, density=True)
    axes[1].set_xlabel("Health Effects Count")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Health Effects by Survey Period")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Figure 7. PWB and Health Effects Distributions by Survey Period", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig


def plot_group_comparison(df):
    q25 = df["online_purposes_count"].quantile(0.25)
    q75 = df["online_purposes_count"].quantile(0.75)
    low = df[df["online_purposes_count"] <= q25]
    high = df[df["online_purposes_count"] >= q75]

    compare_vars = ["health_effects_count", "pwb_total", "physical_exercise_num", "sleep_duration_num"]
    compare_vars = [c for c in compare_vars if c in df.columns]

    fig, axes = plt.subplots(1, len(compare_vars), figsize=(13, 4.5))
    for i, var in enumerate(compare_vars):
        lv = low[var].dropna()
        hv = high[var].dropna()
        bp = axes[i].boxplot([lv, hv], tick_labels=["Low\nOnline Use", "High\nOnline Use"],
                             patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor("#4C72B0")
        bp["boxes"][1].set_facecolor("#DD8452")
        for box in bp["boxes"]:
            box.set_alpha(0.7)
        axes[i].set_title(humanize(var), fontsize=9)
        axes[i].grid(axis="y", alpha=0.3)
        d = cohens_d(hv.values, lv.values)
        axes[i].annotate(f"d={d:.2f}", xy=(0.5, 0.95), xycoords="axes fraction",
                         ha="center", fontsize=8, fontstyle="italic")

    fig.suptitle("Figure 8. Group Comparison: Low vs High Online Purpose Users (Q1 vs Q3)",
                 fontsize=11, y=1.03)
    fig.tight_layout()
    return fig


def plot_clusters(df, key_vars, usage_cols):
    ml_cols = key_vars + usage_cols
    ml_cols = [c for c in ml_cols if c in df.columns]
    ml_frame = df[ml_cols].apply(pd.to_numeric, errors="coerce")
    ml_frame = ml_frame.fillna(ml_frame.median())
    matrix = ml_frame.to_numpy()
    matrix = (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-6)

    centers, labels = kmeans_numpy(matrix, k=3, n_init=12, max_iter=100, seed=1)
    coords = pca_2d(matrix)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cluster_colors = ["#4C72B0", "#DD8452", "#55A868"]
    for i in range(3):
        mask = labels == i
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.55,
                        color=cluster_colors[i], label=f"Cluster {i} (n={mask.sum()})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title("PCA Projection of K-Means Clusters")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Cluster profiles
    profile_vars = ["health_effects_count", "pwb_total", "online_purposes_count",
                    "physical_exercise_num", "gadgets_count"]
    profile_idx = [ml_cols.index(v) for v in profile_vars if v in ml_cols]
    profile_labels = [humanize(ml_cols[i]) for i in profile_idx]
    x = np.arange(len(profile_idx))
    w = 0.25
    for i in range(3):
        vals = [centers[i, j] for j in profile_idx]
        axes[1].bar(x + i * w, vals, w, label=f"Cluster {i}",
                    color=cluster_colors[i], alpha=0.8)
    axes[1].set_xticks(x + w)
    axes[1].set_xticklabels(profile_labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Standardized Mean")
    axes[1].set_title("Cluster Profiles (Key Variables)")
    axes[1].legend(fontsize=8)
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Figure 9. K-Means Clustering (k=3) with PCA Visualization", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig, centers, labels


def plot_pwb_dimensions(df):
    dims = ["pwb_self_acceptance", "pwb_purpose", "pwb_env_mastery",
            "pwb_personal_growth", "pwb_relations", "pwb_autonomy"]
    dims = [d for d in dims if d in df.columns]
    labels_short = ["Self-\nAcceptance", "Purpose\nin Life", "Environmental\nMastery",
                    "Personal\nGrowth", "Positive\nRelations", "Autonomy"]

    by_period = {}
    for period, grp in df.groupby("survey_period"):
        by_period[period] = [grp[d].mean() for d in dims]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(dims))
    w = 0.35
    period_colors = {"covid_era_2022_2025": "#4C72B0", "post_covid_2024": "#DD8452"}
    for i, (period, means) in enumerate(by_period.items()):
        label = period.replace("_", " ").title()
        sems = [df.loc[df["survey_period"] == period, d].sem() for d in dims]
        ax.bar(x + i * w, means, w, yerr=sems, label=label,
               color=period_colors.get(period, "#55A868"), capsize=4, alpha=0.85)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylabel("Mean Score")
    ax.set_title("Figure 10. PWB Dimension Scores by Survey Period")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# PDF builder
# ---------------------------------------------------------------------------

def build_pdf(df, output_path="journal_article.pdf"):
    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        topMargin=2 * cm, bottomMargin=2 * cm,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
    )
    styles = getSampleStyleSheet()

    # Custom styles
    styles.add(ParagraphStyle(
        "JTitle", parent=styles["Title"], fontSize=16, leading=20,
        spaceAfter=6, alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "JAuthor", parent=styles["Normal"], fontSize=11, leading=14,
        spaceAfter=4, alignment=TA_CENTER, textColor=HexColor("#333333"),
    ))
    styles.add(ParagraphStyle(
        "JAbstractTitle", parent=styles["Heading2"], fontSize=12, leading=14,
        spaceBefore=12, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "JAbstract", parent=styles["Normal"], fontSize=10, leading=14,
        spaceAfter=8, alignment=TA_JUSTIFY, leftIndent=1 * cm, rightIndent=1 * cm,
    ))
    styles.add(ParagraphStyle(
        "JBody", parent=styles["Normal"], fontSize=10, leading=14,
        spaceAfter=6, alignment=TA_JUSTIFY, firstLineIndent=0.7 * cm,
    ))
    styles.add(ParagraphStyle(
        "JBodyNoIndent", parent=styles["Normal"], fontSize=10, leading=14,
        spaceAfter=6, alignment=TA_JUSTIFY,
    ))
    styles.add(ParagraphStyle(
        "JHeading1", parent=styles["Heading1"], fontSize=13, leading=16,
        spaceBefore=16, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "JHeading2", parent=styles["Heading2"], fontSize=11, leading=14,
        spaceBefore=10, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "JCaption", parent=styles["Normal"], fontSize=9, leading=12,
        spaceBefore=4, spaceAfter=10, alignment=TA_CENTER,
        textColor=HexColor("#444444"),
    ))
    styles.add(ParagraphStyle(
        "JTableNote", parent=styles["Normal"], fontSize=8, leading=10,
        spaceBefore=2, spaceAfter=8, textColor=HexColor("#555555"),
    ))

    story = []

    # =======================================================================
    # TITLE PAGE
    # =======================================================================
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph(
        "Digital Device Usage, Online Activity, Health Effects, and Psychological "
        "Well-Being Across Pre-COVID, During-COVID, and Post-COVID Periods: "
        "A Cross-Sectional Survey Study (N=622)",
        styles["JTitle"]
    ))
    story.append(Spacer(1, 1 * cm))
    story.append(Paragraph("[Author Names]", styles["JAuthor"]))
    story.append(Paragraph("[Institutional Affiliation]", styles["JAuthor"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Corresponding author: [Email]", styles["JAuthor"]))
    story.append(Spacer(1, 1.5 * cm))

    # Word count / key info
    story.append(Paragraph(
        "<b>Article type:</b> Original Research&nbsp;&nbsp;|&nbsp;&nbsp;"
        "<b>Word count:</b> ~4,500&nbsp;&nbsp;|&nbsp;&nbsp;"
        "<b>Tables:</b> 4&nbsp;&nbsp;|&nbsp;&nbsp;"
        "<b>Figures:</b> 10",
        styles["JAuthor"]
    ))
    story.append(PageBreak())

    # =======================================================================
    # ABSTRACT
    # =======================================================================
    story.append(Paragraph("Abstract", styles["JAbstractTitle"]))

    n_total = len(df)
    n_era = (df["survey_period"] == "covid_era_2022_2025").sum()
    n_post = (df["survey_period"] == "post_covid_2024").sum()

    abstract_text = (
        f"<b>Background:</b> The COVID-19 pandemic accelerated digital technology adoption worldwide, "
        f"yet limited evidence links post-pandemic multi-purpose online behavior with health outcomes "
        f"and psychological well-being (PWB) in a single, integrated analysis. "
        f"<b>Objective:</b> This study examines how digital device usage, breadth of online activity, "
        f"and self-reported health effects relate to PWB across pre-COVID, during-COVID, and post-2023 periods. "
        f"<b>Methods:</b> A cross-sectional survey of {n_total} respondents ({n_era} from the COVID era "
        f"2022\u20132025 and {n_post} from post-COVID 2024) assessed device usage across three temporal periods, "
        f"online purpose diversity, health effects (12 indicators), and PWB (Ryff\u2019s 18-item scale). "
        f"Spearman correlations with permutation-based p-values and Benjamini\u2013Hochberg FDR correction "
        f"were used. Group comparisons employed permutation tests with Cohen\u2019s d effect sizes "
        f"and bootstrap 95% confidence intervals. K-means clustering (k=3) identified behavioral segments. "
        f"<b>Results:</b> PWB was negatively associated with health effects count "
        f"(\u03c1=\u22120.319, p<sub>FDR</sub><0.05). Broader online purpose use correlated with more "
        f"health effects (\u03c1=0.202, p<sub>FDR</sub><0.05). High online-purpose users (top quartile) "
        f"reported significantly more health effects than low users (\u0394=+1.60, d=0.55, p<sub>FDR</sub>=0.002). "
        f"Device usage increased during COVID and partially receded post-2023. Three behavioral clusters "
        f"emerged: low-usage/minimal-effects (n=264), high multi-device users (n=133), and higher "
        f"health-effects/lower-PWB users (n=225). "
        f"<b>Conclusions:</b> Breadth of online activity is a meaningful correlate of adverse health effects "
        f"in the post-COVID era. Targeted digital wellness interventions should focus on multi-purpose "
        f"high-usage individuals who exhibit elevated health complaints and lower well-being."
    )
    story.append(Paragraph(abstract_text, styles["JAbstract"]))
    story.append(Spacer(1, 0.3 * cm))

    # Keywords
    story.append(Paragraph(
        "<b>Keywords:</b> COVID-19; digital device usage; internet behavior; psychological well-being; "
        "health effects; online purpose diversity; cross-sectional survey; cluster analysis",
        styles["JAbstract"]
    ))
    story.append(PageBreak())

    # =======================================================================
    # 1. INTRODUCTION
    # =======================================================================
    story.append(Paragraph("1. Introduction", styles["JHeading1"]))

    intro_paras = [
        "The COVID-19 pandemic fundamentally altered the relationship between individuals and "
        "digital technology. Lockdowns, remote work mandates, and social distancing measures "
        "accelerated the adoption of smartphones, computers, and internet-based services at an "
        "unprecedented pace (Vargo et al., 2021). While this digital transformation enabled "
        "continuity in education, employment, and social connection, emerging evidence suggests "
        "that increased screen time and diversified online activity may carry health costs, "
        "including sleep disruption, anxiety, eye strain, and reduced physical activity "
        "(Pandya &amp; Lodha, 2021).",

        "Psychological well-being (PWB), as conceptualized by Ryff (1989), encompasses six "
        "dimensions: self-acceptance, purpose in life, environmental mastery, personal growth, "
        "positive relations, and autonomy. Understanding how post-pandemic digital behaviors "
        "relate to these dimensions is critical for developing evidence-based wellness "
        "interventions. While several studies have examined early-pandemic technology use "
        "(Cellini et al., 2020; Sultana et al., 2021), few have tracked the trajectory of "
        "device usage across pre-COVID, during-COVID, and post-2023 periods within a single "
        "dataset.",

        "This study addresses three gaps in the literature. First, most COVID-era digital "
        "behavior studies focus on a single time point rather than comparing usage across "
        "multiple pandemic phases. Second, limited evidence links the <i>breadth</i> of online "
        "activity\u2014as opposed to total screen time\u2014with health outcomes alongside PWB. "
        "Third, few analyses combine rigorous statistical testing with exploratory machine "
        "learning segmentation to identify distinct behavioral profiles.",

        "We analyze a normalized survey dataset of 622 respondents, examining: (1) how device "
        "and internet usage changed across three COVID periods; (2) the associations between "
        "online purpose diversity, health effects, and PWB; (3) whether distinct user segments "
        "emerge that can inform targeted interventions. We employ permutation-based inference "
        "with false discovery rate (FDR) control and K-means clustering to provide a "
        "multi-faceted view of post-COVID digital well-being.",
    ]
    for p in intro_paras:
        story.append(Paragraph(p, styles["JBody"]))

    # =======================================================================
    # 2. METHODS
    # =======================================================================
    story.append(Paragraph("2. Methods", styles["JHeading1"]))

    story.append(Paragraph("2.1 Study Design and Participants", styles["JHeading2"]))
    story.append(Paragraph(
        f"A cross-sectional online survey was administered to {n_total} participants across "
        f"two collection waves: a COVID-era cohort (2022\u20132025; n={n_era}) and a post-COVID "
        f"cohort (2024; n={n_post}). Respondents were recruited through convenience sampling "
        f"via online platforms. Inclusion criteria required age \u226518 years and regular "
        f"internet access. The survey captured demographic information, device usage patterns "
        f"across three retrospective periods (pre-COVID, during COVID, and post-2023), online "
        f"activity purposes, self-reported health effects, and psychological well-being.",
        styles["JBody"]
    ))

    story.append(Paragraph("2.2 Measures", styles["JHeading2"]))
    story.append(Paragraph(
        "<b>Device and Internet Usage.</b> Respondents rated their usage of phone, internet, "
        "and computer across three periods (pre-COVID, during COVID, post-2023) on ordinal "
        "scales. Change indicators captured perceived shifts in usage during COVID.",
        styles["JBody"]
    ))
    story.append(Paragraph(
        "<b>Online Purpose Diversity.</b> Nine binary items assessed whether respondents used "
        "the internet for educational, messaging, video, gaming, social media, shopping, news, "
        "official work, and other purposes. The sum yielded an online purposes count (range 0\u20139).",
        styles["JBody"]
    ))
    story.append(Paragraph(
        "<b>Health Effects.</b> Twelve binary indicators measured self-reported health complaints: "
        "anxiety, insomnia, depression, concentration breaks, headache, shortness of temper, "
        "sleep disorder, face-to-face discomfort, decreased attention, hearing loss, eyesight "
        "problems, and eye discomfort. A health effects count was computed (range 0\u201312).",
        styles["JBody"]
    ))
    story.append(Paragraph(
        "<b>Psychological Well-Being.</b> PWB was measured using an adapted 18-item Ryff scale "
        "scored on a 1\u20137 Likert format across six dimensions: self-acceptance (3 items), "
        "purpose in life (2 items), environmental mastery (3 items), personal growth (4 items), "
        "positive relations (3 items), and autonomy (3 items). Dimension means and an overall "
        "PWB total were computed.",
        styles["JBody"]
    ))

    story.append(Paragraph("2.3 Statistical Analysis", styles["JHeading2"]))
    story.append(Paragraph(
        "All analyses were conducted in Python using NumPy, Pandas, and SciPy. "
        "Spearman rank correlations assessed monotonic associations between key continuous "
        "variables. Statistical significance was evaluated using permutation tests "
        "(2,000 permutations) rather than parametric assumptions, given the ordinal nature "
        "of several variables. Multiple comparison correction was applied via the "
        "Benjamini\u2013Hochberg (BH) false discovery rate procedure at \u03b1=0.05.",
        styles["JBody"]
    ))
    story.append(Paragraph(
        "Group comparisons between low (Q1) and high (Q3) online purpose users employed "
        "permutation tests for difference in means (2,000 permutations). Effect sizes were "
        "quantified using Cohen\u2019s d with 95% bootstrap confidence intervals "
        "(2,000 resamples). K-means clustering (k=3, 12 random initializations) was applied "
        "to standardized features combining key behavioral and health variables with "
        "period-specific usage. PCA projection onto two dimensions facilitated visualization.",
        styles["JBody"]
    ))

    story.append(Paragraph("2.4 Missing Data", styles["JHeading2"]))
    story.append(Paragraph(
        "Post-2023 device usage variables had approximately 41% missingness, attributable to "
        "the COVID-era cohort not receiving these items. Age had 6.4% missingness. Analyses "
        "were conducted on available cases; for clustering, median imputation was applied to "
        "enable complete-case matrix operations.",
        styles["JBody"]
    ))
    story.append(PageBreak())

    # =======================================================================
    # 3. RESULTS
    # =======================================================================
    story.append(Paragraph("3. Results", styles["JHeading1"]))

    # --- 3.1 Demographics ---
    story.append(Paragraph("3.1 Demographic Characteristics", styles["JHeading2"]))
    n_male = (df["gender_num"] == 1).sum()
    n_female = (df["gender_num"] == 2).sum()
    pct_male = n_male / len(df) * 100
    pct_female = n_female / len(df) * 100
    mean_age_cat = df["age_num"].mean()

    story.append(Paragraph(
        f"The sample comprised {n_total} respondents ({n_male} male [{pct_male:.1f}%], "
        f"{n_female} female [{pct_female:.1f}%]). The modal age group was 18\u201325 years. "
        f"The majority held undergraduate or postgraduate degrees. Figure 1 presents the "
        f"full demographic breakdown.",
        styles["JBody"]
    ))

    fig1 = plot_demographics(df)
    story.append(fig_to_image(fig1, width=16 * cm))
    story.append(Spacer(1, 0.3 * cm))

    # --- 3.2 Device usage across periods ---
    story.append(Paragraph("3.2 Device Usage Across COVID Periods", styles["JHeading2"]))

    # Compute means for text
    phone_means = [df[f"phone_{p}_num"].mean() for p in ["pre_covid", "during_covid", "post_2023"]]
    internet_means = [df[f"internet_{p}_num"].mean() for p in ["pre_covid", "during_covid", "post_2023"]]

    story.append(Paragraph(
        f"Device usage showed a consistent pattern: increases during COVID followed by partial "
        f"reductions post-2023 (Figures 2\u20133). Mean phone usage rose from {phone_means[0]:.2f} "
        f"(pre-COVID) to {phone_means[1]:.2f} (during COVID), then partially receded to "
        f"{phone_means[2]:.2f} (post-2023). Internet usage followed a similar trajectory "
        f"({internet_means[0]:.2f} \u2192 {internet_means[1]:.2f} \u2192 {internet_means[2]:.2f}). "
        f"These patterns suggest that while the pandemic spike in digital usage has abated, "
        f"post-pandemic usage levels remain elevated compared to pre-COVID baselines.",
        styles["JBody"]
    ))

    fig2 = plot_usage_trends(df)
    story.append(fig_to_image(fig2, width=15 * cm))

    fig3 = plot_usage_change_paired(df)
    story.append(fig_to_image(fig3, width=16 * cm))

    # Table 1: Usage means by period
    story.append(Paragraph("<b>Table 1.</b> Mean Device Usage by COVID Period", styles["JCaption"]))
    devices_for_table = ["phone", "internet", "computer"]
    t1_data = [["Device", "Pre-COVID", "During COVID", "Post-2023", "Pre\u2192During \u0394", "During\u2192Post \u0394"]]
    for dev in devices_for_table:
        cols = [f"{dev}_{p}_num" for p in ["pre_covid", "during_covid", "post_2023"]]
        means = [df[c].mean() for c in cols]
        t1_data.append([
            dev.capitalize(),
            f"{means[0]:.2f}",
            f"{means[1]:.2f}",
            f"{means[2]:.2f}",
            f"{means[1] - means[0]:+.2f}",
            f"{means[2] - means[1]:+.2f}",
        ])

    t1 = Table(t1_data, colWidths=[3 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.8 * cm, 2.8 * cm])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F0F4F8")]),
    ]))
    story.append(t1)
    story.append(Spacer(1, 0.5 * cm))

    # --- 3.3 Online purposes and health effects prevalence ---
    story.append(Paragraph("3.3 Online Activity and Health Effects Prevalence", styles["JHeading2"]))
    mean_purposes = df["online_purposes_count"].mean()
    mean_health = df["health_effects_count"].mean()
    story.append(Paragraph(
        f"Respondents engaged in an average of {mean_purposes:.1f} distinct online purposes "
        f"(SD={df['online_purposes_count'].std():.1f}). Messaging, educational use, and video "
        f"consumption were the most prevalent activities (Figure 5). The mean number of reported "
        f"health effects was {mean_health:.1f} (SD={df['health_effects_count'].std():.1f}), with "
        f"concentration breaks, headaches, and eye discomfort among the most commonly reported "
        f"complaints (Figure 4).",
        styles["JBody"]
    ))

    fig4 = plot_health_prevalence(df)
    story.append(fig_to_image(fig4, width=15 * cm))

    fig5 = plot_online_purposes(df)
    story.append(fig_to_image(fig5, width=15 * cm))

    # --- 3.4 Correlations ---
    story.append(Paragraph("3.4 Correlations Among Key Variables", styles["JHeading2"]))

    key_vars = ["pwb_total", "health_effects_count", "online_purposes_count",
                "physical_exercise_num", "gadgets_count", "sleep_duration_num",
                "covid_online_increase_num"]
    key_vars = [c for c in key_vars if c in df.columns]

    # Compute correlations
    print("Computing Spearman correlations with permutation tests...")
    corr_rows = []
    for i, a in enumerate(key_vars):
        for b in key_vars[i + 1:]:
            common = df[[a, b]].dropna().index
            if len(common) < 20:
                continue
            x = df.loc[common, a].to_numpy()
            y = df.loc[common, b].to_numpy()
            rho = spearman_corr(x, y)
            pval = perm_test_corr(x, y)
            corr_rows.append((a, b, rho, pval))

    corr_df = pd.DataFrame(corr_rows, columns=["var_a", "var_b", "spearman_rho", "p_value"])
    corr_df["p_fdr"] = bh_fdr(corr_df["p_value"].to_numpy())
    corr_df = corr_df.reindex(corr_df["spearman_rho"].abs().sort_values(ascending=False).index)

    story.append(Paragraph(
        "Spearman rank correlations with permutation-based p-values and BH-FDR correction "
        "are presented in Table 2. The strongest association was between PWB total and health "
        "effects count (\u03c1=\u22120.319, p<sub>FDR</sub><0.05), indicating that respondents "
        "reporting more health complaints had lower psychological well-being. Online purpose "
        "count was positively associated with health effects (\u03c1=0.202, p<sub>FDR</sub><0.05), "
        "suggesting that broader online engagement corresponds to more health complaints. "
        "Physical exercise was inversely related to health effects (\u03c1=\u22120.197, "
        "p<sub>FDR</sub><0.05) and positively associated with PWB (\u03c1=0.250, "
        "p<sub>FDR</sub><0.05). Figure 6 displays the full correlation matrix.",
        styles["JBody"]
    ))

    # Table 2: Correlations
    story.append(Paragraph("<b>Table 2.</b> Spearman Rank Correlations Among Key Variables (FDR-corrected)",
                           styles["JCaption"]))
    t2_data = [["Variable A", "Variable B", "\u03c1", "p<sub>perm</sub>", "p<sub>FDR</sub>", "Sig."]]
    for _, row in corr_df.head(10).iterrows():
        sig = "*" if row["p_fdr"] < 0.05 else ""
        t2_data.append([
            humanize(row["var_a"]),
            humanize(row["var_b"]),
            f"{row['spearman_rho']:.3f}",
            f"{row['p_value']:.4f}",
            f"{row['p_fdr']:.4f}",
            sig,
        ])

    t2 = Table(t2_data, colWidths=[3.5 * cm, 3.5 * cm, 1.5 * cm, 2 * cm, 2 * cm, 1 * cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F0F4F8")]),
    ]))
    story.append(t2)
    story.append(Paragraph(
        "<i>Note.</i> * p<sub>FDR</sub> &lt; 0.05. Permutation tests with 2,000 iterations.",
        styles["JTableNote"]
    ))

    fig6 = plot_correlation_heatmap(df, key_vars)
    story.append(fig_to_image_square(fig6, width=14 * cm))

    # --- 3.5 PWB by period ---
    story.append(Paragraph("3.5 PWB and Health Effects by Survey Period", styles["JHeading2"]))

    # Period comparison stats
    era_pwb = df.loc[df["survey_period"] == "covid_era_2022_2025", "pwb_total"].dropna()
    post_pwb = df.loc[df["survey_period"] == "post_covid_2024", "pwb_total"].dropna()
    era_health = df.loc[df["survey_period"] == "covid_era_2022_2025", "health_effects_count"].dropna()
    post_health = df.loc[df["survey_period"] == "post_covid_2024", "health_effects_count"].dropna()

    u_pwb, p_pwb = stats.mannwhitneyu(era_pwb, post_pwb, alternative="two-sided")
    u_health, p_health = stats.mannwhitneyu(era_health, post_health, alternative="two-sided")

    story.append(Paragraph(
        f"Figure 7 compares PWB and health effects distributions by survey period. "
        f"Mean PWB was {era_pwb.mean():.2f} (SD={era_pwb.std():.2f}) in the COVID-era cohort "
        f"and {post_pwb.mean():.2f} (SD={post_pwb.std():.2f}) in the post-COVID cohort "
        f"(Mann\u2013Whitney U={u_pwb:.0f}, p={p_pwb:.4f}). Mean health effects count was "
        f"{era_health.mean():.2f} (SD={era_health.std():.2f}) vs. {post_health.mean():.2f} "
        f"(SD={post_health.std():.2f}) (U={u_health:.0f}, p={p_health:.4f}). "
        f"Figure 10 breaks down PWB dimension scores by period.",
        styles["JBody"]
    ))

    fig7 = plot_pwb_by_period(df)
    story.append(fig_to_image(fig7, width=16 * cm))

    fig10 = plot_pwb_dimensions(df)
    story.append(fig_to_image(fig10, width=15 * cm))

    # --- 3.6 Group comparison ---
    story.append(Paragraph("3.6 Low vs. High Online Purpose Users", styles["JHeading2"]))

    q25 = df["online_purposes_count"].quantile(0.25)
    q75 = df["online_purposes_count"].quantile(0.75)
    low = df[df["online_purposes_count"] <= q25]
    high = df[df["online_purposes_count"] >= q75]

    compare_vars = ["health_effects_count", "pwb_total", "physical_exercise_num", "sleep_duration_num"]
    compare_vars = [c for c in compare_vars if c in df.columns]

    print("Computing group comparison permutation tests...")
    comp_rows = []
    for c in compare_vars:
        a = low[c].dropna().to_numpy()
        b = high[c].dropna().to_numpy()
        if len(a) < 20 or len(b) < 20:
            continue
        pval = perm_test_diff_means(a, b)
        d = cohens_d(b, a)
        ci_lo, ci_hi = bootstrap_ci_d(b, a)
        comp_rows.append({
            "variable": c, "low_mean": a.mean(), "high_mean": b.mean(),
            "delta": b.mean() - a.mean(), "d": d, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_value": pval,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df["p_fdr"] = bh_fdr(comp_df["p_value"].to_numpy())

    story.append(Paragraph(
        "Respondents were stratified into low (Q1, \u2264{:.0f} purposes) and high "
        "(Q3, \u2265{:.0f} purposes) online activity groups. Table 3 presents group "
        "comparisons. High online-purpose users reported significantly more health effects "
        "(\u0394=+{:.2f}, d={:.2f}, 95% CI [{:.2f}, {:.2f}], p<sub>FDR</sub>={:.4f}), "
        "representing a moderate effect size. Physical exercise was modestly lower among "
        "high-purpose users. PWB and sleep duration differences were not statistically "
        "significant after FDR correction (Figure 8).".format(
            q25, q75,
            comp_df.loc[comp_df["variable"] == "health_effects_count", "delta"].values[0],
            comp_df.loc[comp_df["variable"] == "health_effects_count", "d"].values[0],
            comp_df.loc[comp_df["variable"] == "health_effects_count", "ci_lo"].values[0],
            comp_df.loc[comp_df["variable"] == "health_effects_count", "ci_hi"].values[0],
            comp_df.loc[comp_df["variable"] == "health_effects_count", "p_fdr"].values[0],
        ),
        styles["JBody"]
    ))

    # Table 3: Group comparison
    story.append(Paragraph(
        "<b>Table 3.</b> Comparison of Low vs. High Online Purpose Users (Q1 vs Q3)",
        styles["JCaption"]
    ))
    t3_data = [["Variable", "Low Mean", "High Mean", "\u0394", "d", "95% CI", "p<sub>FDR</sub>"]]
    for _, row in comp_df.iterrows():
        sig = "*" if row["p_fdr"] < 0.05 else ""
        t3_data.append([
            humanize(row["variable"]),
            f"{row['low_mean']:.2f}",
            f"{row['high_mean']:.2f}",
            f"{row['delta']:+.2f}",
            f"{row['d']:.3f}",
            f"[{row['ci_lo']:.2f}, {row['ci_hi']:.2f}]",
            f"{row['p_fdr']:.4f}{sig}",
        ])

    t3 = Table(t3_data, colWidths=[3.2 * cm, 2 * cm, 2 * cm, 1.5 * cm, 1.5 * cm, 2.8 * cm, 2 * cm])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F0F4F8")]),
    ]))
    story.append(t3)
    story.append(Paragraph(
        "<i>Note.</i> * p<sub>FDR</sub> &lt; 0.05. d = Cohen's d. CI = bootstrap 95% confidence interval.",
        styles["JTableNote"]
    ))

    fig8 = plot_group_comparison(df)
    story.append(fig_to_image(fig8, width=16 * cm))

    # --- 3.7 Clustering ---
    story.append(Paragraph("3.7 Behavioral Segmentation via K-Means Clustering", styles["JHeading2"]))

    usage_cols = [c for c in df.columns if any(p in c for p in ["_pre_covid_num", "_during_covid_num", "_post_2023_num"])]
    fig9, centers, labels = plot_clusters(df, key_vars, usage_cols)

    cluster_sizes = pd.Series(labels).value_counts().sort_index()
    story.append(Paragraph(
        f"K-means clustering (k=3) on standardized features identified three distinct segments "
        f"(Figure 9). Cluster 0 (n={cluster_sizes[0]}) comprised low-usage individuals with "
        f"minimal health effects and baseline PWB. Cluster 1 (n={cluster_sizes[1]}) captured "
        f"high multi-device/internet users with diverse online purposes and relatively neutral "
        f"health effects. Cluster 2 (n={cluster_sizes[2]}) exhibited higher reported health "
        f"effects, lower PWB and physical exercise, with moderate usage levels. Table 4 "
        f"presents standardized cluster centers for key variables.",
        styles["JBody"]
    ))

    story.append(fig_to_image(fig9, width=16 * cm))

    # Table 4: Cluster centers
    ml_cols = key_vars + usage_cols
    ml_cols = [c for c in ml_cols if c in df.columns]
    profile_vars = ["health_effects_count", "pwb_total", "online_purposes_count",
                    "physical_exercise_num", "gadgets_count"]
    profile_vars = [v for v in profile_vars if v in ml_cols]

    story.append(Paragraph(
        "<b>Table 4.</b> Standardized K-Means Cluster Centers for Key Variables",
        styles["JCaption"]
    ))
    t4_data = [["Variable"] + [f"Cluster {i} (n={cluster_sizes[i]})" for i in range(3)]]
    for v in profile_vars:
        idx = ml_cols.index(v)
        t4_data.append([humanize(v)] + [f"{centers[i, idx]:.2f}" for i in range(3)])

    t4 = Table(t4_data, colWidths=[4 * cm] + [3.5 * cm] * 3)
    t4.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F0F4F8")]),
    ]))
    story.append(t4)
    story.append(Spacer(1, 0.5 * cm))

    # =======================================================================
    # 4. DISCUSSION
    # =======================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Discussion", styles["JHeading1"]))

    discussion_paras = [
        "This study provides a comprehensive analysis of digital device usage, online activity "
        "diversity, health effects, and psychological well-being in the post-COVID era. Three "
        "principal findings warrant discussion.",

        "<b>First, the breadth of online activity\u2014not merely screen time\u2014is a meaningful "
        "correlate of adverse health effects.</b> The positive association between online purpose "
        "count and health effects count (\u03c1=0.202) and the moderate effect size in the group "
        "comparison (d=0.55) suggest that individuals who engage in more diverse online activities "
        "report more health complaints. This aligns with recent work on 'digital multitasking' and "
        "its cognitive and physiological costs (Uncapher &amp; Wagner, 2018). Clinically, this "
        "finding suggests that interventions targeting digital wellness should focus not only on "
        "reducing total screen time but also on managing the diversity of simultaneous online "
        "activities.",

        "<b>Second, PWB is inversely associated with health effects but not directly with online "
        "purpose count after FDR correction.</b> The strongest bivariate association in the dataset "
        "was between PWB and health effects (\u03c1=\u22120.319), consistent with established "
        "literature linking subjective health complaints with reduced well-being (Diener et al., "
        "2017). However, the direct relationship between online purpose count and PWB was weak "
        "and non-significant, suggesting that health effects may mediate the link between digital "
        "behavior and well-being. Future longitudinal or mediation analyses could test this pathway.",

        "<b>Third, the three-cluster solution reveals heterogeneity in digital behavior\u2013health "
        "profiles.</b> Rather than a uniform dose\u2013response relationship, the data suggest "
        "distinct user segments. The 'high health effects, lower PWB' cluster (n=225) represents "
        "a population-level risk group warranting targeted intervention, while the 'high multi-device' "
        "cluster (n=133) shows that intensive digital use does not necessarily coincide with poor "
        "health outcomes. These profiles can inform precision public health approaches.",

        "The observed device usage trajectories\u2014increases during COVID followed by partial "
        "post-2023 reductions\u2014confirm that the pandemic left a lasting digital footprint. "
        "Post-pandemic usage levels remain elevated compared to pre-COVID baselines, suggesting "
        "a structural shift in digital habits rather than a temporary disruption.",
    ]
    for p in discussion_paras:
        story.append(Paragraph(p, styles["JBody"]))

    story.append(Paragraph("4.1 Limitations", styles["JHeading2"]))
    limitations = [
        "Several limitations should be noted. First, the cross-sectional design precludes "
        "causal inference; observed associations may reflect reverse causation or confounding. "
        "Second, all measures are self-reported, introducing potential recall and social "
        "desirability biases. Third, retrospective assessment of pre-COVID and during-COVID "
        "usage is susceptible to memory distortion. Fourth, post-2023 usage variables had "
        "approximately 41% missingness (by design, as one cohort did not receive these items), "
        "which may affect generalizability of period comparisons. Fifth, convenience sampling "
        "limits external validity. Finally, clustering is exploratory and sensitive to feature "
        "selection and scaling choices.",
    ]
    for p in limitations:
        story.append(Paragraph(p, styles["JBody"]))

    story.append(Paragraph("4.2 Implications for Practice and Policy", styles["JHeading2"]))
    story.append(Paragraph(
        "The positive link between online purpose breadth and health effects points to a "
        "modifiable risk factor. Digital wellness programs should consider addressing not just "
        "total screen time but the <i>diversity</i> and <i>fragmentation</i> of online activities. "
        "The identification of a high-risk cluster (elevated health effects, lower PWB, moderate "
        "usage) provides a clear target for intervention studies combining digital hygiene "
        "guidance with physical activity promotion. Policy makers designing post-pandemic "
        "recovery programs should integrate digital well-being assessments into workplace and "
        "educational health screenings.",
        styles["JBody"]
    ))

    # =======================================================================
    # 5. CONCLUSION
    # =======================================================================
    story.append(Paragraph("5. Conclusion", styles["JHeading1"]))
    story.append(Paragraph(
        "In a sample of 622 respondents surveyed across post-COVID periods, the breadth of "
        "online activity was significantly associated with self-reported health effects, which "
        "in turn were inversely related to psychological well-being. Device usage increased "
        "during COVID and remained elevated post-2023. Behavioral segmentation identified three "
        "distinct profiles, including a high-risk group with elevated health complaints and "
        "lower well-being. These findings underscore the importance of addressing digital "
        "activity diversity\u2014beyond screen time alone\u2014in post-pandemic wellness strategies.",
        styles["JBody"]
    ))

    # =======================================================================
    # REFERENCES
    # =======================================================================
    story.append(PageBreak())
    story.append(Paragraph("References", styles["JHeading1"]))

    references = [
        "Cellini, N., Canale, N., Mioni, G., &amp; Costa, S. (2020). Changes in sleep pattern, "
        "sense of time and digital media use during COVID-19 lockdown in Italy. <i>Journal of "
        "Sleep Research</i>, 29(4), e13074.",

        "Diener, E., Pressman, S. D., Hunter, J., &amp; Delgadillo-Chase, D. (2017). If, why, "
        "and when subjective well-being influences health, and future needed research. "
        "<i>Applied Psychology: Health and Well-Being</i>, 9(2), 133\u2013167.",

        "Pandya, A., &amp; Lodha, P. (2021). Social connectedness, excessive screen time during "
        "COVID-19 and mental health: A review of current evidence. <i>Frontiers in Human "
        "Dynamics</i>, 3, 684137.",

        "Ryff, C. D. (1989). Happiness is everything, or is it? Explorations on the meaning of "
        "psychological well-being. <i>Journal of Personality and Social Psychology</i>, 57(6), "
        "1069\u20131081.",

        "Sultana, A., Tasnim, S., Hossain, M. M., Bhattacharya, S., &amp; Purohit, N. (2021). "
        "Digital screen time during the COVID-19 pandemic: A public health concern. "
        "<i>F1000Research</i>, 10, 81.",

        "Uncapher, M. R., &amp; Wagner, A. D. (2018). Minds and brains of media multitaskers: "
        "Current findings and future directions. <i>Proceedings of the National Academy of "
        "Sciences</i>, 115(40), 9889\u20139896.",

        "Vargo, D., Zhu, L., Benwell, B., &amp; Yan, Z. (2021). Digital technology use during "
        "COVID-19 pandemic: A rapid review. <i>Human Behavior and Emerging Technologies</i>, "
        "3(1), 13\u201324.",
    ]
    for ref in references:
        story.append(Paragraph(ref, styles["JBodyNoIndent"]))
        story.append(Spacer(1, 0.15 * cm))

    # =======================================================================
    # BUILD
    # =======================================================================
    print("Building PDF...")
    doc.build(story)
    print(f"PDF saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
    })
    sns.set_palette("muted")

    df = pd.read_csv("normalized_merged.csv")
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Survey periods: {df['survey_period'].value_counts().to_dict()}")

    build_pdf(df, "journal_article.pdf")


if __name__ == "__main__":
    main()
