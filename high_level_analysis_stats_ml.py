import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def set_plot_style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


LABEL_MAP = {
    "pwb_total": "PWB total",
    "sleep_duration_num": "Sleep duration",
    "physical_exercise_num": "Physical exercise",
    "health_effects_count": "Health effects count",
    "online_purposes_count": "Online purposes count",
    "gadgets_count": "Gadgets count",
    "covid_online_increase_num": "COVID online increase",
}


def humanize_col(name: str) -> str:
    if name in LABEL_MAP:
        return LABEL_MAP[name]
    label = name
    label = label.replace("_num", "")
    label = label.replace("_cat4", "")
    label = label.replace("_pre_covid", " pre-COVID")
    label = label.replace("_during_covid", " during COVID")
    label = label.replace("_post_2023", " post-2023")
    label = label.replace("_chg", " change")
    if label.startswith("purpose_"):
        label = "Purpose: " + label.replace("purpose_", "")
    if label.startswith("gadget_"):
        label = "Gadget: " + label.replace("gadget_", "")
    if label.startswith("internet_"):
        label = "Internet: " + label.replace("internet_", "")
    if label.startswith("health_"):
        label = "Health: " + label.replace("health_", "")
    label = label.replace("_", " ")
    return label.title()


def rankdata(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy()


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x)
    ry = rankdata(y)
    return np.corrcoef(rx, ry)[0, 1]


def perm_test_corr(x: np.ndarray, y: np.ndarray, n_perm: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    observed = spearman_corr(x, y)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(y)
        if abs(spearman_corr(x, perm)) >= abs(observed):
            count += 1
    return (count + 1) / (n_perm + 1)


def perm_test_diff_means(
    a: np.ndarray, b: np.ndarray, n_perm: int = 2000, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    observed = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        perm_a = pooled[: len(a)]
        perm_b = pooled[len(a) :]
        if abs(perm_a.mean() - perm_b.mean()) >= abs(observed):
            count += 1
    return (count + 1) / (n_perm + 1)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    order = np.argsort(pvals)
    ranked = np.empty_like(pvals)
    n = len(pvals)
    prev = 0.0
    for i, idx in enumerate(order, start=1):
        val = pvals[idx] * n / i
        val = min(val, 1.0)
        prev = max(prev, val)
        ranked[idx] = prev
    return ranked


def pca_2d(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :2] * s[:2]


def kmeans_numpy(
    matrix: np.ndarray,
    k: int = 3,
    n_init: int = 10,
    max_iter: int = 100,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    best_inertia = math.inf
    best_centers = None
    best_labels = None
    for _ in range(n_init):
        indices = rng.choice(len(matrix), size=k, replace=False)
        centers = matrix[indices].copy()
        for _ in range(max_iter):
            distances = ((matrix[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = distances.argmin(axis=1)
            new_centers = np.vstack(
                [
                    matrix[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                    for i in range(k)
                ]
            )
            if np.allclose(new_centers, centers, atol=1e-6):
                break
            centers = new_centers
        inertia = ((matrix - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers
            best_labels = labels
    return best_centers, best_labels


def main():
    set_plot_style()

    data_path = Path("normalized_merged.csv")
    df = pd.read_csv(data_path)

    key_vars = [
        "pwb_total",
        "sleep_duration_num",
        "physical_exercise_num",
        "health_effects_count",
        "online_purposes_count",
        "gadgets_count",
        "covid_online_increase_num",
    ]
    key_vars = [c for c in key_vars if c in df.columns]

    print("Rows, columns:", df.shape)
    print("Key vars:", key_vars)

    # Correlation with permutation p-values and FDR correction.
    corr_rows = []
    for i, a in enumerate(key_vars):
        for b in key_vars[i + 1 :]:
            x = df[a].dropna()
            y = df[b].dropna()
            common = x.index.intersection(y.index)
            if len(common) < 20:
                continue
            x = df.loc[common, a].to_numpy()
            y = df.loc[common, b].to_numpy()
            rho = spearman_corr(x, y)
            pval = perm_test_corr(x, y)
            corr_rows.append((a, b, rho, pval))
    if corr_rows:
        corr_df = pd.DataFrame(corr_rows, columns=["var_a", "var_b", "spearman_rho", "p_value"])
        corr_df["p_fdr"] = bh_fdr(corr_df["p_value"].to_numpy())
        print("\nSpearman correlations (top by |rho|):")
        print(
            corr_df.reindex(corr_df["spearman_rho"].abs().sort_values(ascending=False).index)
            .head(12)
            .to_string(index=False)
        )

    # Group comparison: low vs high online purpose counts.
    if "online_purposes_count" in df.columns:
        q25 = df["online_purposes_count"].quantile(0.25)
        q75 = df["online_purposes_count"].quantile(0.75)
        low = df[df["online_purposes_count"] <= q25]
        high = df[df["online_purposes_count"] >= q75]
        compare_cols = [
            "health_effects_count",
            "pwb_total",
            "sleep_duration_num",
            "physical_exercise_num",
        ]
        compare_cols = [c for c in compare_cols if c in df.columns]
        rows = []
        for c in compare_cols:
            a = low[c].dropna().to_numpy()
            b = high[c].dropna().to_numpy()
            if len(a) < 20 or len(b) < 20:
                continue
            pval = perm_test_diff_means(a, b)
            rows.append(
                {
                    "variable": c,
                    "low_mean": a.mean(),
                    "high_mean": b.mean(),
                    "delta": b.mean() - a.mean(),
                    "p_value": pval,
                }
            )
        if rows:
            comp_df = pd.DataFrame(rows)
            comp_df["p_fdr"] = bh_fdr(comp_df["p_value"].to_numpy())
            print("\nLow vs high online purposes (delta high - low):")
            print(comp_df.sort_values("delta", ascending=False).to_string(index=False))

    # Usage by period: plot mean usage with consistent label styling.
    usage_cols = [
        "phone_pre_covid_num",
        "phone_during_covid_num",
        "phone_post_2023_num",
        "internet_pre_covid_num",
        "internet_during_covid_num",
        "internet_post_2023_num",
        "computer_pre_covid_num",
        "computer_during_covid_num",
        "computer_post_2023_num",
        "computer_internet_pre_covid_num",
        "computer_internet_during_covid_num",
        "computer_internet_post_2023_num",
    ]
    usage_cols = [c for c in usage_cols if c in df.columns]
    if usage_cols and "survey_period" in df.columns:
        period_means = df.groupby("survey_period")[usage_cols].mean(numeric_only=True)
        plt.figure(figsize=(9.2, 4.6))
        for period in period_means.index:
            values = period_means.loc[period]
            x = np.arange(len(values))
            plt.plot(x, values.values, marker="o", label=str(period))
        plt.xticks(x, [humanize_col(c) for c in period_means.columns], rotation=40, ha="right")
        plt.ylabel("Mean usage (category)")
        plt.title("Device and internet usage by period")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ML: clustering on standardized numeric features + PCA projection.
    ml_cols = key_vars + usage_cols
    ml_cols = [c for c in ml_cols if c in df.columns]
    if ml_cols:
        ml_frame = df[ml_cols].copy()
        ml_frame = ml_frame.apply(pd.to_numeric, errors="coerce")
        ml_frame = ml_frame.fillna(ml_frame.median(numeric_only=True))
        matrix = ml_frame.to_numpy()
        matrix = (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-6)

        centers, labels = kmeans_numpy(matrix, k=3, n_init=12, max_iter=100, seed=1)
        cluster_sizes = pd.Series(labels).value_counts().sort_index()
        centers_df = pd.DataFrame(centers, columns=ml_cols)
        centers_df.index = [f"cluster_{i}" for i in range(len(centers_df))]
        print("\nCluster sizes:")
        print(cluster_sizes.to_string())
        print("\nCluster centers (standardized):")
        print(centers_df.round(2).to_string())

        coords = pca_2d(matrix)
        plt.figure(figsize=(6.6, 5))
        for i in range(centers.shape[0]):
            mask = labels == i
            plt.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.6, label=f"cluster_{i}")
        plt.title("K-means clusters (PCA 2D view)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
