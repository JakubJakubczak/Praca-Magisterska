"""
Analyze S2 cell distribution and class imbalance statistics.
Generates visualizations and statistical metrics about cell balance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple
from src.config import setup_logger
import src.consts as consts

logger = setup_logger()


def calculate_imbalance_metrics(cell_counts: pd.Series) -> Dict[str, float]:
    """Calculate various imbalance metrics."""
    
    total_records = cell_counts.sum()
    num_cells = len(cell_counts)
    
    # Basic stats
    mean_records = cell_counts.mean()
    median_records = cell_counts.median()
    std_records = cell_counts.std()
    min_records = cell_counts.min()
    max_records = cell_counts.max()
    
    # Imbalance ratio
    imbalance_ratio = max_records / min_records
    
    # Coefficient of variation (relative std dev)
    cv = std_records / mean_records if mean_records > 0 else 0
    
    # Gini coefficient (measure of inequality, 0=perfect balance, 1=max inequality)
    sorted_counts = np.sort(cell_counts.values)
    n = len(sorted_counts)
    gini = (2 * np.sum(np.arange(1, n + 1) * sorted_counts)) / (n * np.sum(sorted_counts)) - (n + 1) / n
    
    # Herfindahl index (concentration measure)
    market_shares = cell_counts.values / total_records
    herfindahl = np.sum(market_shares ** 2)
    
    # Percentage of cells with below-average records
    below_avg = (cell_counts < mean_records).sum() / num_cells * 100
    
    # Top 10% cells hold what % of records
    top_10_pct_cells = int(np.ceil(num_cells * 0.1))
    top_10_pct_records = cell_counts.nlargest(top_10_pct_cells).sum() / total_records * 100
    
    # Top 20% cells hold what % of records
    top_20_pct_cells = int(np.ceil(num_cells * 0.2))
    top_20_pct_records = cell_counts.nlargest(top_20_pct_cells).sum() / total_records * 100
    
    return {
        "total_records": int(total_records),
        "num_cells": int(num_cells),
        "mean_records_per_cell": float(mean_records),
        "median_records_per_cell": float(median_records),
        "std_records_per_cell": float(std_records),
        "min_records_per_cell": int(min_records),
        "max_records_per_cell": int(max_records),
        "imbalance_ratio": float(imbalance_ratio),
        "coefficient_of_variation": float(cv),
        "gini_coefficient": float(gini),
        "herfindahl_index": float(herfindahl),
        "percent_cells_below_avg": float(below_avg),
        "top_10pct_cells_hold_pct_records": float(top_10_pct_records),
        "top_20pct_cells_hold_pct_records": float(top_20_pct_records),
    }


def generate_cell_statistics(
    partitioned_csv: str = "partitioned_metadata_full.csv",
    output_dir: str | Path = None,
) -> Dict[str, any]:
    """
    Generate comprehensive statistics about S2 cell distribution and imbalance.
    """
    
    if output_dir is None:
        output_dir = consts.ROOT / "outputs"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load partitioned data
    csv_path = output_dir / partitioned_csv
    logger.info(f"Loading partitioned data from {csv_path}...")
    
    if not csv_path.exists():
        raise FileNotFoundError(f"Partitioned CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} records with {df['s2_cell_id'].nunique()} unique cells")
    
    # Calculate cell counts
    cell_counts = df.groupby("s2_cell_id").size()
    level_counts = df.groupby("s2_level").size()
    
    # Calculate metrics
    metrics = calculate_imbalance_metrics(cell_counts)
    logger.info("\n=== CELL DISTRIBUTION METRICS ===")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"{key}: {value:.4f}")
        else:
            logger.info(f"{key}: {value}")
    
    # Level distribution
    logger.info("\n=== RECORDS BY S2 LEVEL ===")
    for level in sorted(df["s2_level"].unique()):
        level_data = df[df["s2_level"] == level]
        num_cells = level_data["s2_cell_id"].nunique()
        num_records = len(level_data)
        avg_per_cell = num_records / num_cells
        logger.info(f"Level {level}: {num_cells} cells, {num_records} records (avg {avg_per_cell:.1f}/cell)")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Rozklad komorek S2 i analiza niezbalansowania", fontsize=16, fontweight="bold")
    
    # 1. Histogram of cell sizes
    ax = axes[0, 0]
    ax.hist(cell_counts.values, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(cell_counts.mean(), color="red", linestyle="--", linewidth=2, label=f"Srednia: {cell_counts.mean():.0f}")
    ax.axvline(cell_counts.median(), color="green", linestyle="--", linewidth=2, label=f"Mediana: {cell_counts.median():.0f}")
    ax.set_xlabel("Liczba rekordow na komorke")
    ax.set_ylabel("Czestotliwosc")
    ax.set_title("Rozklad liczby rekordow na komorke")
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Cumulative distribution
    ax = axes[0, 1]
    sorted_counts = np.sort(cell_counts.values)[::-1]
    cumsum = np.cumsum(sorted_counts)
    cumsum_pct = cumsum / cumsum[-1] * 100
    cells_pct = np.arange(1, len(sorted_counts) + 1) / len(sorted_counts) * 100
    
    ax.plot(cells_pct, cumsum_pct, color="darkblue", linewidth=2)
    ax.fill_between(cells_pct, cumsum_pct, alpha=0.3)
    ax.axline((0, 0), (100, 100), color="red", linestyle="--", linewidth=1, label="Idealna rownowaga")
    ax.set_xlabel("Skumulowany % komorek")
    ax.set_ylabel("Skumulowany % rekordow")
    ax.set_title("Rozklad skumulowany (krzywa Lorenza)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    
    # 3. Box plot by level
    ax = axes[1, 0]
    level_data_for_box = [df[df["s2_level"] == lvl].groupby("s2_cell_id").size().values 
                          for lvl in sorted(df["s2_level"].unique())]
    bp = ax.boxplot(level_data_for_box, labels=sorted(df["s2_level"].unique()), patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightblue")
    ax.set_xlabel("Poziom S2")
    ax.set_ylabel("Liczba rekordow na komorke")
    ax.set_title("Rozklad wielkosci komorek wedlug poziomu S2")
    ax.grid(alpha=0.3, axis="y")
    
    # 4. Top cells bar chart
    ax = axes[1, 1]
    top_20 = cell_counts.nlargest(20)
    ax.barh(range(len(top_20)), top_20.values, color="coral", edgecolor="black", alpha=0.7)
    ax.set_yticks(range(len(top_20)))
    ax.set_yticklabels([str(cid)[:8] + "..." for cid in top_20.index], fontsize=8)
    ax.set_xlabel("Liczba rekordow na komorke")
    ax.set_title("20 najwiekszych komorek")
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    
    plt.tight_layout()
    stats_plot_path = output_dir / "cell_imbalance_analysis.png"
    plt.savefig(stats_plot_path, dpi=300, bbox_inches="tight")
    logger.info(f"\n✓ Saved visualization to {stats_plot_path}")
    plt.close()
    
    # Save detailed statistics to CSV
    stats_csv_path = output_dir / "cell_statistics.csv"
    cell_stats_df = pd.DataFrame({
        "cell_id": cell_counts.index,
        "num_records": cell_counts.values,
        "pct_of_total": (cell_counts.values / cell_counts.sum() * 100),
    }).sort_values("num_records", ascending=False).reset_index(drop=True)
    
    cell_stats_df.to_csv(stats_csv_path, index=False)
    logger.info(f"✓ Saved cell-level statistics to {stats_csv_path}")
    
    # Save summary metrics to JSON
    import json
    summary_path = output_dir / "imbalance_summary.json"
    with open(summary_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"✓ Saved summary metrics to {summary_path}")
    
    return {
        "metrics": metrics,
        "cell_counts": cell_counts,
        "level_counts": level_counts,
        "output_files": {
            "plot": str(stats_plot_path),
            "cell_stats": str(stats_csv_path),
            "summary": str(summary_path),
        }
    }


if __name__ == "__main__":
    results = generate_cell_statistics(
        partitioned_csv="partitioned_metadata_full.csv",
    )
    
    logger.info("\n" + "="*60)
    logger.info("IMBALANCE ASSESSMENT:")
    logger.info("="*60)
    
    metrics = results["metrics"]
    gini = metrics["gini_coefficient"]
    herfindahl = metrics["herfindahl_index"]
    
    if gini < 0.2:
        logger.info(f"✓ WELL BALANCED (Gini: {gini:.3f})")
    elif gini < 0.4:
        logger.info(f"○ MODERATELY BALANCED (Gini: {gini:.3f})")
    else:
        logger.info(f"⚠ IMBALANCED (Gini: {gini:.3f})")
    
    logger.info(f"\nTop 20% cells contain {metrics['top_20pct_cells_hold_pct_records']:.1f}% of records")
    logger.info(f"Imbalance ratio (max/min): {metrics['imbalance_ratio']:.1f}x")
