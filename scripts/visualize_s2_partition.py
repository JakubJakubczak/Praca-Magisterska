"""
Run adaptive S2 world partitioning on selected metadata and visualise the result.

Outputs
-------
outputs/plots/s2_partition_map.png        static Matplotlib/Cartopy world map
outputs/plots/s2_partition_map.html       interactive Folium map (cell polygons)
outputs/plots/s2_level_distribution.png   bar charts: cells and records per S2 level
"""
from pathlib import Path

import src.consts as consts
from src.processing.s2_cells import AdaptivePartitionConfig, AdaptiveS2Partitioner
from src.visualisation.s2_partition_visualizer import S2PartitionVisualizer
from src.config import setup_logger

logger = setup_logger()


def main() -> None:
    config = AdaptivePartitionConfig(
        min_level=4,
        max_level=12,
        min_samples_per_cell=30,
    )

    partitioner = AdaptiveS2Partitioner(config=config)

    logger.info("Loading and partitioning selected metadata…")
    partitioned_df, stats = partitioner.partition_selected_metadata()

    logger.info(
        "Partition stats: %s retained records, %s cells, %s sparse-dropped",
        stats["retained_records"],
        stats["retained_cells"],
        stats["dropped_sparse_records"],
    )

    thresholds = partitioner.get_cell_thresholds(partitioned_df)
    logger.info(
        "Cell threshold summary — min records: %s, max records: %s",
        int(thresholds["records"].min()),
        int(thresholds["records"].max()),
    )

    output_dir = consts.ROOT / "outputs" / "plots"
    visualizer = S2PartitionVisualizer(output_dir=output_dir)

    static_path = visualizer.plot_static(
        partitioned_df,
        partitioner,
        stats=stats,
        filename="s2_partition_map.png",
    )
    html_path = visualizer.plot_folium(
        partitioned_df,
        partitioner,
        filename="s2_partition_map.html",
    )
    dist_path = visualizer.plot_level_distribution(
        partitioned_df,
        partitioner,
        filename="s2_level_distribution.png",
    )

    print()
    print("=" * 60)
    print("ADAPTIVE S2 PARTITION — DONE")
    print("=" * 60)
    print(f"  Total records loaded :  {stats['total_records']}")
    print(f"  Dropped (bad coords) :  {stats['dropped_invalid_coordinates']}")
    print(f"  Dropped (sparse)     :  {stats['dropped_sparse_records']}")
    print(f"  Retained records     :  {stats['retained_records']}")
    print(f"  Final S2 cells       :  {stats['retained_cells']}")
    print()
    print("Outputs saved:")
    print(f"  Static map    → {static_path}")
    print(f"  Interactive   → {html_path}")
    print(f"  Level dist.   → {dist_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
