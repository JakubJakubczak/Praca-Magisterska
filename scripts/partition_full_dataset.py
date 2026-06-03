"""
Partition full 200k dataset using adaptive S2 cells and save to CSV.
Output includes: image ID, cell ID, cell geometry, and geo-location info.
"""

import pandas as pd
from pathlib import Path
from src.processing.s2_cells import AdaptiveS2Partitioner, AdaptivePartitionConfig
from src.config import setup_logger
import src.consts as consts

logger = setup_logger()


def format_bounds_as_string(bounds):
    """Convert corner vertices list to readable format: lat1,lon1;lat2,lon2;..."""
    return ";".join([f"{lat:.6f},{lon:.6f}" for lat, lon in bounds])


def partition_and_export_full_dataset(
    output_filename: str = "partitioned_metadata_full.csv",
    min_level: int = 4,
    max_level: int = 12,
    min_samples_per_cell: int = 30,
):
    """
    Partition full metadata dataset with S2 cells and export to CSV.
    
    Args:
        output_filename: Name of output CSV file
        min_level: Minimum S2 level for partitioning
        max_level: Maximum S2 level for partitioning
        min_samples_per_cell: Minimum records per cell threshold
    """
    
    # Setup paths
    metadata_path = consts.SAMPLE_OUTPUT_PATH
    output_dir = consts.ROOT / "outputs"
    output_path = output_dir / output_filename
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load full metadata
    logger.info(f"Loading full metadata from {metadata_path}...")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    metadata_df = pd.read_csv(metadata_path)
    logger.info(f"Loaded {len(metadata_df)} records")
    
    # Create partitioner
    config = AdaptivePartitionConfig(
        min_level=min_level,
        max_level=max_level,
        min_samples_per_cell=min_samples_per_cell,
        latitude_column="latitude",
        longitude_column="longitude",
        cell_id_column="s2_cell_id",
        cell_level_column="s2_level"
    )
    
    partitioner = AdaptiveS2Partitioner(config=config)
    
    # Log the actual config being used
    logger.info(f"Partitioner config: min_level={partitioner.config.min_level}, max_level={partitioner.config.max_level}, min_samples_per_cell={partitioner.config.min_samples_per_cell}")
    
    # Partition the dataframe
    logger.info("Partitioning dataset with adaptive S2 cells...")
    partitioned_df, stats = partitioner.partition_dataframe(metadata_df)
    
    # Log statistics
    logger.info("Partitioning complete:")
    logger.info(f"  Total records: {stats['total_records']}")
    logger.info(f"  Valid coordinates: {stats['valid_coordinate_records']}")
    logger.info(f"  Dropped (invalid coords): {stats['dropped_invalid_coordinates']}")
    logger.info(f"  Dropped (sparse cells): {stats['dropped_sparse_records']}")
    logger.info(f"  Retained records: {stats['retained_records']}")
    logger.info(f"  Unique cells: {stats['retained_cells']}")
    
    # Add cell centers
    logger.info("Computing cell center coordinates...")
    partitioned_df = partitioner.add_cell_centers(partitioned_df)
    
    # Add cell corner bounds
    logger.info("Computing cell corner bounds...")
    unique_cells = partitioned_df["s2_cell_id"].unique()
    cell_bounds_cache = {}
    
    for cell_id_str in unique_cells:
        cell_id = int(cell_id_str)
        bounds = partitioner.cell_id_to_bounds(cell_id)
        cell_bounds_cache[cell_id_str] = format_bounds_as_string(bounds)
    
    partitioned_df["cell_bounds"] = partitioned_df["s2_cell_id"].map(cell_bounds_cache)
    
    # Reorder columns for readability
    essential_cols = ["id", "latitude", "longitude", "s2_cell_id", "s2_level"]
    cell_info_cols = ["cell_center_lat", "cell_center_lon", "cell_bounds"]
    geo_cols = ["country", "region", "sub-region", "city", "cell"]
    
    # Build column order: keep existing columns
    existing_cols = [col for col in essential_cols if col in partitioned_df.columns]
    existing_cols += [col for col in cell_info_cols if col in partitioned_df.columns]
    existing_cols += [col for col in geo_cols if col in partitioned_df.columns]
    
    # Add any remaining columns
    remaining_cols = [col for col in partitioned_df.columns if col not in existing_cols]
    final_column_order = existing_cols + remaining_cols
    
    output_df = partitioned_df[final_column_order]
    
    # Save to CSV
    logger.info(f"Saving to {output_path}...")
    output_df.to_csv(output_path, index=False)
    logger.info(f"✓ Exported {len(output_df)} records to {output_path}")
    
    # Summary statistics
    logger.info("\n=== Cell Distribution ===")
    cell_counts = output_df.groupby("s2_cell_id").size()
    logger.info(f"Min records per cell: {cell_counts.min()}")
    logger.info(f"Max records per cell: {cell_counts.max()}")
    logger.info(f"Mean records per cell: {cell_counts.mean():.1f}")
    logger.info(f"Median records per cell: {cell_counts.median():.0f}")
    
    logger.info("\nCell Level Distribution:")
    level_counts = output_df.groupby("s2_level").size()
    for level in sorted(output_df["s2_level"].unique()):
        count = level_counts.get(level, 0)
        logger.info(f"  Level {level}: {count} cells")
    
    return output_path, output_df


if __name__ == "__main__":
    output_path, output_df = partition_and_export_full_dataset(
        output_filename="partitioned_metadata_full.csv",
        min_level=4,
        max_level=12,
        min_samples_per_cell=30,
    )
    logger.info(f"\n✓ Complete! Data ready at: {output_path}")
    logger.info(f"  Columns: {', '.join(output_df.columns)}")
