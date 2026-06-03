from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Protocol, Tuple

import pandas as pd
from s2sphere import CellId, LatLng

from src.config import setup_logger
logger = setup_logger()


class MetadataProvider(Protocol):
	def get_sample_metadata(self, NUM_OF_SAMPLES: int) -> pd.DataFrame:
		...

	def get_metadata(self) -> pd.DataFrame:
		...


@dataclass
class AdaptivePartitionConfig:
	min_level: int = 4
	max_level: int = 12
	min_samples_per_cell: int = 30
	latitude_column: str = "latitude"
	longitude_column: str = "longitude"
	cell_id_column: str = "s2_cell_id"
	cell_level_column: str = "s2_level"

	def __post_init__(self) -> None:
		if self.min_level < 0 or self.max_level < 0:
			raise ValueError("S2 levels must be non-negative")
		if self.min_level > self.max_level:
			raise ValueError("min_level must be <= max_level")
		if self.max_level > 30:
			raise ValueError("S2 levels must be <= 30")
		if self.min_samples_per_cell < 1:
			raise ValueError("min_samples_per_cell must be >= 1")


class AdaptiveS2Partitioner:
	"""
	Adaptive world partitioning using S2 cells.

	Strategy:
	1. Assign records to base `min_level` cells.
	2. Filter out base cells with fewer than `min_samples_per_cell` records.
	3. Recursively split each retained cell while every non-empty child still
	   satisfies the same threshold.

	This guarantees each final cell has at least `min_samples_per_cell` records.
	"""

	def __init__(
		self,
		config: AdaptivePartitionConfig | None = None,
		metadata_handler: MetadataProvider | None = None,
	) -> None:
		self.config = config or AdaptivePartitionConfig()
		self.metadata_handler = metadata_handler

	def _get_metadata_handler(self) -> MetadataProvider:
		if self.metadata_handler is None:
			from src.processing.metadata_handler import MetadataHandler

			self.metadata_handler = MetadataHandler()
		return self.metadata_handler

	def load_selected_metadata(self, num_samples: int | None = None) -> pd.DataFrame:
		"""Load selected metadata using existing MetadataHandler methods."""
		metadata_handler = self._get_metadata_handler()
		if num_samples is None:
			return metadata_handler.get_metadata()
		return metadata_handler.get_sample_metadata(num_samples)

	def partition_selected_metadata(
		self,
		num_samples: int | None = None,
	) -> Tuple[pd.DataFrame, Dict[str, int]]:
		"""Load selected metadata and apply adaptive partitioning."""
		metadata = self.load_selected_metadata(num_samples=num_samples)
		return self.partition_dataframe(metadata)

	def partition_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
		"""Create adaptive S2 cells for input metadata DataFrame."""
		self._validate_input_dataframe(df)

		lat_col = self.config.latitude_column
		lon_col = self.config.longitude_column
		base_level = self.config.min_level
		cell_col = self.config.cell_id_column
		level_col = self.config.cell_level_column
		min_samples = self.config.min_samples_per_cell

		working_df = df.copy()
		original_rows = len(working_df)

		# Keep only valid coordinates so S2 conversion is always safe.
		coord_mask = (
			working_df[lat_col].between(-90, 90)
			& working_df[lon_col].between(-180, 180)
			& working_df[lat_col].notna()
			& working_df[lon_col].notna()
		)
		dropped_invalid_coords = int((~coord_mask).sum())
		working_df = working_df[coord_mask].copy()

		if working_df.empty:
			logger.warning("No valid coordinates available after filtering")
			return working_df, {
				"total_records": original_rows,
				"valid_coordinate_records": 0,
				"dropped_invalid_coordinates": dropped_invalid_coords,
				"dropped_sparse_records": 0,
				"retained_records": 0,
				"retained_cells": 0,
			}

		working_df["_base_cell"] = self._compute_cell_ids(
			working_df[lat_col], working_df[lon_col], base_level
		)

		base_counts = working_df["_base_cell"].value_counts()
		kept_base_cells = set(base_counts[base_counts >= min_samples].index.tolist())

		sparse_mask = ~working_df["_base_cell"].isin(kept_base_cells)
		dropped_sparse_records = int(sparse_mask.sum())
		filtered_df = working_df[~sparse_mask].copy()

		if filtered_df.empty:
			logger.warning("All records removed by min_samples_per_cell at base level")
			result_df = filtered_df.drop(columns=["_base_cell"], errors="ignore")
			return result_df, {
				"total_records": original_rows,
				"valid_coordinate_records": len(working_df),
				"dropped_invalid_coordinates": dropped_invalid_coords,
				"dropped_sparse_records": dropped_sparse_records,
				"retained_records": 0,
				"retained_cells": 0,
			}

		final_cell_assignment: Dict[int, int] = {}
		final_level_assignment: Dict[int, int] = {}

		for base_cell, cell_group in filtered_df.groupby("_base_cell", sort=False):
			leaves = self._partition_group(cell_group, int(base_cell), base_level)
			for leaf_cell_id, leaf_level, leaf_indices in leaves:
				for idx in leaf_indices:
					final_cell_assignment[int(idx)] = int(leaf_cell_id)
					final_level_assignment[int(idx)] = int(leaf_level)

		# Keep S2 IDs as strings to avoid signed int64 overflow in pandas.
		filtered_df[cell_col] = filtered_df.index.map(final_cell_assignment).map(str)
		filtered_df[level_col] = filtered_df.index.map(final_level_assignment).astype("int32")

		final_counts = filtered_df[cell_col].value_counts()
		too_small = final_counts[final_counts < min_samples]
		if not too_small.empty:
			bad_cells = too_small.index.tolist()[:5]
			raise RuntimeError(
				f"Adaptive partitioning produced {len(too_small)} cells below min_samples_per_cell={min_samples}. "
				f"Min found: {final_counts.min()}. Examples: {bad_cells}"
			)
		
		logger.info(
			"Partitioning validation passed: min_samples_per_cell=%s, actual min=%s, max=%s, median=%s",
			min_samples, final_counts.min(), final_counts.max(), final_counts.median()
		)

		result_df = filtered_df.drop(columns=["_base_cell"])
		stats = {
			"total_records": original_rows,
			"valid_coordinate_records": len(working_df),
			"dropped_invalid_coordinates": dropped_invalid_coords,
			"dropped_sparse_records": dropped_sparse_records,
			"retained_records": len(result_df),
			"retained_cells": int(final_counts.size),
		}

		logger.info(
			"Adaptive partitioning done: records=%s, cells=%s, dropped_sparse=%s",
			stats["retained_records"],
			stats["retained_cells"],
			stats["dropped_sparse_records"],
		)
		return result_df, stats

	def get_cell_thresholds(self, partitioned_df: pd.DataFrame) -> pd.DataFrame:
		"""
		Return per-cell record counts, acting as threshold verification output.
		"""
		cell_col = self.config.cell_id_column
		level_col = self.config.cell_level_column

		if cell_col not in partitioned_df.columns:
			raise ValueError(f"Missing required column: {cell_col}")

		threshold_df = (
			partitioned_df.groupby(cell_col, as_index=False)
			.agg(
				records=(cell_col, "size"),
				level=(level_col, "first") if level_col in partitioned_df.columns else (cell_col, "size"),
			)
			.sort_values("records", ascending=False)
			.reset_index(drop=True)
		)
		if "level" in threshold_df.columns and level_col not in partitioned_df.columns:
			threshold_df = threshold_df.drop(columns=["level"])
		return threshold_df

	def add_cell_centers(self, partitioned_df: pd.DataFrame) -> pd.DataFrame:
		"""Append center coordinates for final S2 cells."""
		cell_col = self.config.cell_id_column
		if cell_col not in partitioned_df.columns:
			raise ValueError(f"Missing required column: {cell_col}")

		unique_cells = partitioned_df[cell_col].dropna().astype(str).unique().tolist()
		centers = {
			cell_id: self.cell_id_to_latlon(int(cell_id))
			for cell_id in unique_cells
		}

		output_df = partitioned_df.copy()
		output_df["cell_center_lat"] = output_df[cell_col].astype(str).map(lambda c: centers[c][0])
		output_df["cell_center_lon"] = output_df[cell_col].astype(str).map(lambda c: centers[c][1])
		return output_df

	@staticmethod
	def latlon_to_cell_id(latitude: float, longitude: float, level: int) -> int:
		lat_lng = LatLng.from_degrees(latitude, longitude)
		return int(CellId.from_lat_lng(lat_lng).parent(level).id())

	@staticmethod
	def cell_id_to_latlon(cell_id: int) -> Tuple[float, float]:
		lat_lng = CellId(cell_id).to_lat_lng()
		return float(lat_lng.lat().degrees), float(lat_lng.lng().degrees)

	@staticmethod
	def cell_id_to_bounds(cell_id: int) -> List[Tuple[float, float]]:
		"""Return the four corner vertices of an S2 cell as (lat, lon) pairs."""
		from s2sphere import Cell, LatLng as _LatLng

		cell = Cell(CellId(cell_id))
		return [
			(
				float(_LatLng.from_point(cell.get_vertex(i)).lat().degrees),
				float(_LatLng.from_point(cell.get_vertex(i)).lng().degrees),
			)
			for i in range(4)
		]

	def _partition_group(
		self,
		group_df,
		current_cell_id: int,
		current_level: int,
	) -> List[Tuple[int, int, List[int]]]:
		min_samples = self.config.min_samples_per_cell
		max_level = self.config.max_level
		lat_col = self.config.latitude_column
		lon_col = self.config.longitude_column

		if current_level >= max_level:
			return [(current_cell_id, current_level, group_df.index.tolist())]

		# Only return unsplit if we're at max level OR if group is too small to split meaningfully
		if len(group_df) < min_samples * 2:
			# Ensure even unsplit cells meet minimum threshold
			if len(group_df) < min_samples:
				raise RuntimeError(
					f"Unsplit group has {len(group_df)} < {min_samples} min_samples at level {current_level}"
				)
			return [(current_cell_id, current_level, group_df.index.tolist())]

		child_level = current_level + 1
		child_ids = self._compute_cell_ids(group_df[lat_col], group_df[lon_col], child_level)
		group_with_children = group_df.assign(_child_cell=child_ids)
		child_counts = group_with_children["_child_cell"].value_counts()

		# Split only when every non-empty child satisfies the threshold.
		if len(child_counts) <= 1 or int(child_counts.min()) < min_samples:
			# Ensure parent cell meets minimum when not splitting
			if len(group_df) < min_samples:
				raise RuntimeError(
					f"Non-split group has {len(group_df)} < {min_samples} min_samples at level {current_level}"
				)
			return [(current_cell_id, current_level, group_df.index.tolist())]

		leaves: List[Tuple[int, int, List[int]]] = []
		for child_cell_id, child_df in group_with_children.groupby("_child_cell", sort=False):
			child_df = child_df.drop(columns=["_child_cell"])
			leaves.extend(self._partition_group(child_df, int(child_cell_id), child_level))

		return leaves

	def _compute_cell_ids(
		self,
		latitudes: Iterable[float],
		longitudes: Iterable[float],
		level: int,
	) -> List[int]:
		return [
			self.latlon_to_cell_id(float(lat), float(lon), level)
			for lat, lon in zip(latitudes, longitudes)
		]

	def _validate_input_dataframe(self, df: pd.DataFrame) -> None:
		required_columns = {self.config.latitude_column, self.config.longitude_column}
		missing_columns = required_columns - set(df.columns)
		if missing_columns:
			missing_str = ", ".join(sorted(missing_columns))
			raise ValueError(f"Missing required columns in input DataFrame: {missing_str}")
