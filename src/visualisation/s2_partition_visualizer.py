from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import folium
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from src.config import setup_logger
from src.processing.s2_cells import AdaptiveS2Partitioner

logger = setup_logger()

_LEVEL_PALETTE = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf", "#999999",
    "#1f78b4", "#33a02c",
]


class S2PartitionVisualizer:
    """
    Visualises the output of AdaptiveS2Partitioner.

    Generates:
    - An interactive Folium HTML map with cell polygons coloured by S2 level.
    - A static Matplotlib scatter map coloured by S2 level.
    Both files are saved under output_dir.
    """

    def __init__(self, output_dir: Path = Path("outputs/plots")):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_folium(
        self,
        partitioned_df: pd.DataFrame,
        partitioner: AdaptiveS2Partitioner,
        filename: str = "s2_partition_map.html",
    ) -> Path:
        """Draw interactive folium map with S2 cell polygons."""
        cell_col = partitioner.config.cell_id_column
        level_col = partitioner.config.cell_level_column

        if cell_col not in partitioned_df.columns:
            raise ValueError(f"Missing column: {cell_col}")

        center_lat = partitioned_df[partitioner.config.latitude_column].mean()
        center_lon = partitioned_df[partitioner.config.longitude_column].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=2)

        unique_levels = sorted(partitioned_df[level_col].unique().tolist()) if level_col in partitioned_df.columns else []
        level_color = self._build_level_color_map(unique_levels)

        unique_cells = partitioned_df[cell_col].astype(str).unique().tolist()
        level_by_cell: Dict[str, int] = {}
        if level_col in partitioned_df.columns:
            level_by_cell = (
                partitioned_df.assign(_cell_key=partitioned_df[cell_col].astype(str))
                .groupby("_cell_key")[level_col]
                .first()
                .to_dict()
            )
        count_by_cell: Dict[str, int] = (
            partitioned_df[cell_col].astype(str).value_counts().to_dict()
        )

        for cell_id in unique_cells:
            try:
                cell_id_int = int(cell_id)
                corners = partitioner.cell_id_to_bounds(cell_id_int)
            except Exception:
                continue

            level = level_by_cell.get(cell_id, -1)
            color = level_color.get(level, "#888888")
            count = count_by_cell.get(cell_id, 0)

            folium.Polygon(
                locations=corners,
                color=color,
                weight=1,
                fill=True,
                fill_color=color,
                fill_opacity=0.35,
                tooltip=f"Komorka {cell_id_int} | poziom {level} | {count} rekordow",
            ).add_to(m)

        legend_html = self._build_folium_legend(level_color)
        m.get_root().html.add_child(folium.Element(legend_html))

        out_path = self.output_dir / filename
        m.save(str(out_path))
        logger.info("Saved interactive S2 partition map → %s", out_path)
        return out_path

    def plot_static(
        self,
        partitioned_df: pd.DataFrame,
        partitioner: AdaptiveS2Partitioner,
        stats: Dict[str, int] | None = None,
        filename: str = "s2_partition_map.png",
    ) -> Path:
        """Draw static matplotlib world map coloured by S2 level."""
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            _has_cartopy = True
        except ImportError:
            _has_cartopy = False

        cell_col = partitioner.config.cell_id_column
        level_col = partitioner.config.cell_level_column
        lat_col = partitioner.config.latitude_column
        lon_col = partitioner.config.longitude_column

        unique_levels = sorted(partitioned_df[level_col].unique().tolist()) if level_col in partitioned_df.columns else []
        level_color = self._build_level_color_map(unique_levels)
        point_colors = (
            partitioned_df[level_col].map(level_color)
            if level_col in partitioned_df.columns
            else ["#377eb8"] * len(partitioned_df)
        )

        if _has_cartopy:
            fig = plt.figure(figsize=(18, 9))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.set_global()
            ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", zorder=0)
            ax.add_feature(cfeature.OCEAN, facecolor="#d0e8f0", zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=1)
            ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=1)
            ax.scatter(
                partitioned_df[lon_col],
                partitioned_df[lat_col],
                c=point_colors,
                s=6,
                alpha=0.7,
                transform=ccrs.PlateCarree(),
                zorder=2,
            )
            transform = ccrs.PlateCarree()
            for cell_id in partitioned_df[cell_col].astype(str).unique():
                try:
                    cell_id_int = int(cell_id)
                    corners = partitioner.cell_id_to_bounds(cell_id_int)
                except Exception:
                    continue
                level = (
                    int(partitioned_df.loc[partitioned_df[cell_col].astype(str) == cell_id, level_col].iloc[0])
                    if level_col in partitioned_df.columns else -1
                )
                color = level_color.get(level, "#888888")
                xs = [c[1] for c in corners] + [corners[0][1]]
                ys = [c[0] for c in corners] + [corners[0][0]]
                ax.plot(xs, ys, color=color, linewidth=0.6, alpha=0.8,
                        transform=transform, zorder=3)
        else:
            fig, ax = plt.subplots(figsize=(18, 9))
            ax.set_xlim(-180, 180)
            ax.set_ylim(-90, 90)
            ax.set_xlabel("Dlugosc geograficzna")
            ax.set_ylabel("Szerokosc geograficzna")
            ax.set_facecolor("#d0e8f0")
            ax.scatter(
                partitioned_df[lon_col],
                partitioned_df[lat_col],
                c=point_colors,
                s=6,
                alpha=0.7,
                zorder=2,
            )
            for cell_id in partitioned_df[cell_col].astype(str).unique():
                try:
                    cell_id_int = int(cell_id)
                    corners = partitioner.cell_id_to_bounds(cell_id_int)
                except Exception:
                    continue
                level = (
                    int(partitioned_df.loc[partitioned_df[cell_col].astype(str) == cell_id, level_col].iloc[0])
                    if level_col in partitioned_df.columns else -1
                )
                color = level_color.get(level, "#888888")
                xs = [c[1] for c in corners] + [corners[0][1]]
                ys = [c[0] for c in corners] + [corners[0][0]]
                ax.plot(xs, ys, color=color, linewidth=0.6, alpha=0.8, zorder=3)

        patches = [
            mpatches.Patch(color=level_color[lvl], label=f"Poziom {lvl}")
            for lvl in unique_levels
        ]
        ax.legend(handles=patches, loc="lower left", fontsize=8, title="Poziom S2")

        title_parts = [
            f"Adaptacyjny podzial swiata S2",
            f"min_level={partitioner.config.min_level}  max_level={partitioner.config.max_level}"
            f"  min_samples={partitioner.config.min_samples_per_cell}",
        ]
        if stats:
            title_parts.append(
                f"zachowano {stats['retained_records']} rekordow w {stats['retained_cells']} komorkach"
                f"  (odrzucono {stats['dropped_sparse_records']} rzadkich)"
            )
        plt.title("\n".join(title_parts), fontsize=11)
        plt.tight_layout()

        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Saved static S2 partition map → %s", out_path)
        plt.close()
        return out_path

    def plot_level_distribution(
        self,
        partitioned_df: pd.DataFrame,
        partitioner: AdaptiveS2Partitioner,
        filename: str = "s2_level_distribution.png",
    ) -> Path:
        """Bar chart: number of cells and records per S2 level."""
        cell_col = partitioner.config.cell_id_column
        level_col = partitioner.config.cell_level_column

        if level_col not in partitioned_df.columns:
            raise ValueError(f"Missing column: {level_col}")

        per_level = (
            partitioned_df.groupby(level_col)
            .agg(records=(cell_col, "size"), cells=(cell_col, "nunique"))
            .reset_index()
            .sort_values(level_col)
        )

        unique_levels = per_level[level_col].tolist()
        level_color = self._build_level_color_map(unique_levels)
        colors = [level_color[lvl] for lvl in unique_levels]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Adaptacyjny podzial S2 - rozklad poziomow", fontsize=13)

        axes[0].bar(per_level[level_col].astype(str), per_level["cells"], color=colors)
        axes[0].set_xlabel("Poziom S2")
        axes[0].set_ylabel("Liczba komorek")
        axes[0].set_title("Komorki na poziom")
        axes[0].grid(axis="y", alpha=0.4)

        axes[1].bar(per_level[level_col].astype(str), per_level["records"], color=colors)
        axes[1].set_xlabel("Poziom S2")
        axes[1].set_ylabel("Liczba rekordow")
        axes[1].set_title("Rekordy na poziom")
        axes[1].grid(axis="y", alpha=0.4)

        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Saved level distribution chart → %s", out_path)
        plt.close()
        return out_path

    @staticmethod
    def _build_level_color_map(levels: List[int]) -> Dict[int, str]:
        if not levels:
            return {}
        cmap = plt.get_cmap("tab10", max(len(levels), 1))
        return {lvl: mcolors.to_hex(cmap(i)) for i, lvl in enumerate(levels)}

    @staticmethod
    def _build_folium_legend(level_color: Dict[int, str]) -> str:
        items = "".join(
            f'<li><span style="background:{c};width:14px;height:14px;'
            f'display:inline-block;margin-right:6px;border-radius:2px;"></span>'
            f'Poziom {lvl}</li>'
            for lvl, c in sorted(level_color.items())
        )
        return (
            '<div style="position:fixed;bottom:30px;left:30px;z-index:9999;'
            'background:white;padding:10px 14px;border-radius:6px;'
            'box-shadow:0 2px 6px rgba(0,0,0,.3);font-size:13px;">'
            "<b>Poziom S2</b><ul style='list-style:none;padding:4px 0 0 0;margin:0;'>"
            + items
            + "</ul></div>"
        )
