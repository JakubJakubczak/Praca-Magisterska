import folium
import pandas as pd
from folium.plugins import Fullscreen, HeatMap, MiniMap

from src.consts import SAMPLE_OUTPUT_PATH

OUTPUT_FILE = "images_heatmap.html"
ROUND_DECIMALS = 3  # ~100 m precision; helps merge near-identical points.


def build_heatmap() -> None:
	df = pd.read_csv(SAMPLE_OUTPUT_PATH)

	# Keep only valid coordinates.
	df = df.dropna(subset=["latitude", "longitude"]).copy()
	df = df[
		df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
	]

	if df.empty:
		raise ValueError("No valid coordinates available for heatmap.")

	center_lat = float(df["latitude"].mean())
	center_lon = float(df["longitude"].mean())

	m = folium.Map(
		location=[center_lat, center_lon],
		zoom_start=2,
		tiles="CartoDB positron",
		control_scale=True,
	)

	Fullscreen(position="topright").add_to(m)
	MiniMap(toggle_display=True).add_to(m)

	# Aggregate dense points to avoid overplotting and improve performance.
	grouped = (
		df.assign(
			lat_r=df["latitude"].round(ROUND_DECIMALS),
			lon_r=df["longitude"].round(ROUND_DECIMALS),
		)
		.groupby(["lat_r", "lon_r"], as_index=False)
		.size()
	)

	max_count = float(grouped["size"].max())
	heat_data = [
		[row.lat_r, row.lon_r, float(row.size) / max_count]
		for row in grouped.itertuples(index=False)
	]

	HeatMap(
		heat_data,
		radius=10,
		blur=14,
		min_opacity=0.25,
		max_zoom=6,
		gradient={0.2: "#2c7bb6", 0.4: "#abd9e9", 0.6: "#fdae61", 0.85: "#d7191c"},
		name="Density heatmap",
	).add_to(m)

	folium.LayerControl(collapsed=False).add_to(m)
	m.save(OUTPUT_FILE)

	print(f"Saved heatmap: {OUTPUT_FILE}")
	print(f"Input points: {len(df)}")
	print(f"Aggregated points: {len(grouped)}")


if __name__ == "__main__":
	build_heatmap()
