import folium
import pandas as pd
from folium.plugins import Fullscreen, MiniMap

from src.consts import SAMPLE_OUTPUT_PATH

OUTPUT_HTML = "images_map.html"


def _load_valid_points() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_OUTPUT_PATH)

    # Keep only valid points for robust rendering.
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    df = df[
        df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
    ]
    if df.empty:
        raise ValueError("No valid coordinates found in input CSV.")

    return df


def build_points_map() -> None:
    df = _load_valid_points()

    center_lat = float(df["latitude"].mean())
    center_lon = float(df["longitude"].mean())

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=2,
        tiles="CartoDB positron",
        control_scale=True,
        prefer_canvas=True,
    )

    Fullscreen(position="topright").add_to(m)
    MiniMap(toggle_display=True).add_to(m)

    has_country = "country" in df.columns
    has_city = "city" in df.columns
    has_id = "id" in df.columns

    points_layer = folium.FeatureGroup(name="Punkty", show=True)

    # Raw points only: tiny radius + alpha keeps dense regions readable.
    for row in df.itertuples(index=False):
        popup_parts = []
        if has_id:
            popup_parts.append(f"id: {getattr(row, 'id')}")
        if has_country and pd.notna(getattr(row, "country")):
            popup_parts.append(f"country: {getattr(row, 'country')}")
        if has_city and pd.notna(getattr(row, "city")):
            popup_parts.append(f"city: {getattr(row, 'city')}")

        popup = "<br>".join(popup_parts) if popup_parts else "point"

        folium.CircleMarker(
            location=[getattr(row, "latitude"), getattr(row, "longitude")],
            radius=1,
            color="#0b7285",
            fill=True,
            fill_color="#0b7285",
            fill_opacity=0.18,
            weight=0,
            popup=popup,
        ).add_to(points_layer)

    points_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(OUTPUT_HTML)

    print(f"Saved map: {OUTPUT_HTML}")
    print(f"Total valid points: {len(df)}")


if __name__ == "__main__":
    build_points_map()
