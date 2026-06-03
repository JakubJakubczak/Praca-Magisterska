import pandas as pd
from src.config import setup_logger

logger = setup_logger()


_CONTINENT_CODE_TO_NAME = {
    "AF": "Africa",
    "AN": "Antarctica",
    "AS": "Asia",
    "EU": "Europe",
    "NA": "North America",
    "OC": "Oceania",
    "SA": "South America",
}

def count_images_per_country(metadata: pd.DataFrame) -> pd.Series:
    country_counts = metadata['country'].value_counts()
    logger.info(country_counts)

    return country_counts


def add_continent_column(metadata: pd.DataFrame) -> pd.DataFrame:
    if "country" not in metadata.columns:
        raise ValueError("Column 'country' not found in metadata")

    try:
        import pycountry_convert as pc
    except ImportError as exc:
        raise ImportError(
            "pycountry-convert is required for continent grouping. Install: pip install pycountry-convert"
        ) from exc

    def map_country_to_continent(country_code: object) -> str:
        if pd.isna(country_code):
            return "Unknown"

        code = str(country_code).strip().upper()
        if len(code) != 2:
            return "Unknown"

        try:
            continent_code = pc.country_alpha2_to_continent_code(code)
            return _CONTINENT_CODE_TO_NAME.get(continent_code, "Unknown")
        except Exception:
            return "Unknown"

    with_continent = metadata.copy()
    with_continent["continent"] = with_continent["country"].map(map_country_to_continent)
    return with_continent


def count_images_per_country_by_continent(metadata: pd.DataFrame) -> dict[str, pd.Series]:
    with_continent = add_continent_column(metadata)
    grouped = with_continent.groupby("continent")["country"].value_counts()

    result: dict[str, pd.Series] = {}
    for continent in sorted(with_continent["continent"].dropna().unique().tolist()):
        if continent not in grouped.index.get_level_values(0):
            continue
        result[continent] = grouped[continent].sort_values(ascending=False)

    return result


def count_images_per_continent(metadata: pd.DataFrame) -> pd.Series:
    with_continent = add_continent_column(metadata)
    continent_counts = with_continent["continent"].value_counts().sort_values(ascending=False)
    logger.info(continent_counts)
    return continent_counts


