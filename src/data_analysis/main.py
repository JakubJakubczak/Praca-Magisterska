import pandas as pd
from src.consts import SAMPLE_OUTPUT_PATH
from src.data_analysis.data_statistics import (
	count_images_per_country,
	count_images_per_continent,
	count_images_per_country_by_continent,
)
from src.data_analysis.data_plots import (
	plot_continent_counts,
	plot_country_counts,
	plot_top_countries_by_continent,
)
from src.config import setup_logger

logger = setup_logger()

metadata = pd.read_csv(SAMPLE_OUTPUT_PATH)

country_counts = count_images_per_country(metadata)
plot_country_counts(country_counts, top_n=10)

continent_counts = count_images_per_continent(metadata)
plot_continent_counts(continent_counts)

continent_country_counts = count_images_per_country_by_continent(metadata)
plot_top_countries_by_continent(continent_country_counts, top_n=10)