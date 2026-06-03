import matplotlib.pyplot as plt
import pandas as pd


def plot_country_counts(country_counts: pd.Series, top_n: int = 10):
    top_counts = country_counts.sort_values(ascending=False).head(top_n)

    top_counts.plot(kind='bar', figsize=(10, 6), color='skyblue', edgecolor='black')
    plt.title(f"Top {top_n} najczestszych krajow")
    plt.xlabel("Kraj")
    plt.ylabel("Liczba obrazow")
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    plt.show()


def plot_continent_counts(continent_counts: pd.Series) -> None:
    continent_counts.plot(kind="bar", figsize=(10, 6), color="#34d399", edgecolor="black")
    plt.title("Liczba rekordow na kontynent")
    plt.xlabel("Kontynent")
    plt.ylabel("Liczba rekordow")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()


def plot_top_countries_by_continent(
    continent_country_counts: dict[str, pd.Series],
    top_n: int = 10,
) -> None:
    if not continent_country_counts:
        raise ValueError("No continent-country data to plot")

    continents = [
        c for c in [
            "Africa",
            "Antarctica",
            "Asia",
            "Europe",
            "North America",
            "Oceania",
            "South America",
            "Unknown",
        ]
        if c in continent_country_counts
    ]

    n = len(continents)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.8 * rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, continent in enumerate(continents):
        ax = axes_flat[i]
        top_counts = continent_country_counts[continent].head(top_n)
        top_counts.plot(kind="bar", ax=ax, color="#60a5fa", edgecolor="black")
        ax.set_title(f"{continent} - Top {top_n}")
        ax.set_xlabel("Country")
        ax.set_ylabel("Image count")
        ax.tick_params(axis="x", rotation=35)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Top countries by continent", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()