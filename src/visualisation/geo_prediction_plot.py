import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


class GeoPredictionPlotter:
    def __init__(self, num_visualizations: int = 3):
        self.num_visualizations = num_visualizations

    def plot_single(
        self,
        image,
        true_lat: float,
        true_lon: float,
        pred_lat: float,
        pred_lon: float,
        title: str | None = None,
    ):
        fig = plt.figure(figsize=(14, 6))

        ax_img = fig.add_subplot(1, 2, 1)
        ax_img.imshow(image)
        ax_img.axis("off")
        ax_img.set_title("Obraz wejsciowy")

        ax_map = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        ax_map.set_global()
        ax_map.add_feature(cfeature.LAND, alpha=0.3)
        ax_map.add_feature(cfeature.OCEAN, alpha=0.2)
        ax_map.add_feature(cfeature.COASTLINE)
        ax_map.add_feature(cfeature.BORDERS, linewidth=0.5)

        ax_map.scatter(
            true_lon,
            true_lat,
            color="green",
            s=80,
            marker="o",
            label="Rzeczywista lokalizacja",
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

        ax_map.scatter(
            pred_lon,
            pred_lat,
            color="red",
            s=80,
            marker="x",
            label="Predykcja",
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

        ax_map.plot(
            [true_lon, pred_lon],
            [true_lat, pred_lat],
            linestyle="--",
            color="black",
            linewidth=1,
            transform=ccrs.PlateCarree(),
            label="Linia bledu",
        )

        ax_map.legend(loc="lower left")

        if title:
            fig.suptitle(title, fontsize=14)

        plt.tight_layout()
        plt.show()

    def visualize_from_dataset(self, model, test_ds):
        n_visualized = 0

        for images, coords in test_ds:
            preds = model.predict(images, verbose=0)

            for i in range(len(images)):
                image = images[i]
                true_lat, true_lon = coords[i].numpy()
                pred_lat, pred_lon = preds[i]

                self.plot_single(
                    image=image,
                    true_lat=true_lat,
                    true_lon=true_lon,
                    pred_lat=pred_lat,
                    pred_lon=pred_lon,
                    title=f"Predykcja modelu {n_visualized + 1}",
                )

                n_visualized += 1
                if n_visualized >= self.num_visualizations:
                    return
