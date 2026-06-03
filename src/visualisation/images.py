import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from pathlib import Path

def visualize_clusters_images(df: pd.DataFrame, n_per_cluster: int = 2):
    clusters = sorted(df.cluster.unique())

    for cluster_id in clusters:
        cluster_df = df[df.cluster == cluster_id]
        selected_paths = cluster_df.image_path.values[:n_per_cluster]

        fig, axes = plt.subplots(
            1,
            n_per_cluster,
            figsize=(6 * n_per_cluster, 6)
        )

        if n_per_cluster == 1:
            axes = [axes]

        for i, img_path in enumerate(selected_paths):
            img = Image.open(img_path)
            axes[i].imshow(img)
            axes[i].axis("off")
            axes[i].set_title(
                f"Klaster {cluster_id}\n{Path(img_path).name}",
                fontsize=12
            )

        plt.suptitle(f"Klaster {cluster_id}", fontsize=16)
        plt.tight_layout()

        plt.show(block=False)

    plt.show()