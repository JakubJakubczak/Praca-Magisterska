from huggingface_hub import hf_hub_download
import os
import zipfile

IMAGE_SUBSET_PATH = "osv5m_subset"
os.makedirs(IMAGE_SUBSET_PATH, exist_ok=True)

zip_files = ["images/train/03.zip"]

for zfile in zip_files:
    hf_hub_download(
        repo_id="osv5m/osv5m",
        filename=zfile,
        repo_type="dataset",
        local_dir="osv5m_subset"
    )

for root, _, files in os.walk(IMAGE_SUBSET_PATH):
    for f in files:
        if f.endswith(".zip"):
            path = os.path.join(root, f)
            with zipfile.ZipFile(path, "r") as zip_ref:
                zip_ref.extractall(root)
            os.remove(path)