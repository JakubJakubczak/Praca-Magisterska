from huggingface_hub import hf_hub_download

csv_path = hf_hub_download(
    repo_id="osv5m/osv5m",
    filename="train.csv",
    repo_type="dataset",
    local_dir="osv5m"
)

print(f"Downloaded metadata to: {csv_path}")
