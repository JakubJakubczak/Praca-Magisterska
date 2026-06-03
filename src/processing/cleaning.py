from dataclasses import dataclass
import pandas as pd


@dataclass
class MetadataCleaner:
    def __init__(self, required_columns: list[str]):
        self.required_columns = required_columns


    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates(subset=["id"])
        df = df[self.required_columns]
        df = df.dropna(subset=["id", "latitude", "longitude"])

        df["id"] = df["id"].astype(int)

        return df