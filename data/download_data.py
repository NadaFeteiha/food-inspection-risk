"""Download the King County food inspection data used in this project.

Source: King County Open Data, "Food Establishment Inspection Data"
(dataset r878-4sxa), https://data.kingcounty.gov/d/r878-4sxa

The repository already includes the export used in this project
(data/raw/food_inspections_2026-12-16.csv.gz). Run this script only to get
a newer copy:  python data/download_data.py
"""
from datetime import date
from pathlib import Path

import pandas as pd

URL = "https://data.kingcounty.gov/resource/r878-4sxa.csv?$limit=500000"


def main() -> None:
    out = Path(__file__).resolve().parent / "raw" / f"food_inspections_{date.today()}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(URL, dtype=str)
    df.to_csv(out, index=False, compression="gzip")
    print(f"saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
