"""Gera as amostras de CI e de desenvolvimento (seed fixa, estratificadas)."""

from pathlib import Path

import pandas as pd

from pipeline.data import ci_sample, dev_sample

df = pd.read_parquet("data/processed/flights.parquet")

ci = ci_sample(df)
Path("tests/data").mkdir(parents=True, exist_ok=True)
ci.to_csv("tests/data/ci_sample.csv", index=False)
print(f"CI: {len(ci)} voos\n{ci['target'].value_counts()}")

dev = dev_sample(df)
dev.to_parquet("data/processed/dev_sample.parquet", index=False)
print(f"Dev: {len(dev):,} voos\n{dev['target'].value_counts(normalize=True)}")
