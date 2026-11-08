"""EDA rápida dos dados filtrados."""

import pandas as pd

from pipeline.data import temporal_split

df = pd.read_parquet("data/processed/flights.parquet")

print(f"Voos: {len(df):,}")
print(f"Memória: {df.memory_usage(deep=True).sum() / 2**20:,.0f} MiB")
print(f"Bytes por linha: {df.memory_usage(deep=True).sum() / len(df):.0f}")

print("\nClasses (%):")
print((df["target"].value_counts(normalize=True) * 100).round(2))
print("\nClasses por ano (%):")
print(pd.crosstab(df["FL_DATE"].dt.year, df["target"], normalize="index").round(4))

for name, part in zip(("treino", "validação", "teste"), temporal_split(df)):
    print(f"{name}: {len(part):,}")

print("\nValores em falta:")
print(df.isna().sum()[lambda s: s > 0])
print("\nCardinalidade das categóricas:")
print(df.select_dtypes("category").nunique())
