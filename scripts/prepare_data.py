"""Junta os 24 CSV mensais num único Parquet filtrado e com a variável-alvo."""

from pathlib import Path

from pipeline.data import load_raw

RAW = Path("data/raw")
OUT = Path("data/processed/flights.parquet")

paths = sorted(RAW.glob("*.csv"))
assert len(paths) == 24, f"esperava 24 CSV em {RAW}, encontrei {len(paths)}"
df = load_raw(paths)
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUT, index=False)
print(f"{len(df):,} voos -> {OUT}")
