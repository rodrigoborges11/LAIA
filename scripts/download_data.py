import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
RAW = Path("data/raw")

RAW.mkdir(parents=True, exist_ok=True)
for y in (2022, 2023):
    for m in range(1, 13):
        csv_path = RAW / f"{y}_{m}.csv"
        if csv_path.exists():
            continue
        zip_path = RAW / f"{y}_{m}.zip"
        if not zip_path.exists():
            print(f"A descarregar {y}-{m:02d}...")
            tmp = zip_path.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(y=y, m=m), tmp)
            tmp.rename(zip_path)
        with zipfile.ZipFile(zip_path) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(name) as src, open(csv_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        zip_path.unlink()
