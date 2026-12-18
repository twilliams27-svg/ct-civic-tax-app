import io
import os
from pathlib import Path
import pandas as pd
import requests

TARGET_STATE = "CT"
TARGET_ZIP = "06608"
IRS_DATA_SOURCES = [
    ("https://www.irs.gov/pub/irs-soi/21zpallagi.csv", 2021),
    ("https://www.irs.gov/pub/irs-soi/20zpallagi.csv", 2020),
]
PROCESSED_DATA_PATH = Path("data/processed/01_cleaned_tax_data.csv")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
}

#IRS SOI definitions:
#N1 = Number of returns
#N59660 = Number of returns with Earned Income Credit (EITC)
#A59660 = Earned Income Credit amount ($ in thousands)
#PREP = Number of returns with paid preparer signature
CORE_REQUIRED_COLS = {"STATE", "ZIPCODE", "AGI_STUB", "N1", "N59660", "PREP"}
OPTIONAL_COLS = {"A59660"}
ALL_TARGET_COLS = CORE_REQUIRED_COLS | OPTIONAL_COLS

def fetch_and_process_irs_data(target_state: str = TARGET_STATE):
    print(f"Initializing IRS SOI Data Intake for State: {target_state}")

    df_raw = None
    source_tax_year = None

    for url, tax_year in IRS_DATA_SOURCES:
        print(f"Attempting download from ({tax_year}): {url}")
        try:
            res = requests.get(url, headers=HEADERS, timeout=60)
            if res.status_code == 200:
                buffer = io.BytesIO(res.content)
                preview = pd.read_csv(buffer, nrows=2)
                available_cols = {c.upper() for c in preview.columns}

                missing_core = sorted(CORE_REQUIRED_COLS - available_cols)
                if missing_core:
                    raise ValueError(
                        f"IRS file ({tax_year}) is missing required columns: {missing_core}"
                    )

                use_cols = {c for c in available_cols if c in ALL_TARGET_COLS}
                buffer.seek(0)
                df_raw = pd.read_csv(
                    buffer,
                    usecols=lambda col: col.upper() in use_cols,
                    dtype={"ZIPCODE": str},
                    low_memory=False,
                )
                df_raw.columns = [c.upper() for c in df_raw.columns]
                source_tax_year = tax_year
                print(
                    f"Download successful! Tax Year: {source_tax_year}, Raw Shape: {df_raw.shape}"
                )
                break
        except ValueError:
            raise
        except Exception as e:
            print(f"Download attempt failed for {tax_year}: {e}")

    if df_raw is None:
        raise RuntimeError("Failed to fetch IRS dataset from configured URLs.")

    df_raw["ZIPCODE"] = df_raw["ZIPCODE"].fillna("").astype(str).str.strip().str.zfill(5)

    df_state = df_raw[
        (df_raw["STATE"] == target_state) & (df_raw["AGI_STUB"] > 0)
    ].copy()
    df_state = df_state[~df_state["ZIPCODE"].isin(["00000", "99999"])].copy()

    if "N59660" not in df_state.columns:
        raise ValueError(
            "IRS dataset is missing N59660 (EITC returns). Cannot calculate EITC metrics reliably."
        )

    df_state["eitc_returns_raw"] = df_state["N59660"]
    df_state["eitc_amount_raw"] = (
        df_state["A59660"] if "A59660" in df_state.columns else 0
    )

    metric_cols = ["N1", "eitc_returns_raw", "eitc_amount_raw", "PREP"]
    for col in metric_cols:
        df_state[col] = pd.to_numeric(df_state[col], errors="coerce").fillna(0)

    print("[*] Aggregating AGI brackets by ZIP code...")
    df_grouped = (
        df_state.groupby(["STATE", "ZIPCODE"], as_index=False)[metric_cols].sum()
    )

    df_clean = df_grouped.rename(
        columns={
            "STATE": "state",
            "ZIPCODE": "zip_code",
            "N1": "total_returns",
            "eitc_returns_raw": "eitc_returns",
            "eitc_amount_raw": "eitc_amount_thousands",
            "PREP": "paid_prep_returns",
        }
    )
    df_clean["irs_tax_year"] = source_tax_year

    df_clean["paid_preparer_share"] = (
        df_clean["paid_prep_returns"]
        / df_clean["total_returns"].replace(0, pd.NA)
    ).fillna(0)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    print(
        f"Step 1 Complete (Tax Year {source_tax_year}). Active ZIP Count: N = {len(df_clean)}"
    )

    sample = df_clean[df_clean["zip_code"] == TARGET_ZIP]
    if not sample.empty:
        print(f"\n--- Target ZIP ({TARGET_ZIP}) Snapshot ---")
        print(
            sample[
                [
                    "zip_code",
                    "irs_tax_year",
                    "total_returns",
                    "eitc_returns",
                    "paid_prep_returns",
                    "paid_preparer_share",
                ]
            ].to_string(index=False)
        )

if __name__ == "__main__":
    fetch_and_process_irs_data()