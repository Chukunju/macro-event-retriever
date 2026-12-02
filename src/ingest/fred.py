
import pandas as pd
from fredapi import Fred
from src import config


# Creates and returns a connection to the FRED API
def _client() -> Fred:

    # Check whether the API key is missing or still contains placeholder text
    if not config.FRED_API_KEY or "your_" in config.FRED_API_KEY:

        # Stop execution and display an error if the API key is invalid
        raise RuntimeError("FRED_API_KEY missing. Add it to .env")

    # Create a FRED API client using our API key
    return Fred(api_key=config.FRED_API_KEY)


# Processes raw CPI release data and calculates monthly inflation
def build_cpi_releases(all_releases: pd.DataFrame) -> pd.DataFrame:

    # Create a copy so that the original DataFrame remains unchanged
    df = all_releases.copy()

    # Convert the date column into Pandas datetime format
    df["date"] = pd.to_datetime(df["date"])

    # Convert the real-time release date into datetime format
    df["realtime_start"] = pd.to_datetime(df["realtime_start"])

    # Sort data first by observation date and then by release date
    df = df.sort_values(["date", "realtime_start"])
    df = df.dropna(subset=["value"])  # months the BLS never published

    # Group records having the same observation date
    # Select the first available release for each observation month
    # as_index=False keeps the date as a normal column
    first = df.groupby("date", as_index=False).first()

    # Create an empty list to store processed CPI records
    rows = []

    # Iterate through every row of the first-release DataFrame
    # _ represents the index, which we do not need
    # r represents the current row
    for _, r in first.iterrows():

        # Calculate the previous month's date
        # Example: March 2024 becomes February 2024
        prev_month = r["date"] - pd.DateOffset(months=1)

        # Find previous-month CPI records that were available
        # on or before the current month's first release date
        # & means both conditions must be true
        known = df[
            (df["date"] == prev_month) &
            (df["realtime_start"] <= r["realtime_start"])
        ]

        # If matching records exist, select the latest available CPI value
        # Otherwise, assign None because previous-month data is unavailable
        prior = known["value"].iloc[-1] if len(known) else None

        # Store the current release information in a dictionary
        # Each dictionary will eventually become one row in the output
        rows.append({
            "release_date": r["realtime_start"],  # Date of the first release
            "ref_month": r["date"],                # Month the CPI represents
            "value": r["value"],                   # Current month's CPI
            "prior_value": prior,                  # Previous month's CPI
        })

    # Convert the list of dictionaries into a DataFrame
    # Remove rows where previous-month CPI is missing
    # Reset the index to start from zero
    out = pd.DataFrame(rows).dropna(
        subset=["prior_value"]
    ).reset_index(drop=True)

    # Calculate month-over-month CPI percentage change
    # Formula: ((Current CPI / Previous CPI) - 1) * 100
    out["mom_pct"] = (
        out["value"] / out["prior_value"] - 1
    ) * 100

    # Return the processed CPI dataset
    return out


# Fetches CPI release data directly from the FRED API
def fetch_cpi_releases() -> pd.DataFrame:

    # Create a connection to the FRED API
    fred = _client()

    # Download all historical CPI releases and revisions
    # FRED_SERIES["CPI"] contains the CPI series identifier
    raw = fred.get_series_all_releases(config.FRED_SERIES["CPI"])

    # Process the raw data and calculate monthly inflation
    out = build_cpi_releases(raw)

    # Keep only records whose release date is on or after START_DATE
    # Reset the index after filtering and return the result
    return out[
        out["release_date"] >= config.START_DATE
    ].reset_index(drop=True)


# Fetches and combines historical Federal Funds Target Rate data
def fetch_fed_target() -> pd.DataFrame:

    # Create a connection to the FRED API
    fred = _client()

    # Fetch the old Federal Funds Target Rate series
    # DFEDTAR represents the older single target-rate series
    # observation_start limits the downloaded data to START_DATE onwards
    old = fred.get_series(
        "DFEDTAR",
        observation_start=config.START_DATE
    )

    # Fetch the upper bound of the Federal Funds Target Range
    # DFEDTARU represents the upper target-rate bound
    new = fred.get_series(
        "DFEDTARU",
        observation_start=config.START_DATE
    )

    # Combine the two series:
    # Before December 16, 2008, use the old target-rate series
    # From December 16, 2008 onwards, use the new upper-bound series
    s = pd.concat([
        old[old.index < "2008-12-16"],
        new[new.index >= "2008-12-16"]
    ])

    # Remove duplicate dates, keeping the last occurrence
    # Sort observations chronologically by date
    # Remove rows containing missing values
    s = (
        s[~s.index.duplicated(keep="last")]
        .sort_index()
        .dropna()
    )

    # Rename the Series to target_rate
    # Rename its index to date
    # Convert the Series into a DataFrame
    # reset_index() turns the date index into a normal column
    return (
        s.rename("target_rate")
        .rename_axis("date")
        .reset_index()
    )
