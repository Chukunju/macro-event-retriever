
# Import Pandas for reading, analysing and manipulating datasets
import pandas as pd

# Import project configuration
# It contains the location of our raw data directory
from src import config


# -------------------- LOAD DATASETS --------------------

# Read the previously saved CPI Parquet file
cpi = pd.read_parquet(config.RAW_DIR / "cpi_releases.parquet")

# Read the previously saved Federal Funds Rate Parquet file
fed = pd.read_parquet(config.RAW_DIR / "fed_target.parquet")

# Read the previously saved market prices Parquet file
mkt = pd.read_parquet(config.RAW_DIR / "market_prices.parquet")


# ==================== CPI CHECKS ====================

# Print a heading for CPI analysis
print("== CPI ==")

# Find the minimum and maximum monthly inflation percentages
# round(value, 2) rounds the result to two decimal places
print(
    "mom_pct min/max:",
    round(cpi.mom_pct.min(), 2),
    round(cpi.mom_pct.max(), 2)
)


# Generate a complete sequence of months
# Starting from the earliest CPI reference month
# Ending at the latest CPI reference month
# freq="M" means monthly frequency
months = pd.period_range(
    cpi.ref_month.min(),
    cpi.ref_month.max(),
    freq="M"
)

# Find months that exist in the expected monthly sequence
# but are missing from our actual CPI dataset
# .dt.to_period("M") converts dates into monthly periods
# set() allows us to compare the two collections of months
missing = sorted(
    set(months) -
    set(cpi.ref_month.dt.to_period("M"))
)

# Display the missing CPI observation months
print("missing months:", [str(m) for m in missing])


# Calculate the number of days between:
# The beginning of the CPI reference month
# and the actual CPI release date
lag = (cpi.release_date - cpi.ref_month).dt.days

# Display the minimum, median and maximum release delays
# This helps us understand how long CPI data takes to be released
print(
    "days from ref month start to release (min/median/max):",
    lag.min(),
    lag.median(),
    lag.max()
)


# Check whether CPI release dates fall on weekends
# dayofweek returns:
# Monday = 0, Tuesday = 1, ..., Saturday = 5, Sunday = 6
# >= 5 identifies Saturday and Sunday
# sum() counts how many weekend releases exist
print(
    "weekend release dates:",
    int((cpi.release_date.dt.dayofweek >= 5).sum())
)


# Find the three months with the highest monthly inflation
# nlargest(3, "mom_pct") selects the three largest values
print("3 hottest:")

# Display only the release date and monthly inflation percentage
# to_string(index=False) hides the row index
print(
    cpi.nlargest(3, "mom_pct")[
        ["release_date", "mom_pct"]
    ].to_string(index=False)
)


# Find the three months with the lowest monthly inflation
# nsmallest(3, "mom_pct") selects the three smallest values
print("3 coldest:")

# Display their release dates and monthly inflation percentages
print(
    cpi.nsmallest(3, "mom_pct")[
        ["release_date", "mom_pct"]
    ].to_string(index=False)
)


# ==================== FEDERAL FUNDS RATE CHECKS ====================

# Print a heading for Federal Funds Rate analysis
print("\n== FED ==")


# Calculate the difference between consecutive target-rate observations
# diff() subtracts the previous row's rate from the current row's rate
# fillna(0) replaces the first missing difference with zero
# != 0 identifies dates when the interest rate changed
# fed[...] keeps only those rows
chg = fed[
    fed.target_rate.diff().fillna(0) != 0
]


# Display the number of rate-change observations
# Also display the minimum and maximum target rates
print(
    "rate-change days:",
    len(chg),
    "| target min/max:",
    fed.target_rate.min(),
    fed.target_rate.max()
)


# ==================== MARKET DATA CHECKS ====================

# Print a heading for market data analysis
print("\n== MARKET ==")


# Set the date column as the DataFrame index
# agg(["min", "max"]) calculates minimum and maximum values
# for every numerical market column
# round(2) rounds the results to two decimal places
# to_string() displays the result as text
print(
    mkt.set_index("date")
    .agg(["min", "max"])
    .round(2)
    .to_string()
)


# Iterate through the four selected market indicators
# SPY, US10Y, DXY and GOLD
for c in ["SPY", "US10Y", "DXY", "GOLD"]:

    # Find the first date on which the current market column
    # contains a valid (non-missing) value
    first_date = mkt.loc[
        mkt[c].notna(), "date"
    ].min()

    # Select observations from the first valid date onwards
    # Count how many values are missing during that period
    # int() converts the missing-value count into an integer
    print(
        c,
        "first valid date:",
        first_date.date(),
        "| NaNs after that:",
        int(
            mkt.loc[
                mkt.date >= first_date, c
            ].isna().sum()
        )
    )


# ==================== CPI AND MARKET DATE ALIGNMENT ====================

# Create a set of all dates on which SPY has a valid price
# These dates represent the available SPY trading dates
trading = set(
    mkt.loc[mkt.SPY.notna(), "date"]
)


# Find CPI release dates that do not appear in the SPY trading dates
# ~ reverses the Boolean condition
# isin() checks whether each CPI release date exists in trading
off = cpi[
    ~cpi.release_date.isin(trading)
]


# Display the number of CPI release dates that are not SPY trading days
print(
    "\nCPI release dates that are NOT SPY trading days:",
    len(off)
)


# Display the first ten CPI release dates that are not SPY trading days
print(
    off[["release_date"]]
    .head(10)
    .to_string(index=False)
)

