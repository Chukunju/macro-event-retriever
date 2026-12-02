
# Import the project configuration file
# It contains settings such as API keys, directories and start dates
from src import config

# Import the function that fetches and processes CPI release data
from src.ingest.fred import fetch_cpi_releases, fetch_fed_target

# Import the function that fetches financial market prices
from src.ingest.market import fetch_market


# Create the raw data directory if it does not already exist
# parents=True creates any missing parent directories
# exist_ok=True prevents an error if the directory already exists
config.RAW_DIR.mkdir(parents=True, exist_ok=True)


# -------------------- CPI DATA --------------------

# Display a message so we know which operation is running
print("Fetching CPI releases from ALFRED (can take ~30s)...")

# Call the CPI fetching function
# It downloads CPI release history and calculates monthly inflation
cpi = fetch_cpi_releases()

# Save the CPI DataFrame as a Parquet file
# The file will be saved inside the RAW_DIR directory
# index=False prevents Pandas from saving the DataFrame index
cpi.to_parquet(config.RAW_DIR / "cpi_releases.parquet", index=False)

# Display the number of CPI records and the earliest/latest release dates
# len(cpi) gives the total number of rows
# min() finds the earliest release date
# max() finds the latest release date
# date() extracts only the date portion
print(
    f"  {len(cpi)} CPI releases, "
    f"{cpi.release_date.min().date()} -> "
    f"{cpi.release_date.max().date()}"
)

# Display the last three CPI records
# tail(3) selects the last three rows
# to_string(index=False) displays them without row indices
print(cpi.tail(3).to_string(index=False))


# -------------------- FEDERAL FUNDS RATE --------------------

# Display a message indicating that Fed target data is being fetched
print("Fetching Fed funds target...")

# Fetch historical Federal Funds Target Rate data
fed = fetch_fed_target()

# Save the Federal Funds Rate dataset as a Parquet file
fed.to_parquet(config.RAW_DIR / "fed_target.parquet", index=False)

# Display the number of daily observations
# Also display the latest available target rate
# iloc[-1] selects the last row's target_rate value
print(
    f"  {len(fed)} daily rows, "
    f"latest target {fed.target_rate.iloc[-1]}%"
)


# -------------------- MARKET DATA --------------------

# Display a message indicating that market prices are being fetched
print("Fetching market prices...")

# Fetch historical financial market prices from Yahoo Finance
mkt = fetch_market()

# Save the market price dataset as a Parquet file
mkt.to_parquet(config.RAW_DIR / "market_prices.parquet", index=False)

# Display the number of market data rows
# Also display all column names except the date column
# List comprehension filters out the date column
print(
    f"  {len(mkt)} rows, "
    f"columns: {[c for c in mkt.columns if c != 'date']}"
)

# Remove rows containing at least one missing value
# Select the last two complete rows
# Display them without row indices
print(mkt.dropna().tail(2).to_string(index=False))


# -------------------- COMPLETION --------------------

# Display a final message indicating that data collection is complete
print("\nDone. Files in data/raw/")
