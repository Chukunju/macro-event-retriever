
import pandas as pd
import yfinance as yf
from src import config


# Fetches historical market data and returns it as a DataFrame
def fetch_market() -> pd.DataFrame:

    # Get all ticker symbols from the MARKET_TICKERS dictionary
    # Example: ["SPY", "GLD", "DX-Y.NYB", "^VIX"]
    tickers = list(config.MARKET_TICKERS.values())

    # Download historical stock/market data from Yahoo Finance
    # tickers: List of financial instruments to download
    # start: Starting date for historical data
    # auto_adjust=True: Adjust prices for dividends and stock splits
    # progress=False: Disable the download progress bar
    # ["Close"]: Extract only the adjusted closing prices
    px = yf.download(
        tickers,
        start=config.START_DATE,
        auto_adjust=True,
        progress=False
    )["Close"]

    # Reverse the MARKET_TICKERS dictionary
    # Original: {"sp500": "SPY", "gold": "GLD"}
    # Result:   {"SPY": "sp500", "GLD": "gold"}
    # This allows us to rename ticker symbols into meaningful column names
    rename = {v: k for k, v in config.MARKET_TICKERS.items()}

    # Rename the DataFrame columns using the reversed dictionary
    # Sort the rows chronologically by date
    px = px.rename(columns=rename).sort_index()

    # Convert the DataFrame index into Pandas datetime format
    # tz_localize(None) removes timezone information if present
    # This ensures that dates are timezone-naive
    px.index = pd.to_datetime(px.index).tz_localize(None)

    # Rename the index to "date"
    # Convert the date index into a normal DataFrame column
    # Return the cleaned market dataset
    return px.rename_axis("date").reset_index()
