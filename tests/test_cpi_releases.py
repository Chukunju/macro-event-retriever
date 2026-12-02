
# Import Pandas for creating and manipulating DataFrames
import pandas as pd

# Import the function we want to test
from src.ingest.fred import build_cpi_releases


# Define a test function
# pytest automatically discovers functions whose names start with test_
def test_uses_first_release_and_prior_as_known():

    # Create a sample DataFrame containing CPI release information
    # This is test data; we don't need to call the actual FRED API
    raw = pd.DataFrame({

        # Observation months to which the CPI values belong
        "date": [
            "2024-01-01",
            "2024-02-01",
            "2024-01-01"
        ],

        # Dates when these CPI values became available
        "realtime_start": [
            "2024-02-10",
            "2024-03-10",
            "2024-03-10"
        ],

        # Corresponding CPI values
        "value": [
            100.0,
            101.0,
            100.5
        ],
    })

    # Pass the sample data to our actual CPI processing function
    # Store the processed result in the variable out
    out = build_cpi_releases(raw)

    # Filter the output to find the February 2024 observation
    # Select the first matching row using iloc[0]
    feb = out[out.ref_month == "2024-02-01"].iloc[0]

    # Check whether February's release date is March 10, 2024
    # This confirms that the correct release date was selected
    assert feb.release_date == pd.Timestamp("2024-03-10")

    # Check whether February's CPI value is 101.0
    # This confirms that the current CPI value is correct
    assert feb.value == 101.0

    # Check whether the previous CPI value is 100.5
    # This confirms that the latest January revision available
    # by March 10 was selected instead of the original 100.0
    assert feb.prior_value == 100.5

    # Calculate the expected month-over-month inflation percentage
    # Compare it with the function's calculated mom_pct
    # round(..., 3) compares values up to three decimal places
    assert round(feb.mom_pct, 3) == round(
        (101 / 100.5 - 1) * 100, 3
    )


def test_unpublished_month_is_dropped():
    raw = pd.DataFrame({
        "date": ["2025-09-01", "2025-10-01", "2025-11-01", "2025-12-01"],
        "realtime_start": ["2025-10-24", "2025-12-18", "2025-12-18", "2026-01-13"],
        "value": [324.368, float("nan"), 325.031, 326.03],
    })
    out = build_cpi_releases(raw)
    months = set(out.ref_month.dt.strftime("%Y-%m"))
    assert "2025-10" not in months
    assert "2025-11" not in months
    assert out.value.notna().all()
