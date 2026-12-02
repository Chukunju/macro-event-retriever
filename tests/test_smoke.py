from src import config

def test_config_paths():
    assert config.ROOT.exists()
    assert "SPY" in config.MARKET_TICKERS
