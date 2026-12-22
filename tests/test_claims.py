from src.generation.claims import Claim, parse_structured, verify_claims

META = {
    "CPI-2000-01-14": {"SPY_d0_pct": 1.3578, "SPY_d5_pct": -3.2112, "US10Y_d0_bp": 5.6},
    "FOMC-2000-02-02": {"SPY_d0_pct": 0.0887, "US10Y_d0_bp": -1.9},
}
IDS = list(META)


def test_correct_claims_pass():
    claims = [Claim(event_id="CPI-2000-01-14", metric="SPY", window="d0", value=1.36),
              Claim(event_id="FOMC-2000-02-02", metric="US10Y", window="d0", value=-1.9)]
    assert verify_claims(claims, META, IDS) == []


def test_real_number_on_wrong_event_fails():
    # 1.36 is a real value, but it belongs to the CPI event, not the FOMC one
    c = Claim(event_id="FOMC-2000-02-02", metric="SPY", window="d0", value=1.36)
    assert len(verify_claims([c], META, IDS)) == 1


def test_wrong_sign_fails():
    c = Claim(event_id="CPI-2000-01-14", metric="SPY", window="d5", value=3.21)
    assert verify_claims([c], META, IDS)


def test_unretrieved_event_fails():
    c = Claim(event_id="CPI-2022-06-10", metric="SPY", window="d0", value=1.0)
    assert "not retrieved" in verify_claims([c], META, IDS)[0]


def test_missing_measurement_fails():
    c = Claim(event_id="FOMC-2000-02-02", metric="SPY", window="d20", value=1.0)
    assert "no such measurement" in verify_claims([c], META, IDS)[0]


def test_schema_rejects_bad_metric():
    ans, err = parse_structured('{"summary": "x", "claims": [{"event_id": "a", "metric": "VIX", "window": "d0", "value": 1}]}')
    assert ans is None and err


def test_schema_accepts_good_json():
    ans, err = parse_structured('{"summary": "x", "claims": [{"event_id": "CPI-2000-01-14", "metric": "SPY", "window": "d0", "value": 1.36}]}')
    assert err is None and ans.claims[0].value == 1.36

def test_schema_error_shows_how_the_response_began():
    ans, err = parse_structured("Sorry, I cannot do that.")
    assert ans is None and "began with" in err
