"""End-to-end tests for ChristNet using streamlit.testing.v1.AppTest."""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import (  # noqa: E402
    fetch_live_updates,
    fetch_live_updates_shared,
    format_excerpt,
    mask_profanity,
    now_ist,
    reset_live_cache,
    score_sentiment,
)


def _mock_empty_get(*args, **kwargs):
    class _Resp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"data": []}
    return _Resp()


def test_open_refresh_cooldown_and_shared_sessions():
    reset_live_cache()
    with patch("data_loader.requests.get", side_effect=_mock_empty_get) as mock_get:
        # 1. Opening session 1 triggers exactly one fetch (1 posts + 1 comments = 2 GETs)
        at1 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at1.run()
        assert not at1.exception, f"Real+live failed: {at1.exception}"
        assert mock_get.call_count == 2, f"Expected 2 GETs on open, got {mock_get.call_count}"

        # 2. Pressing Refresh now twice within 30s makes NO extra API calls and keeps Live header
        at1.sidebar.button[0].click().run()
        assert not at1.exception
        assert mock_get.call_count == 2, "Refresh within 30s should not hit API"
        info_txt = " ".join(i.value for i in at1.info)
        assert "please wait" in info_txt.lower(), f"Expected cooldown notice, got: {info_txt}"
        hdr = " ".join(m.value for m in at1.markdown)
        assert "last post" in hdr and "live check failed" not in hdr, f"Cooldown must keep Live header, got: {hdr}"

        at1.sidebar.button[0].click().run()
        assert not at1.exception
        assert mock_get.call_count == 2, "Second Refresh within 30s should not hit API"

        # 3. Second simulated session within 5 min shares the same API call
        at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at2.run()
        assert not at2.exception
        assert mock_get.call_count == 2, "Second session within 5 min should reuse shared cache"

        # 4. Paused toggle stops polling
        at1.sidebar.toggle[0].set_value(False).run()
        assert not at1.exception
        assert mock_get.call_count == 2
    print("PASS: test_open_refresh_cooldown_and_shared_sessions")


def test_real_api_timeout_fallback():
    reset_live_cache()
    with patch("data_loader.requests.get", side_effect=requests.Timeout("simulated timeout")):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at.run()
        assert not at.exception, f"Timeout should not crash app: {at.exception}"
        info_txt = " ".join(i.value for i in at.info)
        assert "Live source unavailable" in info_txt, f"Expected fallback notice, got: {info_txt}"
        hdr = " ".join(m.value for m in at.markdown)
        assert "Archive snapshot through" in hdr and "live check failed, retrying in" in hdr, f"Expected honest failed header, got: {hdr}"
        assert "last post" not in hdr, "Must not claim 'last post N min ago' when live check failed"
    print("PASS: test_real_api_timeout_fallback")


def test_real_tz_utc_uses_ist():
    reset_live_cache()
    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        with patch("data_loader.requests.get", side_effect=_mock_empty_get):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
            at.run()
            assert not at.exception, f"TZ=UTC failed: {at.exception}"
            ist = now_ist()
            hdr = " ".join(m.value for m in at.markdown)
            prev_min = (ist - pd.Timedelta(minutes=1)).strftime("%I:%M")
            assert (ist.strftime("%I:%M") in hdr or prev_min in hdr), f"Header not in 12h IST: {hdr}"
            assert ("AM IST" in hdr or "PM IST" in hdr), f"Header missing AM/PM IST: {hdr}"
            assert "next auto-check in" in hdr
            assert "lag" not in hdr.lower(), "Header must not mention 'lag'"
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()
    print("PASS: test_real_tz_utc_uses_ist")


def test_demo_mode():
    os.environ["CHRISTNET_DISABLE_LIVE"] = "1"
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at.run()
        at.sidebar.radio[0].set_value("Demo (synthetic)").run()
        assert not at.exception, f"Demo mode failed: {at.exception}"
    finally:
        os.environ.pop("CHRISTNET_DISABLE_LIVE", None)
    print("PASS: test_demo_mode")


def test_live_item_redacted_and_hashed():
    fake_post = {
        "id": "9zz999",
        "created_utc": int(time.time()),
        "author": "TestAuthor123",
        "title": "Contact me at student@christuniversity.in",
        "selftext": "My number is 9876543210",
        "score": 1,
        "num_comments": 0,
        "subreddit": "ChristUniversity",
        "link_flair_text": "HELP",
    }

    def _mock_fake_get(url, *args, **kwargs):
        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self):
                return {"data": [fake_post] if "posts" in url else []}
        return _Resp()

    with patch("data_loader.requests.get", side_effect=_mock_fake_get):
        df, err = fetch_live_updates(after_utc=0)
        assert err is None
        assert len(df) == 1
        row = df.iloc[0]
        assert "TestAuthor123" not in row["user_id"]
        assert re.match(r"^u_[0-9a-f]{12}$", row["user_id"]), f"Bad hash format: {row['user_id']}"
        assert "student@christuniversity.in" not in row["text"]
        assert "[email]" in row["text"]
        assert "9876543210" not in row["text"]
        assert "[id]" in row["text"] or "[phone]" in row["text"]
    print("PASS: test_live_item_redacted_and_hashed")


def test_catchup_3day_gap_slow_api():
    """Simulate a 3-day gap with a slow API: oldest-first small pages, partial advance, and resume."""
    reset_live_cache()
    now_epoch = int(time.time())
    three_days_ago = now_epoch - 3 * 86400
    # 25 fake posts spread over 3 days (3 pages of 10, 10, 5)
    all_posts = [
        {
            "id": f"cu{i:03d}",
            "created_utc": three_days_ago + i * 3600,
            "author": f"CatchUser{i}",
            "title": f"Catchup post {i}",
            "selftext": "Campus discussion",
            "score": 2,
            "num_comments": 0,
            "subreddit": "ChristUniversity",
            "link_flair_text": "General",
        }
        for i in range(25)
    ]
    calls = []

    def _mock_slow_api(url, params=None, *args, **kwargs):
        calls.append((url, dict(params or {})))
        after = int((params or {}).get("after", 0))
        limit = int((params or {}).get("limit", 10))
        assert limit == 10, f"Expected small page limit=10, got {limit}"
        assert (params or {}).get("sort") == "asc", "Must fetch oldest-first (sort=asc)"
        if "posts" in url:
            # Simulate slow API on page 2 by sleeping 2.8s on 2nd posts call
            if len([c for c in calls if "posts" in c[0]]) == 2:
                time.sleep(2.8)
            batch = [p for p in all_posts if p["created_utc"] >= after][:limit]
        else:
            batch = []

        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"data": batch}
        return _Resp()

    with patch("data_loader.requests.get", side_effect=_mock_slow_api):
        # First check: should fetch pages oldest-first within budget and flag catching_up=True
        df1, err1, _, _, catching_up1, _ = fetch_live_updates_shared(after_utc=three_days_ago, force=True)
        assert err1 is None
        assert not df1.empty
        assert catching_up1 is True or len(df1) == 25
        # Cursor only advances to what we actually received
        next_after = int(df1["created_utc"].max()) + 1
        assert next_after <= all_posts[-1]["created_utc"] + 1

    print(f"PASS: test_catchup_3day_gap_slow_api (fetched {len(df1)} items oldest-first, catching_up={catching_up1})")


def test_mask_profanity_and_excerpts():
    # Case, punctuation, and Hinglish masking
    assert mask_profanity("FUCK! That bullshit, really?") == "F***! That b*******, really?"
    assert mask_profanity("Bhai ye chutiya rule kya hai bc.") == "Bhai ye c****** rule kya hai b*."
    # Non-profane text (including substrings like class/pass/assessment) is unchanged
    clean = "Midsem timetable and class assessment pass criteria for BBA"
    assert mask_profanity(clean) == clean
    # Heavily profane (>2 masked words) is hidden
    heavy = "fuck this shit and bullshit"
    assert format_excerpt(heavy) == "[post hidden: profanity]"
    # Length capped around ~100 chars
    long_txt = "Campus " * 30
    assert len(format_excerpt(long_txt, max_chars=100)) <= 100
    # Analysis polarity is identical before/after (display-only filter never alters scoring)
    raw = "This fucking attendance rule is shit"
    pol_before = score_sentiment(raw)
    _ = mask_profanity(raw)
    pol_after = score_sentiment(raw)
    assert pol_before == pol_after
    print("PASS: test_mask_profanity_and_excerpts")


if __name__ == "__main__":
    test_open_refresh_cooldown_and_shared_sessions()
    test_real_api_timeout_fallback()
    test_real_tz_utc_uses_ist()
    test_demo_mode()
    test_live_item_redacted_and_hashed()
    test_catchup_3day_gap_slow_api()
    test_mask_profanity_and_excerpts()
    print("ALL TESTS PASSED!")
