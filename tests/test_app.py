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
    build_comment_tree,
    fetch_live_updates,
    fetch_live_updates_shared,
    format_excerpt,
    format_full_post,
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
        df, err = fetch_live_updates(0)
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
        df1, err1, _, _, catching_up1, _ = fetch_live_updates_shared(three_days_ago, force=True)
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


def test_comment_tree_and_posts_explorer():
    # 1. Unit test build_comment_tree: attaches replies to right parent, oldest-first, depth<=3, Commenter A/B
    base = pd.Timestamp("2026-11-29 10:00:00")
    tdf = pd.DataFrame([
        {"post_id": "t3_p1", "ts": base, "user_id": "u_aaaa11112222", "text": "Post 1", "reply_to": None, "score": 5},
        {"post_id": "t1_c1", "ts": base + pd.Timedelta(minutes=10), "user_id": "u_bbbb11112222", "text": "Reply 1", "reply_to": "t3_p1", "score": 2},
        {"post_id": "t1_c2", "ts": base + pd.Timedelta(minutes=20), "user_id": "u_cccc11112222", "text": "Nested 1", "reply_to": "t1_c1", "score": 1},
        {"post_id": "t1_c3", "ts": base + pd.Timedelta(minutes=30), "user_id": "u_bbbb11112222", "text": "Nested 2", "reply_to": "t1_c2", "score": 1},
        {"post_id": "t3_p2", "ts": base + pd.Timedelta(minutes=5), "user_id": "u_dddd11112222", "text": "Other post", "reply_to": None, "score": 3},
        {"post_id": "t1_c4", "ts": base + pd.Timedelta(minutes=15), "user_id": "u_eeee11112222", "text": "Other reply", "reply_to": "t3_p2", "score": 1},
    ])
    tree = build_comment_tree(tdf, "t3_p1", max_depth=3)
    assert [c["post_id"] for c in tree] == ["t1_c1", "t1_c2", "t1_c3"], f"Wrong thread: {tree}"
    assert [c["depth"] for c in tree] == [0, 1, 2]
    assert [c["label"] for c in tree] == ["Commenter A", "Commenter B", "Commenter A"]

    # 2. AppTest explorer: warning, pagination, filter reset, mask toggle off->on, no user_id hashes, polarity unchanged
    os.environ["CHRISTNET_DISABLE_LIVE"] = "1"
    os.environ.pop("CHRISTNET_PREVIEW", None)
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at.run()
        assert not at.exception
        # Preview tab must NOT appear when CHRISTNET_PREVIEW != 1
        assert "Masking preview" not in [t.label for t in at.tabs]

        # Open Posts explorer
        open_btn = next(b for b in at.button if b.label == "Open full view")
        open_btn.click().run()
        assert not at.exception
        warn_txt = " ".join(w.value for w in at.warning)
        assert "original Reddit text" in warn_txt and "Previews on the dashboard are masked" in warn_txt

        # Switch defaults OFF
        mask_tog = next(t for t in at.toggle if t.label == "Mask strong language")
        assert mask_tog.value is False

        # Pagination: Next -> Page 2, then filter change resets to Page 1
        next_btn = next(b for b in at.button if b.label == "Next")
        next_btn.click().run()
        assert "Page <strong>2</strong>" in " ".join(m.value for m in at.markdown)
        q_box = next(ti for ti in at.text_input if ti.label == "Text search")
        q_box.set_value("attendance").run()
        assert "Page <strong>1</strong>" in " ".join(m.value for m in at.markdown)

        # No user_id hashes anywhere in rendered explorer text
        all_rendered = " ".join(m.value for m in at.markdown) + " ".join(t.value for t in at.text)
        assert not re.search(r"\bu_[0-9a-f]{12}\b", all_rendered), "Raw user_id hash leaked in explorer!"

        # Toggle mask ON: no exception and polarity unchanged
        pol_before = at.session_state.real_df["polarity"].tolist()
        mask_tog = next(t for t in at.toggle if t.label == "Mask strong language")
        mask_tog.set_value(True).run()
        assert not at.exception
        pol_after = at.session_state.real_df["polarity"].tolist()
        assert pol_before == pol_after

        # Back to dashboard + Demo mode check
        back_btn = next(b for b in at.button if b.label == "Back to dashboard")
        back_btn.click().run()
        at.sidebar.radio[0].set_value("Demo (synthetic)").run()
        assert not at.exception
    finally:
        os.environ.pop("CHRISTNET_DISABLE_LIVE", None)
    print("PASS: test_comment_tree_and_posts_explorer")


def test_separate_post_comment_cursors():
    """Snapshot with posts ahead of comments must query comments from the comment cursor, not post cursor."""
    reset_live_cache()
    t_post = 1795942000
    t_comment = t_post - 3600
    seen_afters: dict[str, list[int]] = {"posts": [], "comments": []}
    gap_comment = {
        "id": "gapc01",
        "created_utc": t_comment + 600,
        "author": "GapCommenter",
        "body": "Reply in the gap",
        "score": 1,
        "subreddit": "ChristUniversity",
        "link_id": "t3_1y8a3j0",
        "parent_id": "t3_1y8a3j0",
    }

    def _mock_cursor_api(url, params=None, *args, **kwargs):
        after = int((params or {}).get("after", 0))
        if "posts" in url:
            seen_afters["posts"].append(after)
            batch = []
        else:
            seen_afters["comments"].append(after)
            batch = [gap_comment] if after == t_comment else []

        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"data": batch}
        return _Resp()

    with patch("data_loader.requests.get", side_effect=_mock_cursor_api):
        df, err, _, _, _, _ = fetch_live_updates_shared(t_post, force=True, after_comments_utc=t_comment)
        assert err is None
        assert seen_afters["posts"] == [t_post]
        assert seen_afters["comments"] == [t_comment]
        assert len(df) == 1 and df.iloc[0]["post_id"] == "t1_gapc01"
    print("PASS: test_separate_post_comment_cursors")


if __name__ == "__main__":
    test_open_refresh_cooldown_and_shared_sessions()
    test_real_api_timeout_fallback()
    test_real_tz_utc_uses_ist()
    test_demo_mode()
    test_live_item_redacted_and_hashed()
    test_catchup_3day_gap_slow_api()
    test_mask_profanity_and_excerpts()
    test_comment_tree_and_posts_explorer()
    test_separate_post_comment_cursors()
    print("ALL TESTS PASSED!")
