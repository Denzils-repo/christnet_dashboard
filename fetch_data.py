"""Fetch r/ChristUniversity posts and comments from the Arctic Shift API.

Verified against ArthurHeitmann/arctic_shift API docs:
- GET /api/posts/search
- GET /api/comments/search
Parameters: subreddit, after (epoch sec), before, limit (1-100), sort (asc|desc), fields.

Usage:
    python3 fetch_data.py                  # fetch/resume all posts & comments
    python3 fetch_data.py --days 180       # fetch last 180 days only
    python3 fetch_data.py --limit 25       # page size (default 25)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from data_loader import _clean_text, _get_salt, hash_author, redact_pii, score_sentiment

BASE_URL = "https://arctic-shift.photon-reddit.com"
SUBREDDIT = "ChristUniversity"
DATA_DIR = Path(__file__).parent / "data"
HEADERS = {"User-Agent": "ChristNet-Dashboard/1.0 (MCA Student Assignment)"}

POST_FIELDS = [
    "id", "created_utc", "author", "title", "selftext",
    "score", "num_comments", "subreddit", "link_flair_text",
]
COMMENT_FIELDS = [
    "id", "created_utc", "author", "body",
    "score", "subreddit", "link_id", "parent_id",
]


def _anonymize_authors(df: pd.DataFrame) -> pd.DataFrame:
    """Hash raw Reddit usernames into user_id (preserving existing pre-hashed rows), redact PII, and drop author."""
    if df.empty:
        return df
    out = df.copy()
    if "author" in out.columns:
        has_uid = out["user_id"].notna() & (out["user_id"].astype(str).str.strip() != "") if "user_id" in out.columns else pd.Series(False, index=out.index)
        authors = out["author"].fillna("").astype(str).str.strip()
        valid_author = ~authors.isin(["", "[deleted]", "[removed]", "nan", "None"])
        out = out[has_uid | valid_author].copy()
        need_hash = (~has_uid.loc[out.index]) & valid_author.loc[out.index]
        if need_hash.any():
            salt = _get_salt()
            if "user_id" not in out.columns:
                out["user_id"] = pd.Series(pd.NA, index=out.index, dtype="object")
            out.loc[need_hash, "user_id"] = authors.loc[out.index][need_hash].map(lambda a: hash_author(a, salt))
        out = out.drop(columns=["author"])
    for col in ("title", "selftext", "body"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: redact_pii(str(v)) if pd.notna(v) else v)
    if "polarity" not in out.columns or out["polarity"].isna().any():
        if "body" in out.columns:
            txt = out["body"].map(_clean_text)
        else:
            txt = (out.get("title", pd.Series("", index=out.index)).map(_clean_text) + "\n" + out.get("selftext", pd.Series("", index=out.index)).map(_clean_text)).str.strip()
        if "polarity" not in out.columns:
            out["polarity"] = txt.map(score_sentiment)
        else:
            na_mask = out["polarity"].isna()
            out.loc[na_mask, "polarity"] = txt.loc[na_mask].map(score_sentiment)
    return out


def _save_df(df: pd.DataFrame, stem: str) -> Path:
    """Save anonymized DataFrame as Parquet (with CSV fallback if pyarrow is absent)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = _anonymize_authors(df)
    pq_path = DATA_DIR / f"{stem}.parquet"
    try:
        clean_df.to_parquet(pq_path, index=False)
        return pq_path
    except Exception:
        csv_path = DATA_DIR / f"{stem}.csv"
        clean_df.to_csv(csv_path, index=False)
        return csv_path


def _load_existing(stem: str) -> pd.DataFrame:
    """Load existing cached Parquet or CSV if present."""
    for ext, reader in [("parquet", pd.read_parquet), ("csv", pd.read_csv)]:
        p = DATA_DIR / f"{stem}.{ext}"
        if p.exists():
            return reader(p)
    return pd.DataFrame()


def fetch_endpoint(
    kind: str,
    subreddit: str = SUBREDDIT,
    after: int = 0,
    before: int | None = None,
    limit: int = 25,
    sleep_sec: float = 0.8,
    max_retries: int = 6,
    on_checkpoint: Any = None,
) -> list[dict[str, Any]]:
    """Paginate through Arctic Shift search endpoint with backoff and adaptive limit."""
    endpoint = f"{BASE_URL}/api/{kind}/search"
    fields = POST_FIELDS if kind == "posts" else COMMENT_FIELDS
    rows: list[dict[str, Any]] = []
    cursor = after
    page = 0
    curr_limit = max(1, min(limit, 100))

    while True:
        params: dict[str, Any] = {
            "subreddit": subreddit,
            "sort": "asc",
            "limit": curr_limit,
            "after": cursor,
            "fields": ",".join(fields),
        }
        if before is not None:
            params["before"] = before

        data = None
        for attempt in range(max_retries):
            try:
                resp = requests.get(endpoint, params=params, headers=HEADERS, timeout=20)
                if resp.status_code == 429:
                    reset = resp.headers.get("X-RateLimit-Reset")
                    wait = max(float(reset) if reset else 0.0, 2.0 ** (attempt + 1)) + 1.0
                    print(f"  [{kind}] 429 rate-limited, sleeping {wait:.1f}s...")
                    time.sleep(wait)
                    continue

                if resp.status_code in (422, 500, 502, 503, 504):
                    wait = 2.0 ** (attempt + 1)
                    if resp.status_code == 422 and curr_limit > 10:
                        curr_limit = max(10, curr_limit // 2)
                        params["limit"] = curr_limit
                    print(f"  [{kind}] HTTP {resp.status_code}, retry in {wait:.1f}s (limit={curr_limit})...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                payload = resp.json()
                err_msg = str(payload.get("error", "")).lower()
                if "slow" in err_msg or "timed out" in err_msg:
                    curr_limit = max(10, curr_limit // 2)
                    params["limit"] = curr_limit
                    wait = 2.0 ** (attempt + 1)
                    print(f"  [{kind}] API notice '{err_msg}', reducing limit={curr_limit}, sleeping {wait:.1f}s...")
                    time.sleep(wait)
                    continue

                data = payload.get("data", [])
                break
            except requests.RequestException as exc:
                wait = 2.0 ** (attempt + 1)
                print(f"  [{kind}] network error ({exc}), retry in {wait:.1f}s...")
                time.sleep(wait)

        if data is None:
            print(f"  [{kind}] Aborting after {max_retries} failed attempts; returning {len(rows)} rows fetched so far.")
            break

        if not data:
            break

        rows.extend(data)
        page += 1
        last_ts = int(data[-1]["created_utc"])

        if page % 10 == 0 or len(data) < curr_limit:
            ts_str = pd.to_datetime(last_ts, unit="s", utc=True).strftime("%Y-%m-%d %H:%M")
            print(f"  [{kind}] page {page}: +{len(data)} rows (total={len(rows)}, latest={ts_str} UTC)")
            if on_checkpoint is not None and page % 20 == 0:
                on_checkpoint(rows)

        if len(data) < curr_limit:
            break

        # Advance cursor; if multiple items share the exact same second, step by 1
        # and rely on id deduplication to avoid missing or looping.
        cursor = last_ts if last_ts > cursor else cursor + 1
        time.sleep(sleep_sec)

    return rows


def sync_kind(kind: str, days: int | None = None, limit: int = 25) -> pd.DataFrame:
    """Resume from existing local cache and fetch new items up to now."""
    existing = _load_existing(kind)
    if not existing.empty and "created_utc" in existing.columns:
        after = int(existing["created_utc"].max())
        print(f"[{kind}] Resuming from {len(existing)} cached rows (after={after})")
    elif days is not None:
        after = int(time.time()) - days * 86400
        print(f"[{kind}] Fetching last {days} days (after={after})")
    else:
        after = 0
        print(f"[{kind}] Fetching full available history (after=0)")

    def _checkpoint(partial_rows: list[dict[str, Any]]) -> None:
        if not partial_rows:
            return
        part_df = pd.DataFrame(partial_rows)
        comb = pd.concat([existing, part_df], ignore_index=True) if not existing.empty else part_df
        comb = comb.drop_duplicates(subset=["id"], keep="last").sort_values("created_utc").reset_index(drop=True)
        _save_df(comb, kind)

    new_rows = fetch_endpoint(kind, after=after, limit=limit, on_checkpoint=_checkpoint)
    if not new_rows:
        print(f"[{kind}] No new rows fetched.")
        return existing

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
    combined = combined.drop_duplicates(subset=["id"], keep="last").sort_values("created_utc").reset_index(drop=True)
    out_path = _save_df(combined, kind)
    print(f"[{kind}] Saved {len(combined)} total rows to {out_path}")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch r/ChristUniversity data from Arctic Shift.")
    parser.add_argument("--days", type=int, default=None, help="Only fetch last N days if no local cache exists.")
    parser.add_argument("--limit", type=int, default=25, help="Page size per API request (1-100, default 25).")
    args = parser.parse_args()

    posts = sync_kind("posts", days=args.days, limit=args.limit)
    comments = sync_kind("comments", days=args.days, limit=args.limit)

    print("\n--- Summary ---")
    for name, df in [("Posts", posts), ("Comments", comments)]:
        if df.empty:
            print(f"{name}: 0 rows")
        else:
            tmin = pd.to_datetime(df["created_utc"].min(), unit="s", utc=True).tz_convert("Asia/Kolkata")
            tmax = pd.to_datetime(df["created_utc"].max(), unit="s", utc=True).tz_convert("Asia/Kolkata")
            print(f"{name}: {len(df):,} rows | {tmin:%Y-%m-%d %H:%M} -> {tmax:%Y-%m-%d %H:%M} IST")


if __name__ == "__main__":
    main()
