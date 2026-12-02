"""Load and normalize r/ChristUniversity Reddit data into the ChristNet schema.

Dashboard schema:
    post_id, ts, user_id, programme, text, polarity, reply_to,
    score, num_comments, flair, item_type, created_utc
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import tomllib
from pathlib import Path
from typing import IO, Any

_LOG = logging.getLogger("christnet.live")

import pandas as pd
import requests

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except ImportError:
    _VADER = None

DATA_DIR = Path(__file__).parent / "data"
BASE_URL = "https://arctic-shift.photon-reddit.com"
SUBREDDIT = "ChristUniversity"
HEADERS = {"User-Agent": "ChristNet-Dashboard/1.0 (CHRIST University MCA Student Analytics; volunteer-API-respectful)"}

PROGRAMME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("BBA", re.compile(r"\bbba\b|\bbachelor of business|\bdecision science\b", re.I)),
    ("BCom", re.compile(r"\bb\.?com\b|\bcommerce\b|\bacca\b|\bifrs\b", re.I)),
    ("BCA", re.compile(r"\bbca\b", re.I)),
    ("MCA", re.compile(r"\bmca\b", re.I)),
    ("MBA", re.compile(r"\bmba\b", re.I)),
    ("BTech / Engg", re.compile(r"\bb\.?tech\b|\bengineering\b|\bcse\b|\bece\b", re.I)),
    ("Law", re.compile(r"\blaw\b|\bll\.?b\b|\bballb\b|\bbba\s*llb\b", re.I)),
    ("Psychology", re.compile(r"\bpsych(?:ology)?\b", re.I)),
    ("Biotech / Life Sci", re.compile(r"\bbiotech(?:nology)?\b|\bmicrobiology\b", re.I)),
    ("MSc / MCom", re.compile(r"\bm\.?sc\b|\bm\.?com\b", re.I)),
    ("Humanities / Arts", re.compile(r"\b(?:ba|ma)\b|\bhumanities\b|\benglish\b|\bjournalism\b|\bmedia\b", re.I)),
    ("Data / CS", re.compile(r"\bdata science\b|\bcomputer science\b|\bbsc\b", re.I)),
]

CAMPUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Central Campus (incl. nearby areas)", re.compile(r"\bcentral\b|\bsg\s*palya\b|\bkoramangala\b|\bdairy\s*circle\b|\bhosur\s*road\b", re.I)),
    ("Yeshwantpur", re.compile(r"\byeshwantpur\b|\bypr\b", re.I)),
    ("Delhi-NCR", re.compile(r"\bdelhi\b|\bncr\b|\bghaziabad\b", re.I)),
    ("Other campuses", re.compile(r"\bbannerghatta\b|\bbgr\b|\bkengeri\b|\blavasa\b|\bpune\b", re.I)),
]

CAMPUS_LEXICON: dict[str, float] = {
    "cooked": -2.0,
    "detained": -2.5,
    "backlog": -2.0,
    "supplementary": -1.5,
    "strict": -0.5,
    "scam": -2.2,
    "bakwas": -2.0,
    "faltu": -1.8,
    "bekar": -1.8,
    "tension": -1.5,
    "chill": 1.2,
    "maza": 1.8,
    "sahi": 1.5,
}
if _VADER is not None:
    _VADER.lexicon.update(CAMPUS_LEXICON)

_FINE_CONTEXT_RE = re.compile(
    r"\b(?:attendance.{0,25}?|fine\s+of|pay(?:\s+a)?\s+|shortage\s+)\bfine\b|\bfined\b", re.I
)
_ATT_TROUBLE_RE = re.compile(
    r"\battend[ae]nce\b.{0,45}\b(?:below|short|shortage|low|lower|detained|debarred|condonation)\b"
    r"|\b(?:below|short|shortage|low|lower)\b.{0,45}\battend[ae]nce\b"
    r"|\b(?:detained|debarred|condonation)\b",
    re.I | re.S,
)
_PCT_UNDER_75_RE = re.compile(r"\b(?:[0-6]?\d|7[0-4])(?:\.\d+)?\s*%")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_PROFANITY_WORDS = (
    "fuck", "fucking", "fucker", "fucked", "motherfucker",
    "shit", "shitty", "bullshit", "bitch", "bitches",
    "asshole", "bastard", "dick", "pussy", "cunt", "whore", "slut", "wtf",
    "bc", "mc", "bsdk", "bhosdike", "madarchod", "behenchod",
    "chutiya", "chutiye", "chut", "gaand", "gandu",
    "harami", "haramkhor", "kamina", "kamine", "kutta", "kutti",
    "randi", "saala", "saale", "lauda", "lawda", "lodu",
)
_PROFANITY_RE = re.compile(r"\b(?:" + "|".join(_PROFANITY_WORDS) + r")\b", re.I)


def mask_profanity(text: str) -> str:
    """Display-only profanity masking: keeps first letter, replaces rest with asterisks."""
    return _PROFANITY_RE.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), str(text))


def format_excerpt(text: str, max_chars: int = 100) -> str:
    """Format a display-only excerpt (~100 chars) and hide heavily profane posts (>2 masked words)."""
    clean = " ".join(str(text).split())
    masked, n_hits = _PROFANITY_RE.subn(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), clean)
    if n_hits > 2:
        return "[post hidden: profanity]"
    if len(masked) <= max_chars:
        return masked
    return masked[: max_chars - 1].rstrip() + "…"


def format_full_post(text: str, mask: bool = False) -> str:
    """Return full text, optionally masking profanity (and hiding >2 masked words) for display only."""
    raw = str(text)
    if not mask:
        return raw
    masked, n_hits = _PROFANITY_RE.subn(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), raw)
    if n_hits > 2:
        return "[post hidden: profanity]"
    return masked


def _commenter_label(idx: int) -> str:
    """Convert 0-based index to Commenter A, B, ..., Z, AA, ..."""
    letters = []
    n = idx
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "Commenter " + "".join(reversed(letters))


def build_comment_tree(df: pd.DataFrame, root_post_id: str, max_depth: int = 3) -> list[dict[str, Any]]:
    """Build an oldest-first, depth-indented comment thread for `root_post_id` with anonymised labels."""
    if df.empty or "reply_to" not in df.columns:
        return []
    comments = df[df["reply_to"].notna()].copy()
    if comments.empty:
        return []

    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for _, row in comments.sort_values("ts", ascending=True).iterrows():
        pid = str(row["reply_to"])
        children_by_parent.setdefault(pid, []).append({
            "post_id": str(row["post_id"]),
            "ts": row["ts"],
            "user_id": str(row["user_id"]),
            "text": str(row["text"]),
            "score": int(row.get("score", 0)),
        })

    out: list[dict[str, Any]] = []
    user_labels: dict[str, str] = {}
    visited: set[str] = {root_post_id}

    def _walk(parent_id: str, depth: int) -> None:
        for item in children_by_parent.get(parent_id, []):
            cid = item["post_id"]
            if cid in visited:
                continue
            visited.add(cid)
            uid = item["user_id"]
            if uid not in user_labels:
                user_labels[uid] = _commenter_label(len(user_labels))
            out.append({
                "post_id": cid,
                "ts": item["ts"],
                "label": user_labels[uid],
                "depth": min(depth, max_depth),
                "text": item["text"],
                "score": item["score"],
            })
            _walk(cid, depth + 1)

    _walk(root_post_id, 0)
    return out

PII_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[email]"),
    (re.compile(r"https?://\S+|www\.\S+", re.I), "[url]"),
    (re.compile(r"(?<!\d)(?:\+91[\s.-]?|0)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)|(?<!\d)\+\d{1,3}[\s.-]\d{4,12}(?!\d)"), "[phone]"),
    (re.compile(r"(?<!\d)\d{10,}(?!\d)"), "[id]"),
    (re.compile(r"\b(?:1[89]|2[0-7])\d{5}\b|\b(?:1[89]|2[0-7])[A-Z]{2,5}\d{2,4}\b"), "[id]"),
    (re.compile(r"(?<![A-Za-z0-9_.])(?:u/[A-Za-z0-9_-]{3,}|@[A-Za-z0-9_.]{2,})", re.I), "[handle]"),
]


def redact_pii(text: str) -> str:
    """Redact emails, URLs, phone numbers, 10+ digit IDs, register numbers, and u/@ handles."""
    out = text
    for pat, repl in PII_RULES:
        out = pat.sub(repl, out)
    return out


def now_ist() -> pd.Timestamp:
    """Return current Asia/Kolkata wall-clock time as a naive Timestamp."""
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


_SESSION_SALT: str | None = None
_SECRETS_FILE = Path(__file__).parent / ".streamlit" / "secrets.toml"


def _get_salt() -> str:
    """Read HASH_SALT from Streamlit secrets, .streamlit/secrets.toml, or env; else generate a random session salt."""
    global _SESSION_SALT
    try:
        import streamlit as st
        if "HASH_SALT" in st.secrets:
            return str(st.secrets["HASH_SALT"])
    except Exception:
        pass
    if _SECRETS_FILE.exists():
        try:
            data = tomllib.loads(_SECRETS_FILE.read_text(encoding="utf-8"))
            if "HASH_SALT" in data:
                return str(data["HASH_SALT"])
        except Exception:
            pass
    env_salt = os.environ.get("CHRISTNET_SALT")
    if env_salt:
        return env_salt
    try:
        import streamlit as st
        if "_christnet_salt" not in st.session_state:
            st.session_state["_christnet_salt"] = secrets.token_hex(32)
        return str(st.session_state["_christnet_salt"])
    except Exception:
        if _SESSION_SALT is None:
            _SESSION_SALT = secrets.token_hex(32)
        return _SESSION_SALT


def hash_author(author: str, salt: str | None = None) -> str:
    """Return a salted SHA-256 pseudonym so raw Reddit usernames are never exposed."""
    s = salt if salt is not None else _get_salt()
    digest = hashlib.sha256(f"{s}:{author}".encode("utf-8")).hexdigest()[:12]
    return f"u_{digest}"


def score_sentiment(text: str) -> float:
    """0.5 * whole-post + 0.5 * mean sentence VADER compound, with campus lexicon & attendance-trouble cap."""
    if not text or not text.strip():
        return 0.0
    adj = _FINE_CONTEXT_RE.sub(lambda m: re.sub(r"\bfined?\b", "penalty", m.group(0), flags=re.I), text.strip())
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(adj) if s.strip()]
    if not sents:
        return 0.0
    if _VADER is not None:
        whole = float(_VADER.polarity_scores(adj)["compound"])
        sent_scores = [float(_VADER.polarity_scores(s)["compound"]) for s in sents]
        sc = 0.5 * whole + 0.5 * (sum(sent_scores) / len(sent_scores))
        if _ATT_TROUBLE_RE.search(text) or ("attendance" in text.lower() and _PCT_UNDER_75_RE.search(text)):
            sc = min(sc, -0.30)
        return float(max(-1.0, min(1.0, sc)))
    pos = sum(w in text.lower() for w in ["good", "great", "love", "happy", "amazing", "nice", "thanks", "helpful"])
    neg = sum(w in text.lower() for w in ["bad", "terrible", "stress", "unfair", "annoying", "worst", "hate"])
    return max(-1.0, min(1.0, (pos - neg) / 3.0))


def infer_campus(text: str, flair: str = "") -> str:
    """Infer campus from post flair first, then text keywords; returns 'Unspecified' if unknown."""
    fl = str(flair).strip()
    if fl == "Central Campus":
        return "Central Campus (incl. nearby areas)"
    if fl in ("Yeshwantpur", "Delhi-NCR"):
        return fl
    if fl in ("Bannerghatta", "Kengeri", "Lavasa"):
        return "Other campuses"
    for label, pat in CAMPUS_PATTERNS:
        if pat.search(text):
            return label
    return "Unspecified"


def infer_programme(text: str) -> str:
    """Infer academic programme from keyword patterns; returns 'Unspecified' if none match."""
    for label, pat in PROGRAMME_PATTERNS:
        if pat.search(text):
            return label
    return "Unspecified"


def _norm_id(raw_id: Any, prefix: str) -> str | None:
    if raw_id is None or (isinstance(raw_id, float) and pd.isna(raw_id)):
        return None
    s = str(raw_id).strip()
    if not s or s.lower() == "nan":
        return None
    if s.startswith(("t1_", "t3_")):
        return s
    return f"{prefix}{s}"


def _clean_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    txt = str(s).strip()
    if txt in ("[deleted]", "[removed]", "nan", "None"):
        return ""
    return redact_pii(txt)


def _resolve_user_ids(df: pd.DataFrame, salt: str | None) -> pd.DataFrame:
    """Use pre-hashed user_id if present in snapshot, otherwise hash raw author and drop deleted."""
    if "user_id" in df.columns and "author" not in df.columns:
        out = df.copy()
        out["user_id"] = out["user_id"].fillna("").astype(str).str.strip()
        return out[~out["user_id"].isin(["", "[deleted]", "[removed]", "nan", "None"])]
    out = df.copy()
    out["author"] = out["author"].fillna("").astype(str).str.strip()
    out = out[~out["author"].isin(["", "[deleted]", "[removed]", "nan", "None"])]
    s = salt if salt is not None else _get_salt()
    out["user_id"] = out["author"].map(lambda a: hash_author(a, s))
    return out


def normalize_posts(raw: pd.DataFrame, salt: str | None = None) -> pd.DataFrame:
    """Convert raw or pre-hashed Arctic Shift post rows into the dashboard schema."""
    if raw.empty:
        return pd.DataFrame()
    df = _resolve_user_ids(raw, salt)

    title = df.get("title", pd.Series("", index=df.index)).map(_clean_text)
    body = df.get("selftext", pd.Series("", index=df.index)).map(_clean_text)
    df["text"] = (title + "\n" + body).str.strip()
    df = df[df["text"].str.len() > 0].copy()

    ts_utc = pd.to_datetime(df["created_utc"], unit="s", utc=True, errors="coerce")
    df = df[ts_utc.notna()].copy()
    df["ts"] = ts_utc.loc[df.index].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    df["post_id"] = df["id"].map(lambda x: _norm_id(x, "t3_"))
    df["programme"] = df["text"].map(infer_programme)
    if "polarity" in df.columns and "author" not in raw.columns:
        df["polarity"] = pd.to_numeric(df["polarity"], errors="coerce").fillna(0.0).astype(float)
    else:
        df["polarity"] = df["text"].map(score_sentiment)
    df["reply_to"] = None
    df["score"] = pd.to_numeric(df.get("score", 0), errors="coerce").fillna(0).astype(int)
    df["num_comments"] = pd.to_numeric(df.get("num_comments", 0), errors="coerce").fillna(0).astype(int)
    df["flair"] = df.get("link_flair_text", pd.Series("None", index=df.index)).fillna("None").astype(str)
    df["campus"] = [infer_campus(t, f) for t, f in zip(df["text"], df["flair"])]
    df["item_type"] = "post"
    df["created_utc"] = pd.to_numeric(df["created_utc"], errors="coerce").astype("int64")

    cols = [
        "post_id", "ts", "user_id", "campus", "programme", "text", "polarity",
        "reply_to", "score", "num_comments", "flair", "item_type", "created_utc",
    ]
    return df[cols].drop_duplicates(subset=["post_id"]).reset_index(drop=True)


def normalize_comments(
    raw: pd.DataFrame,
    post_meta: pd.DataFrame | None = None,
    salt: str | None = None,
) -> pd.DataFrame:
    """Convert raw or pre-hashed Arctic Shift comment rows into the dashboard schema."""
    if raw.empty:
        return pd.DataFrame()
    df = _resolve_user_ids(raw, salt)

    df["text"] = df.get("body", pd.Series("", index=df.index)).map(_clean_text)
    df = df[df["text"].str.len() > 0].copy()

    ts_utc = pd.to_datetime(df["created_utc"], unit="s", utc=True, errors="coerce")
    df = df[ts_utc.notna()].copy()
    df["ts"] = ts_utc.loc[df.index].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    df["post_id"] = df["id"].map(lambda x: _norm_id(x, "t1_"))
    df["programme"] = df["text"].map(infer_programme)
    if "polarity" in df.columns and "author" not in raw.columns:
        df["polarity"] = pd.to_numeric(df["polarity"], errors="coerce").fillna(0.0).astype(float)
    else:
        df["polarity"] = df["text"].map(score_sentiment)
    df["reply_to"] = df.get("parent_id", pd.Series(None, index=df.index)).map(lambda x: _norm_id(x, "t3_"))
    df["link_norm"] = df.get("link_id", pd.Series(None, index=df.index)).map(lambda x: _norm_id(x, "t3_"))

    if post_meta is not None and not post_meta.empty:
        prog_map = post_meta.set_index("post_id")["programme"].to_dict()
        flair_map = post_meta.set_index("post_id")["flair"].to_dict()
        inherited_prog = df["link_norm"].map(prog_map).fillna("Unspecified")
        df["programme"] = df["programme"].where(df["programme"] != "Unspecified", inherited_prog)
        df["flair"] = df["link_norm"].map(flair_map).fillna("Comment")
        if "campus" in post_meta.columns:
            campus_map = post_meta.set_index("post_id")["campus"].to_dict()
            df["campus"] = df["link_norm"].map(campus_map).fillna("Unspecified")
        else:
            df["campus"] = "Unspecified"
    else:
        df["flair"] = "Comment"
        df["campus"] = "Unspecified"

    df["score"] = pd.to_numeric(df.get("score", 0), errors="coerce").fillna(0).astype(int)
    df["num_comments"] = 0
    df["item_type"] = "comment"
    df["created_utc"] = pd.to_numeric(df["created_utc"], errors="coerce").astype("int64")

    cols = [
        "post_id", "ts", "user_id", "campus", "programme", "text", "polarity",
        "reply_to", "score", "num_comments", "flair", "item_type", "created_utc",
    ]
    return df[cols].drop_duplicates(subset=["post_id"]).reset_index(drop=True)


def _read_table(stem: str) -> pd.DataFrame:
    for ext, reader in [("parquet", pd.read_parquet), ("csv", pd.read_csv)]:
        p = DATA_DIR / f"{stem}.{ext}"
        if p.exists():
            try:
                return reader(p)
            except Exception:
                continue
    return pd.DataFrame()


def load_archive_data() -> pd.DataFrame:
    """Load local posts + comments snapshot and normalize into one DataFrame."""
    raw_posts = _read_table("posts")
    raw_comments = _read_table("comments")
    posts = normalize_posts(raw_posts)
    comments = normalize_comments(raw_comments, post_meta=posts)
    if posts.empty and comments.empty:
        return pd.DataFrame()
    combined = pd.concat([posts, comments], ignore_index=True)
    return combined.drop_duplicates(subset=["post_id"]).sort_values("ts").reset_index(drop=True)


def load_uploaded_dump(file_obj: IO[bytes] | str | Path) -> pd.DataFrame:
    """Parse an uploaded Arctic Shift .jsonl or .json dump into the dashboard schema."""
    if isinstance(file_obj, (str, Path)):
        raw_text = Path(file_obj).read_text(encoding="utf-8", errors="ignore")
    else:
        raw_bytes = file_obj.read()
        raw_text = raw_bytes.decode("utf-8", errors="ignore") if isinstance(raw_bytes, bytes) else str(raw_bytes)

    raw_text = raw_text.strip()
    if not raw_text:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    if raw_text.startswith("[") or raw_text.startswith("{"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "data" in parsed:
                records = parsed["data"]
            elif isinstance(parsed, list):
                records = parsed
            elif isinstance(parsed, dict):
                records = [parsed]
        except json.JSONDecodeError:
            pass

    if not records:
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return pd.DataFrame()

    raw_df = pd.DataFrame(records)
    is_comment = raw_df["body"].notna() if "body" in raw_df.columns else pd.Series(False, index=raw_df.index)
    posts_raw = raw_df[~is_comment]
    comments_raw = raw_df[is_comment]
    posts = normalize_posts(posts_raw)
    comments = normalize_comments(comments_raw, post_meta=posts)
    combined = pd.concat([posts, comments], ignore_index=True)
    return combined.drop_duplicates(subset=["post_id"]).sort_values("ts").reset_index(drop=True)


def _get_with_retry(url: str, params: dict[str, Any], t_start: float, budget_sec: float = 9.5) -> tuple[requests.Response | None, str | None]:
    """Perform a GET with <=8s connect+read timeout, logging status/URL/body[:200] on failure."""
    for attempt in range(2):
        remaining = budget_sec - (time.monotonic() - t_start)
        if remaining <= 1.0:
            return None, "timeout budget exceeded"
        read_to = min(5.0, remaining)
        conn_to = min(3.0, read_to)
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=(conn_to, read_to))
            if resp.status_code in (422, 429) or resp.status_code >= 500:
                _LOG.warning("Arctic Shift HTTP %s | url=%s | params=%s | body=%r", resp.status_code, url, params, resp.text[:200])
                if resp.status_code >= 500 and attempt == 0 and (budget_sec - (time.monotonic() - t_start)) > 2.0:
                    time.sleep(0.3)
                    continue
                return resp, f"HTTP {resp.status_code}"
            resp.raise_for_status()
            return resp, None
        except requests.RequestException as exc:
            _LOG.warning("Arctic Shift network error %s | url=%s | params=%s", exc.__class__.__name__, url, params)
            if attempt == 0 and (budget_sec - (time.monotonic() - t_start)) > 2.0:
                time.sleep(0.3)
                continue
            return None, exc.__class__.__name__
    return None, "request failed"


_LIVE_LOCK = threading.Lock()
_SHARED_LIVE_STATE: dict[str, Any] = {
    "last_fetch_mono": 0.0,
    "last_fetch_ist": None,
    "last_success_ist": None,
    "cached_items": pd.DataFrame(),
    "cached_err": None,
    "catching_up": False,
    "backoff_until": 0.0,
    "backoff_sec": 0.0,
}


def reset_live_cache() -> None:
    """Reset the shared server-side live cache (used in tests)."""
    with _LIVE_LOCK:
        _SHARED_LIVE_STATE.update({
            "last_fetch_mono": 0.0,
            "last_fetch_ist": None,
            "last_success_ist": None,
            "cached_items": pd.DataFrame(),
            "cached_err": None,
            "catching_up": False,
            "backoff_until": 0.0,
            "backoff_sec": 0.0,
        })


def fetch_live_updates_shared(
    after_posts_utc: int,
    post_meta: pd.DataFrame | None = None,
    force: bool = False,
    after_comments_utc: int | None = None,
) -> tuple[pd.DataFrame, str | None, pd.Timestamp | None, pd.Timestamp | None, bool, int]:
    """Shared 5-min cache + 30s cooldown + backoff. Uses separate cursors for posts and comments."""
    if os.environ.get("CHRISTNET_DISABLE_LIVE") == "1":
        return pd.DataFrame(), None, now_ist(), None, False, 5
    c_after = after_comments_utc if after_comments_utc is not None else after_posts_utc
    with _LIVE_LOCK:
        now_m = time.monotonic()
        last_m = float(_SHARED_LIVE_STATE["last_fetch_mono"])
        backoff_until = float(_SHARED_LIVE_STATE["backoff_until"])

        if now_m < backoff_until:
            retry_min = max(1, int((backoff_until - now_m + 59) // 60))
            return (
                _SHARED_LIVE_STATE["cached_items"],
                f"Live source paused after API rate-limit/error; retrying in {retry_min} min.",
                _SHARED_LIVE_STATE["last_fetch_ist"],
                _SHARED_LIVE_STATE["last_success_ist"],
                False,
                retry_min,
            )

        if not force and _SHARED_LIVE_STATE["last_fetch_ist"] is not None and (now_m - last_m) < 300.0:
            rem_min = max(1, int((300.0 - (now_m - last_m) + 59) // 60))
            return (
                _SHARED_LIVE_STATE["cached_items"],
                _SHARED_LIVE_STATE["cached_err"],
                _SHARED_LIVE_STATE["last_fetch_ist"],
                _SHARED_LIVE_STATE["last_success_ist"],
                bool(_SHARED_LIVE_STATE["catching_up"]),
                rem_min,
            )

        if force and _SHARED_LIVE_STATE["last_fetch_ist"] is not None and (now_m - last_m) < 30.0:
            ago_s = max(0, int(now_m - last_m))
            rem_min = max(1, int((300.0 - (now_m - last_m) + 59) // 60))
            return (
                _SHARED_LIVE_STATE["cached_items"],
                f"Checked {ago_s} seconds ago, please wait.",
                _SHARED_LIVE_STATE["last_fetch_ist"],
                _SHARED_LIVE_STATE["last_success_ist"],
                bool(_SHARED_LIVE_STATE["catching_up"]),
                rem_min,
            )

        items, err, catching_up = fetch_live_updates(
            after_posts_utc, post_meta=post_meta, return_status=True, after_comments_utc=c_after
        )
        now_m_after = time.monotonic()
        checked = now_ist()
        _SHARED_LIVE_STATE["last_fetch_mono"] = now_m_after
        _SHARED_LIVE_STATE["last_fetch_ist"] = checked
        _SHARED_LIVE_STATE["cached_err"] = err
        _SHARED_LIVE_STATE["catching_up"] = catching_up

        retry_min = 5
        if err and any(code in err for code in ("429", "422", "HTTP 5")):
            b_sec = min(600.0, max(60.0, float(_SHARED_LIVE_STATE["backoff_sec"]) * 2 or 60.0))
            _SHARED_LIVE_STATE["backoff_sec"] = b_sec
            _SHARED_LIVE_STATE["backoff_until"] = now_m_after + b_sec
            retry_min = max(1, int((b_sec + 59) // 60))
        elif err is None:
            _SHARED_LIVE_STATE["backoff_sec"] = 0.0
            _SHARED_LIVE_STATE["backoff_until"] = 0.0
            _SHARED_LIVE_STATE["last_success_ist"] = checked
        if not items.empty:
            prev = _SHARED_LIVE_STATE["cached_items"]
            merged = pd.concat([prev, items], ignore_index=True) if not prev.empty else items
            _SHARED_LIVE_STATE["cached_items"] = merged.drop_duplicates(subset=["post_id"], keep="last").sort_values("ts").reset_index(drop=True)

        return (
            _SHARED_LIVE_STATE["cached_items"],
            _SHARED_LIVE_STATE["cached_err"],
            _SHARED_LIVE_STATE["last_fetch_ist"],
            _SHARED_LIVE_STATE["last_success_ist"],
            catching_up,
            retry_min,
        )


_LIVE_POST_FIELDS = "id,created_utc,author,title,selftext,score,num_comments,subreddit,link_flair_text"
_LIVE_COMMENT_FIELDS = "id,created_utc,author,body,score,subreddit,link_id,parent_id"


def _paginate_live_kind(
    kind: str,
    after_utc: int,
    t_start: float,
    budget_sec: float = 9.0,
    max_pages: int = 3,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    """Fetch oldest-first small pages within budget; returns (rows, err, more_remaining)."""
    url = f"{BASE_URL}/api/{kind}/search"
    fields = _LIVE_POST_FIELDS if kind == "posts" else _LIVE_COMMENT_FIELDS
    rows: list[dict[str, Any]] = []
    cursor = after_utc
    more_remaining = False

    for page in range(max_pages):
        if (time.monotonic() - t_start) >= budget_sec:
            more_remaining = True
            break
        resp, err = _get_with_retry(
            url,
            {"subreddit": SUBREDDIT, "after": cursor, "limit": limit, "sort": "asc", "fields": fields},
            t_start,
            budget_sec=budget_sec,
        )
        if err:
            return rows, err, bool(rows)
        batch = resp.json().get("data", []) if resp is not None else []
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1]["created_utc"])
        if len(batch) < limit:
            break
        if page == max_pages - 1 or (time.monotonic() - t_start) >= budget_sec - 0.5:
            more_remaining = True
            break
        cursor = last_ts if last_ts > cursor else cursor + 1
        time.sleep(0.2)

    return rows, None, more_remaining


def fetch_live_updates(
    after_posts_utc: int,
    post_meta: pd.DataFrame | None = None,
    return_status: bool = False,
    after_comments_utc: int | None = None,
) -> tuple[pd.DataFrame, str | None] | tuple[pd.DataFrame, str | None, bool]:
    """Poll Arctic Shift oldest-first in small pages with separate cursors for posts and comments."""
    if os.environ.get("CHRISTNET_DISABLE_LIVE") == "1":
        return (pd.DataFrame(), None, False) if return_status else (pd.DataFrame(), None)
    t_start = time.monotonic()
    c_after = after_comments_utc if after_comments_utc is not None else after_posts_utc
    p_rows, p_err, p_more = _paginate_live_kind("posts", after_posts_utc, t_start, budget_sec=5.5)
    c_rows, c_err, c_more = ([], None, False)
    if not p_err and (time.monotonic() - t_start) < 8.5:
        c_rows, c_err, c_more = _paginate_live_kind("comments", c_after, t_start, budget_sec=9.5)

    try:
        posts = normalize_posts(pd.DataFrame(p_rows)) if p_rows else pd.DataFrame()
        meta = pd.concat([post_meta, posts], ignore_index=True) if post_meta is not None and not posts.empty else (posts if not posts.empty else post_meta)
        comments = normalize_comments(pd.DataFrame(c_rows), post_meta=meta) if c_rows else pd.DataFrame()

        if not posts.empty or not comments.empty:
            combined = pd.concat([posts, comments], ignore_index=True)
            combined = combined.drop_duplicates(subset=["post_id"]).sort_values("ts").reset_index(drop=True)
        else:
            combined = pd.DataFrame()

        err = p_err or c_err
        err_msg = f"Live source unavailable ({err}); showing cached data." if err else None
        catching_up = bool(p_more or c_more or (err is not None and not combined.empty))
        return (combined, err_msg, catching_up) if return_status else (combined, err_msg)
    except Exception as exc:
        err_msg = f"Live source unavailable ({exc.__class__.__name__}); showing cached data."
        return (pd.DataFrame(), err_msg, False) if return_status else (pd.DataFrame(), err_msg)
