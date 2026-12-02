"""ChristNet: Campus Conversation Intelligence Dashboard
Run:  streamlit run app.py
"""
from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer

from data_loader import (
    DATA_DIR,
    build_comment_tree,
    fetch_live_updates_shared,
    format_excerpt,
    format_full_post,
    load_archive_data,
    load_uploaded_dump,
    mask_profanity,
    now_ist,
    score_sentiment,
)

try:
    import feedparser
except ImportError:
    feedparser = None

st.set_page_config(page_title="ChristNet", layout="wide")

ACCENT = "#1B4332"
ACCENT_MID = "#2D6A4F"
ACCENT_LIGHT = "#40916C"
MINT = "#74C69D"
INK = "#182026"
MUTED = "#5C6B73"
BORDER = "#E6E9EF"
AMBER = "#D97706"
CORAL = "#C84B31"
PALETTE = [ACCENT, ACCENT_MID, ACCENT_LIGHT, MINT, MUTED, AMBER, CORAL, "#95D5B2"]
NET_PALETTE = ["#1B4332", "#D97706", "#2563EB", "#DC2626", "#7C3AED", "#0D9488", "#DB2777", "#65A30D", "#EA580C", "#4F46E5"]

DEMO_DEPTS = ["Computer Science", "Commerce", "Law", "Psychology", "Engineering", "Business", "Humanities"]
DEMO_EVENTS = [("CIA 1 (Demo)", 62, 55), ("Fest (Demo)", 38, 33), ("CIA 2 (Demo)", 15, 8)]
CALENDAR_PATH = Path(__file__).parent / "calendar.json"
USE_LSA = True  # Set False to compare against the old raw TF-IDF (k=4..10) method

NOISE_WORDS = list(
    ENGLISH_STOP_WORDS
    | {
        "https", "http", "www", "com", "reddit", "amp", "gt", "lt",
        "christ", "university", "bangalore", "campus", "central",
        "guys", "anyone", "know", "please", "help", "just", "like",
        "really", "want", "need", "got", "get", "going", "tell", "hey",
        "don", "didn", "doesn", "isn", "wasn", "aren", "won", "wouldn",
        "couldn", "shouldn", "haven", "hasn", "ive", "youre", "thats",
        "whats", "lol", "bro", "yeah", "yea", "okay", "thank", "thanks",
        "hi", "hello", "good", "bad", "think", "make", "time", "people",
        "thing", "things", "day", "way", "lot", "yes", "nah", "sure",
        "preview", "width", "format", "webp", "auto", "redd", "jpg", "png",
    }
)

st.markdown(
    f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    html, body, .stApp {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: {INK};
        overflow-x: hidden;
    }}
    .cn-header {{
        display: flex; flex-wrap: wrap; align-items: center;
        justify-content: space-between; gap: 10px; margin-bottom: 14px;
    }}
    .cn-title-wrap {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .cn-title {{ font-size: 1.85rem; font-weight: 700; letter-spacing: -0.03em; color: {INK}; margin: 0; }}
    .cn-badge {{
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600;
    }}
    .cn-badge-real {{ background: #E6F4EA; color: {ACCENT}; border: 1px solid #B7DFC3; }}
    .cn-badge-demo {{ background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }}
    .cn-status {{ font-size: 0.84rem; color: {MUTED}; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
    .cn-dot-live {{
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        background: {ACCENT_LIGHT}; animation: cn-pulse 1.5s infinite;
    }}
    .cn-dot-paused {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {MUTED}; }}
    @keyframes cn-pulse {{ 50% {{ opacity: 0.3; }} }}
    .cn-kpi-grid {{
        display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px; margin-bottom: 16px;
    }}
    @media (max-width: 700px) {{
        .cn-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .cn-kpi {{
        background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }}
    .cn-kpi-accent {{
        background: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF;
    }}
    .cn-kpi-label {{ font-size: 0.8rem; font-weight: 500; opacity: 0.78; margin-bottom: 6px; }}
    .cn-kpi-val {{ font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; }}
    .cn-card-title {{ font-size: 0.96rem; font-weight: 600; color: {INK}; margin: 0 0 8px 0; }}
    .cn-sec-title {{ font-size: 1.05rem; font-weight: 600; color: {INK}; margin: 14px 0 6px 0; }}
    .cn-topic-row {{
        display: flex; align-items: center; justify-content: space-between;
        gap: 8px; padding: 7px 0; border-bottom: 1px solid #F0F2F5; font-size: 0.86rem;
    }}
    .cn-topic-row:last-child {{ border-bottom: none; }}
    .cn-pill {{
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600; white-space: nowrap;
    }}
    .cn-feed-item {{
        padding: 8px 0; border-bottom: 1px solid #F0F2F5; font-size: 0.84rem; line-height: 1.38;
    }}
    .cn-feed-item:last-child {{ border-bottom: none; }}
    .cn-feed-meta {{ font-size: 0.75rem; color: {MUTED}; margin-bottom: 2px; }}
    </style>""",
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 320, show_legend: bool = True) -> go.Figure:
    """Apply consistent clean light styling across every Plotly chart."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK, size=12),
        margin=dict(l=10, r=10, t=40, b=14),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        xaxis=dict(gridcolor="#EAEDF2", zerolinecolor="#D8DEE6", showline=False),
        yaxis=dict(gridcolor="#EAEDF2", zerolinecolor="#D8DEE6", showline=False),
    )
    fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    return fig


def _stage_pill(stage: str) -> str:
    colors = {
        "Emerging": ("#E6F4EA", "#1B4332"),
        "Peaking": ("#FEF3C7", "#92400E"),
        "Fading": ("#FEE2E2", "#991B1B"),
        "Dormant": ("#F1F5F9", "#475569"),
        "Evergreen": ("#E0F2FE", "#075985"),
        "Too few to tell": ("#F3F4F6", "#6B7280"),
    }
    bg, fg = colors.get(stage, ("#F3F4F6", "#4B5563"))
    return f"<span class='cn-pill' style='background:{bg};color:{fg};'>{html.escape(stage)}</span>"


def _mood_pill(mood: str) -> str:
    colors = {
        "Positive": ("#E6F4EA", "#1B4332"),
        "Neutral": ("#F1F5F9", "#475569"),
        "Negative": ("#FEE2E2", "#991B1B"),
    }
    bg, fg = colors.get(mood, ("#F3F4F6", "#4B5563"))
    return f"<span class='cn-pill' style='background:{bg};color:{fg};'>{html.escape(mood)}</span>"


def render_posts_explorer(df: pd.DataFrame, posts_df: pd.DataFrame) -> None:
    """Full-screen paginated explorer for posts and their reply threads."""
    top_c1, top_c2 = st.columns([4, 1])
    top_c1.markdown("<h1 class='cn-title'>Posts explorer</h1>", unsafe_allow_html=True)
    if top_c2.button("Back to dashboard", use_container_width=True):
        st.session_state.explorer_open = False
        st.rerun()

    st.warning(
        "Warning: this view shows original Reddit text and may contain strong language, "
        "offensive content or personal details. Previews on the dashboard are masked."
    )

    topics = ["All"] + sorted(posts_df["topic"].dropna().unique().tolist())
    moods = ["All", "Positive", "Neutral", "Negative"]
    flairs = ["All"] + sorted(posts_df["flair"].dropna().unique().tolist())

    f1, f2, f3, f4 = st.columns([1.2, 0.9, 1.0, 1.4])
    sel_topic = f1.selectbox("Topic", topics, key="exp_topic")
    sel_mood = f2.selectbox("Mood", moods, key="exp_mood")
    sel_flair = f3.selectbox("Flair", flairs, key="exp_flair")
    query = f4.text_input("Text search", value="", key="exp_query")
    mask_on = st.toggle("Mask strong language", value=False, key="exp_mask")

    sig = (sel_topic, sel_mood, sel_flair, query.strip().lower())
    if st.session_state.get("explorer_filter_sig") != sig:
        st.session_state.explorer_filter_sig = sig
        st.session_state.explorer_page = 1

    sub = posts_df.copy()
    if sel_topic != "All":
        sub = sub[sub["topic"] == sel_topic]
    if sel_mood != "All":
        sub = sub[sub["mood"].astype(str) == sel_mood]
    if sel_flair != "All":
        sub = sub[sub["flair"] == sel_flair]
    if query.strip():
        sub = sub[sub["text"].str.contains(query.strip(), case=False, na=False, regex=False)]
    sub = sub.sort_values("ts", ascending=False).reset_index(drop=True)

    per_page = 10
    total_pages = max(1, (len(sub) + per_page - 1) // per_page)
    page = max(1, min(int(st.session_state.get("explorer_page", 1)), total_pages))
    st.session_state.explorer_page = page

    p1, p2, p3 = st.columns([1, 2, 1])
    if p1.button("Previous", disabled=(page <= 1), key="exp_prev", use_container_width=True):
        st.session_state.explorer_page = max(1, page - 1)
        st.rerun()
    p2.markdown(
        f"<div style='text-align:center;padding-top:6px;font-size:0.9rem;color:{MUTED};'>"
        f"Page <strong>{page}</strong> of <strong>{total_pages}</strong> · {len(sub):,} posts</div>",
        unsafe_allow_html=True,
    )
    if p3.button("Next", disabled=(page >= total_pages), key="exp_next", use_container_width=True):
        st.session_state.explorer_page = min(total_pages, page + 1)
        st.rerun()

    if sub.empty:
        st.info("No posts match the current filters.")
        return

    chunk = sub.iloc[(page - 1) * per_page : page * per_page]
    for _, row in chunk.iterrows():
        with st.container(border=True):
            mood_lbl = str(row["mood"]) if pd.notna(row["mood"]) else "Neutral"
            st.markdown(
                f"<div class='cn-feed-meta' style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;'>"
                f"<span><strong>{row.ts:%d %b %Y %I:%M %p} IST</strong></span>"
                f"<span>· Flair: {html.escape(str(row.flair))}</span>"
                f"<span>· Topic: {html.escape(str(row.topic))}</span>"
                f"<span>· Score: {int(row.score)}</span>"
                f"{_mood_pill(mood_lbl)}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(html.escape(format_full_post(row.text, mask=mask_on)).replace("\n", "  \n"))

            thread = build_comment_tree(df, str(row.post_id), max_depth=3)
            rep_n = int(row.num_comments) if "num_comments" in row.index and pd.notna(row.num_comments) else len(thread)
            exp_lbl = (
                f"Comments ({len(thread)} loaded; Reddit reports {rep_n})"
                if len(thread) != rep_n
                else f"Comments ({len(thread)})"
            )
            with st.expander(exp_lbl):
                if not thread:
                    st.caption("No comments in archive.")
                else:
                    show_key = f"exp_show_all_{row.post_id}"
                    show_all = st.session_state.get(show_key, False)
                    visible = thread if show_all else thread[:5]
                    for c in visible:
                        indent = int(c["depth"]) * 20
                        c_txt = html.escape(format_full_post(c["text"], mask=mask_on)).replace("\n", "  \n")
                        st.markdown(
                            f"<div style='margin-left:{indent}px;padding:6px 0 6px 10px;"
                            f"border-left:2px solid {BORDER};margin-bottom:4px;font-size:0.86rem;'>"
                            f"<div class='cn-feed-meta'><strong>{html.escape(c['label'])}</strong> · "
                            f"{c['ts']:%d %b %I:%M %p} IST · Score: {int(c['score'])}</div>"
                            f"<div>{c_txt}</div></div>",
                            unsafe_allow_html=True,
                        )
                    if len(thread) > 5 and not show_all:
                        if st.button(f"Show all {len(thread)}", key=f"btn_{show_key}"):
                            st.session_state[show_key] = True
                            st.rerun()


# ---------------------------------------------------------------- synthetic demo fallback
TEMPLATES = {
    "exams": ["CIA prep is killing me, the syllabus is huge", "Does anyone have CIA notes for this unit?",
              "Honestly feeling good about the CIA paper today", "CIA timetable clash again, so stressful",
              "Anyone know the CIA marking scheme?", "Exam week anxiety is real, I cannot sleep"],
    "fest": ["Fest registrations are open, so excited for the cultural events", "Which fest events are you attending?",
             "The fest lineup is amazing this year", "Fest volunteers needed for the stage crew",
             "Loved the fest performances last night", "Fest food stalls are overpriced honestly"],
    "placements": ["Placement drive companies list is out, any tips?", "How do I prepare for placement interviews?",
                   "Got shortlisted in the placement drive, so happy", "Placement eligibility criteria is unfair",
                   "Anyone attended the aptitude round of the placement drive?", "Resume review for placement season?"],
    "hostel": ["Hostel mess food was terrible today", "Hostel mess menu has improved a lot, nice",
               "Hostel wifi is down again, so annoying", "Is the hostel outpass timing changing?",
               "Hostel mess breakfast is actually great", "Hostel water supply issue again"],
    "transport": ["Parking near the main gate is a nightmare", "Bus timings changed again, why?",
                  "Is bike parking free for students now?", "Parking fine is too high",
                  "Campus bus service is really reliable", "Traffic outside the gate is terrible in the morning"],
    "ai": ["Using ChatGPT for assignments, is it allowed?", "Our professor banned AI tools in the lab, unfair",
           "Copilot helped me debug my project, brilliant", "Anyone using AI tools to study for exams?",
           "AI detection flagged my report wrongly, frustrating", "Which AI tool is best for notes?"],
    "library": ["Library seats are always full during exam time", "Library silent zone is peaceful, love it",
                "Can we get longer library hours?", "Library book issue limit is too low",
                "The new library reading room is great", "Library AC is broken again"],
}
TAGS = {
    "exams": ["#CIA #exams", "#studyweek #CIA", "#syllabus #exams"],
    "fest": ["#fest #culturals", "#fest #stage", "#fest #events"],
    "placements": ["#placements #interviews", "#placements #resume", "#placements #drive"],
    "hostel": ["#hostel #mess", "#hostel #outpass", "#hostel #food"],
    "transport": ["#parking #gate", "#bus #parking", "#commute #gate"],
    "ai": ["#AI #chatgpt", "#AI #tools", "#AI #copilot"],
    "library": ["#library #seats", "#library #books", "#library #reading"],
}


def _bump(d: float, lo: float, hi: float) -> float:
    c, w = (lo + hi) / 2, (hi - lo) / 2 + 2
    return float(np.exp(-(((d - c) / w) ** 2)))


def _topic_weights(d: float, days: int = 90) -> dict[str, float]:
    cia = max(_bump(d, 55, 62), _bump(d, 8, 15))
    return {
        "exams": 0.6 + 3.5 * cia,
        "fest": 0.3 + 4.0 * _bump(d, 33, 38),
        "placements": 0.3 + 3.0 * np.clip((25 - d) / 25, 0, 1),
        "hostel": 1.6,
        "transport": 0.4 + 2.4 * np.clip(d / days, 0, 1),
        "ai": 0.3 + 2.5 * np.clip((60 - d) / 60, 0, 1),
        "library": 0.8 + 1.0 * cia,
    }


def _make_demo_post(rng: np.random.Generator, ts: pd.Timestamp, d: float, users: dict) -> dict:
    w = _topic_weights(d)
    topic = rng.choice(list(w), p=np.array(list(w.values())) / sum(w.values()))
    text = rng.choice(TEMPLATES[topic]) + " " + rng.choice(TAGS[topic])
    uid = rng.choice(users["user_id"], p=users["p"])
    return dict(
        post_id=f"demo_{rng.integers(1e12)}",
        ts=ts,
        user_id=uid,
        campus=rng.choice(["Central Campus (incl. nearby areas)", "Yeshwantpur", "Delhi-NCR", "Other campuses"]),
        programme=users["dept"][uid],
        text=text,
        polarity=score_sentiment(text),
        reply_to=None,
        score=int(rng.integers(1, 25)),
        num_comments=0,
        flair=topic.title(),
        item_type="post",
        created_utc=int(ts.timestamp()),
    )


@st.cache_data
def build_demo_base(days: int = 90) -> tuple[pd.DataFrame, dict]:
    now0 = now_ist().floor("min")
    rng = np.random.default_rng(7)
    n_users = 400
    ids = [f"u{i:04d}" for i in range(n_users)]
    p = 1 / np.arange(1, n_users + 1) ** 0.9
    users = dict(user_id=ids, p=p / p.sum(), dept={u: rng.choice(DEMO_DEPTS) for u in ids})
    rows = []
    for k in range(days * 70):
        ts = now0 - pd.Timedelta(days=days) + pd.Timedelta(minutes=k * (days * 1440) / (days * 70))
        d = (now0 - ts).total_seconds() / 86400
        r = _make_demo_post(rng, ts, d, users)
        if rows and rng.random() < 0.5:
            recent = rows[-25:]
            for _ in range(2):
                cand = recent[rng.integers(len(recent))]
                if cand["programme"] == r["programme"] or rng.random() < (
                    0.04 if "Law" in (r["programme"], cand["programme"]) else 0.45
                ):
                    r["reply_to"] = cand["post_id"]
                    break
        rows.append(r)
    return pd.DataFrame(rows), users


def add_demo_live_posts(n: int) -> None:
    rng = np.random.default_rng()
    df, users = st.session_state.demo_df, st.session_state.demo_users
    recent = df.tail(25).to_dict("records")
    new = []
    for _ in range(n):
        r = _make_demo_post(rng, now_ist().floor("s"), 0.0, users)
        if recent and rng.random() < 0.5:
            r["reply_to"] = recent[rng.integers(len(recent))]["post_id"]
        new.append(r)
    st.session_state.demo_df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)


@st.cache_data
def demo_poll_data() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(3)
    d = rng.choice(DEMO_DEPTS, 700)
    fmt = ["Written exam", "Project", "Mixed"]
    pa = [
        rng.choice(fmt, p=[0.2, 0.55, 0.25] if x in ("Computer Science", "Engineering") else [0.5, 0.15, 0.35])
        for x in d
    ]
    spot = rng.choice(["Library", "Canteen", "Hostel", "Classroom"], 700)
    return {
        "Preferred assessment format (Demo)": pd.DataFrame(dict(programme=d, choice=pa)),
        "Favourite study spot (Demo)": pd.DataFrame(dict(programme=d, choice=spot)),
    }


# ---------------------------------------------------------------- real data & caching
def _archive_mtime_key() -> tuple[float, float]:
    def _m(stem: str) -> float:
        for ext in ("parquet", "csv"):
            p = DATA_DIR / f"{stem}.{ext}"
            if p.exists():
                return p.stat().st_mtime
        return 0.0
    return _m("posts"), _m("comments")


@st.cache_data(show_spinner="Loading r/ChristUniversity archive...")
def get_cached_archive(_mtime_key: tuple[float, float]) -> pd.DataFrame:
    return load_archive_data()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_google_news(query: str = "CHRIST University Bangalore", limit: int = 8) -> list[dict]:
    if feedparser is None:
        return []
    url = f"https://news.google.com/rss/search?q={query.replace(' ', '+')}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        items = []
        for entry in feed.entries[:limit]:
            title = entry.get("title", "")
            items.append({
                "title": title,
                "published": entry.get("published", ""),
                "link": entry.get("link", ""),
                "polarity": score_sentiment(title),
            })
        return items
    except Exception:
        return []


def load_calendar_events() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Optional future hook: off unless calendar.json is explicitly provided."""
    if not CALENDAR_PATH.exists():
        return []
    try:
        raw = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
        return [(ev["name"], pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])) for ev in raw]
    except Exception:
        return []


# ---------------------------------------------------------------- analytics
@st.cache_resource
def fit_topic_model(_texts: tuple[str, ...], cache_tag: str, use_lsa: bool = USE_LSA):
    """Fit TF-IDF (+ optional TruncatedSVD LSA) + KMeans on posts, selecting k."""
    n_docs = len(_texts)
    min_df = 1 if n_docs < 120 else 3
    vec = TfidfVectorizer(
        stop_words=NOISE_WORDS,
        token_pattern=r"#?[a-zA-Z]{3,}",
        min_df=min_df,
        max_df=0.85,
        max_features=2000,
    )
    X = vec.fit_transform(_texts)
    if X.shape[0] < 10 or X.shape[1] < 4:
        km = KMeans(n_clusters=1, n_init=5, random_state=0).fit(X)
        return vec, None, None, km, {0: "General discussion"}, 1, None

    svd, norm, X_feat = None, None, X
    if use_lsa and X.shape[1] > 10 and X.shape[0] > 10:
        n_comp = min(50, X.shape[1] - 1, X.shape[0] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=0)
        norm = Normalizer(copy=False)
        X_feat = norm.fit_transform(svd.fit_transform(X))
        k_min = min(8, max(2, X.shape[0] // 15))
        k_max = k_min
    else:
        k_min, k_max = 4, min(10, max(4, X.shape[0] // 15))
        if k_max <= k_min:
            k_min, k_max = 2, min(5, X.shape[0] - 1)

    best_k, best_score, best_km = k_min, -1.0, None
    sample_n = min(1500, X_feat.shape[0])
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_feat)
        if len(set(km.labels_)) < 2:
            continue
        sil = float(silhouette_score(X_feat, km.labels_, sample_size=sample_n, random_state=0))
        if sil > best_score:
            best_k, best_score, best_km = k, sil, km

    if best_km is None:
        best_km = KMeans(n_clusters=k_min, n_init=10, random_state=0).fit(X_feat)
        best_k, best_score = k_min, None

    terms = np.array(vec.get_feature_names_out())
    names = {}
    for i in range(best_k):
        mask = best_km.labels_ == i
        if mask.any():
            mean_vec = np.asarray(X[mask].mean(axis=0)).ravel()
            top3 = terms[np.argsort(mean_vec)[::-1][:3]]
            names[i] = "General chatter" if {"palya", "event", "thoughts"}.issubset(set(top3)) else " / ".join(top3)
        else:
            names[i] = f"Topic {i}"
    return vec, svd, norm, best_km, names, best_k, best_score


def assign_topics(df: pd.DataFrame, vec, svd, norm, km, topic_names: dict[int, str]) -> pd.Series:
    """Predict topics on posts, propagate to replies via reply_to, and predict orphans directly."""
    def _predict(texts: pd.Series) -> list[str]:
        X = vec.transform(texts)
        if svd is not None and norm is not None:
            X = norm.transform(svd.transform(X))
        return [topic_names[i] for i in km.predict(X)]

    out = pd.Series(index=df.index, dtype="object")
    is_post = df.item_type == "post"
    if is_post.any():
        out.loc[is_post] = _predict(df.loc[is_post, "text"])

    if "reply_to" in df.columns:
        topic_by_id = pd.Series(out.values, index=df["post_id"]).dropna().to_dict()
        for _ in range(4):
            missing = out.isna() & df["reply_to"].notna()
            if not missing.any():
                break
            mapped = df.loc[missing, "reply_to"].map(topic_by_id)
            valid = mapped.dropna()
            if valid.empty:
                break
            out.loc[valid.index] = valid
            topic_by_id.update(zip(df.loc[valid.index, "post_id"], valid))

    still_missing = out.isna()
    if still_missing.any():
        out.loc[still_missing] = _predict(df.loc[still_missing, "text"])
    return out


def lifecycle(df: pd.DataFrame, ref_ts: pd.Timestamp) -> pd.DataFrame:
    df = df.copy()
    if "item_type" in df.columns:
        post_counts = df[df.item_type == "post"].groupby("topic").size()
        small_topics = post_counts[post_counts < 30].index
        if len(small_topics):
            df["topic"] = df["topic"].where(~df["topic"].isin(small_topics), "Other / small topics")
    wk = lambda k: ((ref_ts - df.ts).dt.total_seconds() // (7 * 86400) == k)
    out = []
    for t, g in df.groupby("topic"):
        w = np.array([wk(k)[g.index].sum() for k in range(10)], dtype=float)
        last, prev, base = w[0], w[1], max(w[4], 1)
        growth = (last - prev) / max(prev, 1)
        if last < 5 and prev < 5:
            tag = "Too few to tell"
        elif last > 2 * base and last > 5:
            tag = "Emerging"
        elif last >= 0.85 * w.max() and growth > -0.1 and last > 0:
            tag = "Peaking"
        elif growth < -0.25:
            tag = "Fading"
        elif last < 0.4 * max(w.mean(), 0.1):
            tag = "Dormant"
        else:
            tag = "Evergreen"
        out.append(dict(topic=t, stage=tag, last_7d=int(last), prev_7d=int(prev), change=f"{growth:+.0%}"))
    return pd.DataFrame(out).sort_values("last_7d", ascending=False)


def reply_stats(df: pd.DataFrame) -> pd.DataFrame:
    ch = df[df.reply_to.notna()][["reply_to", "ts"]].copy()
    pts_map = df.drop_duplicates("post_id").set_index("post_id")["ts"]
    ch["pts"] = ch.reply_to.map(pts_map)
    ch = ch.dropna(subset=["pts"])
    ch["gap"] = (ch.ts - ch.pts).dt.total_seconds() / 60
    ch = ch[ch["gap"] >= 0]
    df = df.copy()
    df["replies"] = df.post_id.map(ch.groupby("reply_to").size()).fillna(0).astype(int)
    df["first_reply_min"] = df.post_id.map(ch.groupby("reply_to").gap.min())
    df["is_question"] = df.text.str.contains(r"\?")
    return df


@st.cache_data(show_spinner=False)
def build_user_network(edges_tuple: tuple[tuple[str, str, int], ...]) -> dict:
    """Compute user reply graph stats, modularity communities, and top-40 spring layout (cached by edge set)."""
    G_dir = nx.DiGraph()
    for u, v, w in edges_tuple:
        G_dir.add_edge(u, v, w=w)
    G_undir = nx.Graph()
    for u, v, dd in G_dir.edges(data=True):
        G_undir.add_edge(u, v, w=G_undir.get_edge_data(u, v, {"w": 0})["w"] + dd["w"])

    n_users = G_undir.number_of_nodes()
    n_edges = G_undir.number_of_edges()
    dens = nx.density(G_undir)
    in_deg = dict(G_dir.in_degree(weight="w"))
    tot_recv = max(sum(in_deg.values()), 1)
    top5_share = sum(sorted(in_deg.values(), reverse=True)[:5]) / tot_recv
    comms = list(nx.algorithms.community.greedy_modularity_communities(G_undir, weight="w"))
    n_comms = len(comms)
    largest_comm_share = max(len(c) for c in comms) / max(n_users, 1)

    deg_sorted = sorted(G_undir.degree(weight="w"), key=lambda x: x[1], reverse=True)
    top_nodes = [u for u, _ in deg_sorted[:40]]
    G_sub = G_undir.subgraph(top_nodes).copy()
    sub_comms = list(nx.algorithms.community.greedy_modularity_communities(G_sub, weight="w")) if G_sub.number_of_edges() else [set(G_sub.nodes())]
    comm_map = {u: idx for idx, c in enumerate(sub_comms) for u in c}
    label_map = {u: f"User {idx + 1}" for idx, u in enumerate(top_nodes)}
    pos = nx.spring_layout(G_sub, seed=0, k=0.65)
    sub_edges = [(a, b, dd["w"]) for a, b, dd in G_sub.edges(data=True)]
    return dict(
        n_users=n_users, n_edges=n_edges, dens=dens, top5_share=top5_share,
        n_comms=n_comms, largest_comm_share=largest_comm_share,
        top_nodes=top_nodes, sub_edges=sub_edges, comm_map=comm_map,
        label_map=label_map, pos={u: (float(pos[u][0]), float(pos[u][1])) for u in G_sub.nodes()},
        in_deg={u: int(in_deg.get(u, 0)) for u in G_sub.nodes()},
    )


def shade_events(fig: go.Figure, is_demo: bool, cal_events: list) -> go.Figure:
    if is_demo:
        now0 = now_ist().floor("min")
        for name, a, b in DEMO_EVENTS:
            fig.add_vrect(
                x0=now0 - pd.Timedelta(days=a), x1=now0 - pd.Timedelta(days=b),
                fillcolor=AMBER, opacity=0.14, line_width=0,
                annotation_text=name, annotation_position="top left",
            )
    elif cal_events:
        for name, x0, x1 in cal_events:
            fig.add_vrect(
                x0=x0, x1=x1, fillcolor=AMBER, opacity=0.14, line_width=0,
                annotation_text=name, annotation_position="top left",
            )
    return fig


# ---------------------------------------------------------------- sidebar (filters only, grouped)
mtime_key = _archive_mtime_key()
archive_df = get_cached_archive(mtime_key)
has_real = not archive_df.empty

with st.sidebar:
    svg_path = Path(__file__).parent / "assets" / "christ_logo.svg"
    if svg_path.exists():
        b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
        st.markdown(
            f"<div style='margin-bottom:4px;'><img src='data:image/svg+xml;base64,{b64}' "
            "alt='CHRIST University' style='width:220px;max-width:100%;height:auto;display:block;'/></div>",
            unsafe_allow_html=True,
        )
        st.caption("Student project, not affiliated with or endorsed by CHRIST University.")
        st.divider()
    st.subheader("Data Source")
    source_options = ["Real (Reddit archive)", "Demo (synthetic)"] if has_real else ["Demo (synthetic)"]
    source_choice = st.radio("Dataset", source_options, index=0)
    is_demo = source_choice == "Demo (synthetic)"

    with st.expander("Advanced", expanded=False):
        uploaded_dump = None
        if not is_demo:
            uploaded_dump = st.file_uploader(
                "Upload Arctic Shift dump (.jsonl / .json)",
                type=["jsonl", "json"],
                help="Uses your uploaded dump for history and the Arctic Shift API only for live updates.",
            )
        else:
            st.caption("Switch to Real mode to upload an Arctic Shift dump.")

if not is_demo:
    if uploaded_dump is not None:
        if st.session_state.get("upload_name") != uploaded_dump.name:
            st.session_state.real_df = load_uploaded_dump(uploaded_dump)
            st.session_state.upload_name = uploaded_dump.name
            st.session_state.live_err = None
    elif "real_df" not in st.session_state or st.session_state.get("mtime_key") != mtime_key:
        st.session_state.real_df = archive_df.copy()
        st.session_state.mtime_key = mtime_key
        st.session_state.upload_name = None
        st.session_state.live_err = None
    active_df = st.session_state.real_df
else:
    if "demo_df" not in st.session_state:
        st.session_state.demo_df, st.session_state.demo_users = build_demo_base()
    active_df = st.session_state.demo_df

if active_df.empty:
    st.error("No records loaded. Run `python3 fetch_data.py` or switch to Demo mode.")
    st.stop()

with st.sidebar:
    st.divider()
    st.subheader("Time & Scope")
    min_d, max_d = active_df.ts.min().date(), active_df.ts.max().date()
    default_start = max(min_d, (active_df.ts.max() - pd.Timedelta(days=90)).date())
    start = st.date_input("Start date", default_start, min_value=min_d, max_value=max_d)
    all_progs = sorted(active_df.programme.unique().tolist())
    with st.expander(f"Filter by programme ({len(all_progs)})" if not is_demo else f"Filter by department ({len(all_progs)})", expanded=False):
        progs = st.multiselect(
            "Programme (inferred)" if not is_demo else "Department (Demo)",
            all_progs,
            default=all_progs,
        )

    st.divider()
    st.subheader("Live Refresh")
    live = st.toggle("Auto-refresh (every 5 min)", value=False if is_demo else True)
    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("Refresh now", use_container_width=True):
        st.session_state.force_refresh = True
    if c_btn2.button("Re-fit topics", use_container_width=True):
        st.session_state.topic_refit_n = st.session_state.get("topic_refit_n", 0) + 1
    st.caption(
        "Simulated stream adds synthetic posts every 10s."
        if is_demo
        else "Checks Arctic Shift on open, on Refresh, and every 5 min"
    )

cal_events = load_calendar_events()

posts_only_df = active_df[active_df.item_type == "post"] if (active_df.item_type == "post").any() else active_df
refit_n = st.session_state.get("topic_refit_n", 0)
corpus_tag = f"{'demo' if is_demo else 'real'}_{'lsa' if USE_LSA else 'raw'}_{refit_n}"
vec, svd, norm, km, topic_names, best_k, sil_score = fit_topic_model(
    tuple(posts_only_df.text.tolist()), corpus_tag, use_lsa=USE_LSA
)


@st.fragment(run_every=("10s" if is_demo else "300s") if (live and not st.session_state.get("explorer_open", False)) else None)
def dashboard() -> None:
    in_explorer = bool(st.session_state.get("explorer_open", False))
    force_refresh = st.session_state.pop("force_refresh", False)
    if is_demo:
        if (live and not in_explorer) or force_refresh:
            add_demo_live_posts(int(np.random.randint(1, 4)))
        df_full = st.session_state.demo_df
        checked_ts = now_ist()
    else:
        df_full = st.session_state.real_df
        need_initial = live and not in_explorer and not st.session_state.get("did_initial_fetch", False)
        last_chk = st.session_state.get("last_checked_ist")
        need_periodic = live and not in_explorer and last_chk is not None and (now_ist() - last_chk).total_seconds() >= 295
        if force_refresh or need_initial or need_periodic:
            st.session_state.did_initial_fetch = True
            p_rows = df_full[df_full["item_type"] == "post"]
            c_rows = df_full[df_full["item_type"] == "comment"]
            last_post_utc = int(p_rows["created_utc"].max()) if not p_rows.empty else int(df_full["created_utc"].max())
            last_comment_utc = int(c_rows["created_utc"].max()) if not c_rows.empty else last_post_utc
            post_meta = p_rows[["post_id", "campus", "programme", "flair"]]
            new_items, err, shared_chk, shared_ok, catching_up, retry_min = fetch_live_updates_shared(
                last_post_utc, post_meta=post_meta, force=force_refresh, after_comments_utc=last_comment_utc
            )
            is_cooldown = isinstance(err, str) and err.startswith("Checked ")
            if is_cooldown:
                st.session_state.cooldown_msg = err
            else:
                st.session_state.cooldown_msg = None
                st.session_state.live_err = err
            st.session_state.catching_up = catching_up
            st.session_state.retry_min = retry_min
            st.session_state.last_checked_ist = shared_chk or now_ist()
            if shared_ok is not None:
                st.session_state.last_success_ts = shared_ok
            if not new_items.empty:
                merged = pd.concat([df_full, new_items], ignore_index=True)
                st.session_state.real_df = merged.drop_duplicates(subset=["post_id"], keep="last").sort_values("ts").reset_index(drop=True)
                df_full = st.session_state.real_df
        else:
            st.session_state.cooldown_msg = None
        checked_ts = st.session_state.get("last_checked_ist") or now_ist()

    df = df_full[(df_full.ts >= pd.Timestamp(start)) & (df_full.programme.isin(progs))].reset_index(drop=True)
    if df.empty:
        st.warning("No discussions match these filters. Widen the date range or select more programmes.")
        return

    df["topic"] = assign_topics(df, vec, svd, norm, km, topic_names)
    df = reply_stats(df)
    df["mood"] = pd.cut(df.polarity, [-2, -0.05, 0.05, 2], labels=["Negative", "Neutral", "Positive"])
    posts_df = df[df.item_type == "post"] if "item_type" in df.columns else df

    if in_explorer:
        render_posts_explorer(df, posts_df)
        return

    ref_ts = df.ts.max()
    lc = lifecycle(df, ref_ts)

    now_ts = now_ist()
    ago_min = max(0, int((now_ts - df.ts.max()).total_seconds() // 60))
    badge_cls = "cn-badge-demo" if is_demo else "cn-badge-real"
    badge_txt = "Demo (Synthetic)" if is_demo else "Real (r/ChristUniversity)"
    dot_cls = "cn-dot-live" if live else "cn-dot-paused"
    live_txt = "Live" if live else "Paused"
    live_disabled = os.environ.get("CHRISTNET_DISABLE_LIVE") == "1"
    if live:
        elapsed = max(0.0, (now_ts - checked_ts).total_seconds())
        next_min = int(st.session_state.get("retry_min") or max(1, int(np.ceil((300.0 - min(elapsed, 299.0)) / 60.0))))
        next_txt = f"next auto-check in {next_min} min"
    else:
        next_min = 5
        next_txt = "auto-refresh paused"

    has_live_ok = is_demo or (st.session_state.get("last_success_ts") is not None and not st.session_state.get("live_err"))
    if has_live_ok:
        status_line = f"<strong>{live_txt}</strong> · last post {ago_min} min ago · last checked {checked_ts:%I:%M:%S %p} IST · {next_txt}"
    elif live_disabled:
        status_line = f"<strong>Snapshot</strong> · Archive snapshot through {df.ts.max():%d %b %I:%M %p} IST · live disabled"
    elif st.session_state.get("live_err"):
        retry_txt = f"retrying in {next_min} min" if live else "auto-refresh paused"
        status_line = f"<strong>Cached</strong> · Archive snapshot through {df.ts.max():%d %b %I:%M %p} IST · live check failed, {retry_txt}"
    else:
        status_line = f"<strong>Cached</strong> · Archive snapshot through {df.ts.max():%d %b %I:%M %p} IST · {next_txt}"

    st.markdown(
        f"""<div class='cn-header'>
            <div class='cn-title-wrap'>
                <h1 class='cn-title'>ChristNet</h1>
                <span class='cn-badge {badge_cls}'>{badge_txt}</span>
            </div>
            <div class='cn-status'>
                <span class='{dot_cls}'></span>
                <span>{status_line}</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    if not is_demo and st.session_state.get("catching_up"):
        st.info("Catching up on recent posts…")
    if not is_demo and st.session_state.get("cooldown_msg"):
        st.info(st.session_state.cooldown_msg)
    if not is_demo and st.session_state.get("live_err"):
        last_ok = st.session_state.get("last_success_ts")
        ok_txt = f" (last successful update: {last_ok:%I:%M:%S %p} IST)" if last_ok is not None else ""
        err_str = str(st.session_state.live_err)
        if "retrying in" not in err_str and live:
            err_str = f"{err_str.rstrip('.')} — retrying in {next_min} min."
        st.info(f"{err_str}{ok_txt}")

    comments_df = df[df.item_type == "comment"] if "item_type" in df.columns else pd.DataFrame()
    newest_comment_ts = comments_df["ts"].max() if not comments_df.empty else None
    if newest_comment_ts is not None and not posts_df.empty:
        complete_posts = posts_df[posts_df["ts"] <= newest_comment_ts]
        if complete_posts.empty:
            complete_posts = posts_df
        excluded_new_posts = int((posts_df["ts"] > newest_comment_ts).sum())
    else:
        complete_posts = posts_df
        excluded_new_posts = 0

    last_h = int((df.ts > now_ts - pd.Timedelta(hours=1)).sum())
    reply_rate = f"{(complete_posts.replies > 0).mean():.0%}" if not complete_posts.empty else "N/A"
    avg_mood = f"{df.polarity.mean():+.2f}"

    st.markdown(
        f"""<div class='cn-kpi-grid'>
            <div class='cn-kpi cn-kpi-accent'>
                <div class='cn-kpi-label'>Discussions</div>
                <div class='cn-kpi-val'>{len(df):,}</div>
            </div>
            <div class='cn-kpi'>
                <div class='cn-kpi-label'>Last hour</div>
                <div class='cn-kpi-val'>{last_h}</div>
            </div>
            <div class='cn-kpi'>
                <div class='cn-kpi-label'>Avg mood</div>
                <div class='cn-kpi-val'>{avg_mood}</div>
            </div>
            <div class='cn-kpi'>
                <div class='cn-kpi-label'>Post reply rate</div>
                <div class='cn-kpi-val'>{reply_rate}</div>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # Two-column overview body
    col_left, col_right = st.columns([1.45, 1], gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown("<div class='cn-card-title'>Discussion activity over time</div>", unsafe_allow_html=True)
            daily_vol = df.set_index("ts").resample("D").size().reset_index(name="items")
            fig_act = px.area(daily_vol, x="ts", y="items", color_discrete_sequence=[ACCENT], labels={"ts": "Date", "items": "Discussions"})
            fig_act.update_traces(fillcolor="rgba(27, 67, 50, 0.14)", line=dict(width=2.2))
            fig_act.update_layout(xaxis_title="", yaxis_title="Items / day")
            fig_act.update_xaxes(hoverformat="%d %b %Y %I:%M %p")
            st.plotly_chart(style_fig(fig_act, height=230, show_legend=False), width="stretch")

        with st.container(border=True):
            st.markdown("<div class='cn-card-title'>Mood breakdown</div>", unsafe_allow_html=True)
            mood_counts = df["mood"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0).reset_index()
            mood_counts.columns = ["mood", "count"]
            fig_donut = px.pie(
                mood_counts,
                names="mood",
                values="count",
                hole=0.62,
                color="mood",
                color_discrete_map={"Positive": ACCENT_LIGHT, "Neutral": "#CBD5E1", "Negative": CORAL},
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent")
            st.plotly_chart(style_fig(fig_donut, height=220, show_legend=True), width="stretch")

    with col_right:
        with st.container(border=True):
            st.markdown("<div class='cn-card-title'>Topics & lifecycle stages</div>", unsafe_allow_html=True)
            rows_html = []
            for _, trow in lc.head(8).iterrows():
                rows_html.append(
                    f"<div class='cn-topic-row'>"
                    f"<span><strong>{html.escape(str(trow.topic))}</strong> "
                    f"<span style='color:{MUTED};font-size:0.78rem;'>({int(trow.last_7d)} / 7d)</span></span>"
                    f"{_stage_pill(str(trow.stage))}"
                    f"</div>"
                )
            st.markdown("".join(rows_html), unsafe_allow_html=True)

        with st.container(border=True):
            hc1, hc2 = st.columns([2, 1])
            hc1.markdown("<div class='cn-card-title'>Latest activity (posts)</div>", unsafe_allow_html=True)
            if hc2.button("Open full view", key="open_explorer", use_container_width=True):
                st.session_state.explorer_open = True
                st.rerun()
            latest_items = posts_df.sort_values("ts", ascending=False).head(5)
            feed_html = []
            for _, lrow in latest_items.iterrows():
                snip = html.escape(format_excerpt(lrow.text, max_chars=100))
                flair_lbl = html.escape(str(lrow.flair))
                feed_html.append(
                    f"<div class='cn-feed-item'>"
                    f"<div class='cn-feed-meta'>{lrow.ts:%d %b %I:%M %p} · {flair_lbl}</div>"
                    f"<div>{snip}</div>"
                    f"</div>"
                )
            st.markdown("".join(feed_html), unsafe_allow_html=True)

    # Detailed 5 analysis tabs below
    tabs = st.tabs(["Topic lifecycle", "Mood & activity", "Discussion network", "Conversation health", "Community comparisons"])

    with tabs[0]:
        st.markdown("<div class='cn-sec-title'>Weekly topic lifecycle</div>", unsafe_allow_html=True)
        lc_disp = lc.rename(columns={
            "topic": "Topic",
            "stage": "Stage",
            "last_7d": "Last 7 days",
            "prev_7d": "Previous 7 days",
            "change": "Change",
        })
        st.dataframe(lc_disp, hide_index=True, width="stretch")
        daily = df.set_index("ts").groupby("topic").resample("D").size().reset_index(name="posts")
        fig = px.area(
            daily, x="ts", y="posts", color="topic", color_discrete_sequence=PALETTE,
            labels={"ts": "Date", "posts": "Discussions", "topic": "Topic"},
        )
        fig.update_xaxes(hoverformat="%d %b %Y %I:%M %p")
        st.plotly_chart(style_fig(shade_events(fig, is_demo, cal_events), height=340), width="stretch")
        sil_txt = f" (cluster separation score={sil_score:.3f})" if sil_score is not None else ""
        method_txt = "TF-IDF + LSA(50) + KMeans on posts" if USE_LSA else "TF-IDF + KMeans"
        st.caption(
            f"Topics discovered by {method_txt} (k={best_k}{sil_txt}); comments inherit their parent post's topic. "
            "Low separation scores (~0.06–0.09) are expected on short campus posts with overlapping vocabulary."
        )
        for t_name in lc.topic:
            ex_posts = df[(df.item_type == "post") & (df.topic == t_name)].head(3)
            if not ex_posts.empty:
                with st.expander(f"Example posts: {t_name}"):
                    for _, erow in ex_posts.iterrows():
                        snippet = format_excerpt(erow.text, max_chars=100)
                        st.markdown(f"- `{erow.ts:%d %b %I:%M %p}` ({erow.flair}): {snippet}")

    with tabs[1]:
        st.markdown("<div class='cn-sec-title'>Daily mood & 7-day rolling average</div>", unsafe_allow_html=True)
        d = df.set_index("ts").polarity.resample("D").mean().reset_index()
        d["roll7"] = d["polarity"].rolling(7, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=d["ts"], y=d["polarity"], mode="lines", name="Daily average",
            line=dict(color="rgba(27, 67, 50, 0.28)", width=1.4),
        ))
        fig.add_trace(go.Scatter(
            x=d["ts"], y=d["roll7"], mode="lines", name="7-day rolling average",
            line=dict(color=ACCENT, width=2.6),
        ))
        fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
        fig.update_layout(xaxis_title="Date", yaxis_title="Mood score")
        fig.update_xaxes(hoverformat="%d %b %Y %I:%M %p")
        st.plotly_chart(style_fig(shade_events(fig, is_demo, cal_events), height=310, show_legend=True), width="stretch")

        st.markdown("<div class='cn-sec-title'>Average mood by topic and group</div>", unsafe_allow_html=True)
        campus_cov = (posts_df.campus != "Unspecified").mean() if "campus" in posts_df.columns and not posts_df.empty else 0.0
        heat_dim = st.radio("Group mood heatmap by", ["Campus", "Programme (inferred)", "Post Flair"], horizontal=True, index=0) if not is_demo else "Programme (inferred)"
        group_col = "campus" if heat_dim == "Campus" else ("programme" if heat_dim.startswith("Programme") else "flair")
        group_label = {"campus": "Campus", "programme": "Programme", "flair": "Flair"}[group_col]
        heat = df.pivot_table(index="topic", columns=group_col, values="polarity", aggfunc="mean")
        cnt = df.pivot_table(index="topic", columns=group_col, values="polarity", aggfunc="count", fill_value=0)
        heat_masked = heat.where(cnt >= 5)
        fig_heat = px.imshow(
            heat_masked, color_continuous_scale="RdYlGn", color_continuous_midpoint=0, aspect="auto",
            labels={"x": group_label, "y": "Topic", "color": "Avg mood"},
        )
        st.plotly_chart(style_fig(fig_heat, height=340, show_legend=False), width="stretch")
        cap_parts = ["Cells with fewer than 5 items are greyed out to avoid noisy averages."]
        if group_col == "campus" and not is_demo:
            cap_parts.append(f"Campus known for {campus_cov:.1%} of posts (comments inherit their post's campus).")
        st.caption(" ".join(cap_parts))

        st.markdown("<div class='cn-sec-title'>Activity by hour of day and weekday</div>", unsafe_allow_html=True)
        wd_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        hour_labels = ["12 AM" if h == 0 else ("12 PM" if h == 12 else (f"{h} AM" if h < 12 else f"{h - 12} PM")) for h in range(24)]
        act = (
            df.assign(weekday=df.ts.dt.day_name(), hour=df.ts.dt.hour)
            .pivot_table(index="weekday", columns="hour", values="post_id", aggfunc="count", fill_value=0)
            .reindex(index=wd_order, columns=range(24), fill_value=0)
        )
        act.columns = hour_labels
        fig_wd = px.imshow(
            act, color_continuous_scale="Greens", aspect="auto",
            labels=dict(x="Hour of day (IST)", y="Weekday", color="Items"),
        )
        st.plotly_chart(style_fig(fig_wd, height=320, show_legend=False), width="stretch")

        with st.expander("Live Campus News (Google News RSS)"):
            news = fetch_google_news()
            if news:
                ndf = pd.DataFrame(news)
                nc1, nc2 = st.columns(2)
                nc1.metric("Headlines fetched", len(ndf))
                nc2.metric("Mean headline mood", f"{ndf.polarity.mean():+.2f}")
                ndf_disp = ndf[["title", "published", "polarity"]].copy()
                ndf_disp["title"] = ndf_disp["title"].map(mask_profanity)
                ndf_disp = ndf_disp.rename(
                    columns={"title": "Headline", "published": "Published", "polarity": "Mood score"}
                )
                st.dataframe(ndf_disp, hide_index=True, width="stretch")
            else:
                st.caption("Google News RSS unavailable (offline or `feedparser` not installed).")

    with tabs[2]:
        st.markdown("<div class='cn-sec-title'>User reply network</div>", unsafe_allow_html=True)
        um = df.drop_duplicates("post_id").set_index("post_id")["user_id"]
        edges_df = (
            df[df.reply_to.notna()][["user_id", "reply_to"]]
            .assign(target=lambda x: x.reply_to.map(um))
            .dropna(subset=["target"])
        )
        edges_df = edges_df[edges_df["user_id"] != edges_df["target"]]

        if edges_df.empty:
            st.info("Not enough matched parent-child replies in this filter to build a user reply network.")
        else:
            edges_tuple = tuple(
                (str(u), str(v), int(w))
                for (u, v), w in edges_df.groupby(["user_id", "target"]).size().items()
            )
            net = build_user_network(edges_tuple)

            sc = st.columns(6)
            sc[0].metric("Users", f"{net['n_users']:,}")
            sc[1].metric("Reply edges", f"{net['n_edges']:,}")
            sc[2].metric("Density", f"{net['dens']:.2%}")
            sc[3].metric("Top 5 received", f"{net['top5_share']:.0%}")
            sc[4].metric("Communities", net["n_comms"])
            sc[5].metric("Largest group", f"{net['largest_comm_share']:.0%}")

            pos = net["pos"]
            top_nodes = net["top_nodes"]
            comm_map = net["comm_map"]
            label_map = net["label_map"]
            in_deg = net["in_deg"]

            fig_net = go.Figure()
            wmax = max([w for _, _, w in net["sub_edges"]] + [1])
            for a, b, w in net["sub_edges"]:
                fig_net.add_trace(go.Scatter(
                    x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                    line=dict(width=1 + 5 * w / wmax, color="#CBD5E1"),
                    hoverinfo="none", showlegend=False, opacity=0.7,
                ))
            recv_sub = [in_deg[u] for u in top_nodes]
            rmax = max(recv_sub + [1])
            node_colors = [NET_PALETTE[comm_map.get(u, 0) % len(NET_PALETTE)] for u in top_nodes]
            node_hover = [
                f"{label_map[u]}<br>Replies received: {in_deg[u]}<br>Community: {comm_map.get(u, 0) + 1}"
                for u in top_nodes
            ]
            fig_net.add_trace(go.Scatter(
                x=[pos[u][0] for u in top_nodes],
                y=[pos[u][1] for u in top_nodes],
                mode="markers+text",
                text=[label_map[u] if i < 10 else "" for i, u in enumerate(top_nodes)],
                textposition="top center",
                hovertext=node_hover,
                hoverinfo="text",
                marker=dict(
                    size=[10 + 26 * (in_deg[u] / rmax) for u in top_nodes],
                    color=node_colors,
                    line=dict(width=1.2, color="#FFFFFF"),
                ),
                showlegend=False,
            ))
            fig_net.update_layout(xaxis_visible=False, yaxis_visible=False)
            st.plotly_chart(style_fig(fig_net, height=450, show_legend=False), width="stretch")
            st.caption(
                "Showing the top 40 users by reply activity (top 10 labelled User 1–10; others shown on hover; hashes are never displayed). "
                "Node size = replies received, colour = modularity community, edge width = reply count. "
                "Note: the earlier campus/programme network was dropped because comments inherit their parent post's label, "
                "making cross-group replies zero by construction."
            )

    with tabs[3]:
        st.markdown("<div class='cn-sec-title'>Conversation health</div>", unsafe_allow_html=True)
        if excluded_new_posts > 0 and newest_comment_ts is not None:
            st.caption(
                f"Reply stats exclude {excluded_new_posts} post(s) newer than the newest loaded comment "
                f"({newest_comment_ts:%d %b %I:%M %p} IST) so incomplete threads don't bias them."
            )
        q = complete_posts[complete_posts.is_question]
        c = st.columns(3)
        c[0].metric("Unanswered questions", f"{(q.replies == 0).mean():.0%}" if not q.empty else "N/A")
        med_rep = complete_posts.first_reply_min.median()
        c[1].metric("Median first reply", f"{med_rep:.0f} min" if pd.notna(med_rep) else "N/A")
        top = df.user_id.value_counts()
        c[2].metric("Top 10% users' share", f"{top.head(max(1, len(top) // 10)).sum() / len(df):.0%}")
        a, b = st.columns(2)
        rep_vals = complete_posts.dropna(subset=["first_reply_min"]).query("first_reply_min < 600")
        if not rep_vals.empty:
            fig_hist = px.histogram(
                rep_vals, x="first_reply_min", nbins=35, color_discrete_sequence=[ACCENT_MID],
                title="Time to first reply (under 10 hours)",
                labels={"first_reply_min": "Minutes to first reply", "count": "Posts"},
            )
            a.plotly_chart(style_fig(fig_hist, height=300, show_legend=False), width="stretch")
        else:
            a.info("Not enough matched parent-child timestamps in this filter to plot reply-time histogram.")
        cum = top.cumsum().values / len(df)
        lor = go.Figure(go.Scatter(x=np.arange(1, len(cum) + 1) / len(cum), y=cum, line=dict(color=ACCENT, width=2.4)))
        lor.update_layout(title="Participation concentration", xaxis_title="Share of users (most active first)",
                          yaxis_title="Share of all items")
        b.plotly_chart(style_fig(lor, height=300, show_legend=False), width="stretch")
        if not q.empty:
            uq = (
                q.groupby("topic")
                .agg(questions=("post_id", "size"), unanswered=("replies", lambda s: int((s == 0).sum())))
                .reset_index()
            )
            uq["unanswered_pct"] = (uq["unanswered"] / uq["questions"] * 100).round(1).astype(str) + "%"
            uq_disp = uq.sort_values("questions", ascending=False).rename(columns={
                "topic": "Topic",
                "questions": "Questions",
                "unanswered": "Unanswered",
                "unanswered_pct": "Unanswered (%)",
            })
            st.markdown("<div class='cn-sec-title'>Unanswered questions by topic</div>", unsafe_allow_html=True)
            st.dataframe(uq_disp, hide_index=True, width="stretch")

    with tabs[4]:
        st.markdown("<div class='cn-sec-title'>Community mood comparisons</div>", unsafe_allow_html=True)
        if is_demo:
            polls = demo_poll_data()
            name = st.selectbox("Poll (synthetic demo)", list(polls))
            p = polls[name][polls[name].programme.isin(progs)]
            ct = pd.crosstab(p.programme, p.choice)
            st.plotly_chart(
                style_fig(px.bar(ct, barmode="group", color_discrete_sequence=[ACCENT, ACCENT_LIGHT, CORAL],
                                 labels={"value": "Responses", "programme": "Department", "choice": "Choice"}), height=340),
                width="stretch",
            )
            if ct.shape[0] > 1 and ct.shape[1] > 1:
                _, pv, *_ = chi2_contingency(ct)
                (st.success if pv < 0.05 else st.info)(f"Chi-square p = {pv:.4f}.")
        else:
            st.caption(
                "Indicative, not proof: groups are small and many posts have no inferred campus/programme. "
                "Comparison is run on posts only (mood mix % with post counts shown)."
            )
            dim = st.selectbox(
                "Compare mood across (posts only)",
                ["Campus (excluding Unspecified)", "Programme (inferred, excluding Unspecified)", "Post Flair (top 8)"],
                index=0,
            )
            if dim.startswith("Campus"):
                sub, col = posts_df[posts_df.campus != "Unspecified"], "campus"
                st.caption(f"Campus known for {campus_cov:.1%} of posts.")
            elif dim.startswith("Programme"):
                sub, col = posts_df[posts_df.programme != "Unspecified"], "programme"
            else:
                sub, col = posts_df[posts_df.flair.isin(posts_df.flair.value_counts().head(8).index)], "flair"

            ct = pd.crosstab(sub[col], sub["mood"]).reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
            if ct.shape[0] > 1 and ct.shape[1] > 1 and ct.values.sum() > 0:
                pct = ct.div(ct.sum(axis=1), axis=0) * 100
                long_df = pct.reset_index().melt(id_vars=col, var_name="Mood", value_name="Share (%)")
                cnt_long = ct.reset_index().melt(id_vars=col, var_name="Mood", value_name="Posts")
                long_df["Posts"] = cnt_long["Posts"]
                long_df["Label"] = [f"{p:.0f}% ({c})" if p >= 8 else "" for p, c in zip(long_df["Share (%)"], long_df["Posts"])]

                fig_comp = px.bar(
                    long_df,
                    x=col,
                    y="Share (%)",
                    color="Mood",
                    text="Label",
                    barmode="stack",
                    color_discrete_map={"Positive": ACCENT_LIGHT, "Neutral": "#CBD5E1", "Negative": CORAL},
                    labels={col: {"campus": "Campus", "programme": "Programme", "flair": "Post Flair"}[col]},
                    hover_data={"Posts": True, "Share (%)": ":.1f", "Label": False},
                )
                fig_comp.update_layout(yaxis_range=[0, 100])
                st.plotly_chart(style_fig(fig_comp, height=360), width="stretch")

                chi, pv, *_ = chi2_contingency(ct)
                n_tot = int(ct.values.sum())
                cramers_v = float(np.sqrt(chi / (n_tot * (min(ct.shape) - 1)))) if min(ct.shape) > 1 else 0.0
                plural = {"campus": "campuses", "programme": "programmes", "flair": "flairs"}[col]
                (st.success if pv < 0.05 else st.info)(
                    f"Chi-square test (posts only, n={n_tot:,}): stat = {chi:.2f}, p = {pv:.4f}, Cramér's V = {cramers_v:.3f}. "
                    + (f"Mood mix differs across {plural}." if pv < 0.05 else f"No statistically significant mood difference across {plural}.")
                )
            else:
                st.info("Not enough groups with varied mood in the current filter for a chi-square test.")


dashboard()
