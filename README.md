# ChristNet — Campus Conversation Intelligence Dashboard

**MCA411-2 Python Programming · Component 3: Smart Dashboard Application Development**  
Student: Denzil Deepak A (`2647216`) · CHRIST University  
Live app: https://christnet-dashboard.streamlit.app/  
GitHub: https://github.com/Denzils-repo/christnet_dashboard

## What It Is
ChristNet is an independent, **read-only student analytics dashboard** (not a social platform — no posting, feeds, or user accounts, and not officially affiliated with or endorsed by CHRIST University) that tracks how campus conversations on `r/ChristUniversity` evolve: topic lifecycles, sentiment trends, user reply networks, conversation health, and statistical mood comparisons.

---

## Real vs Demo Data
- **Real Data (Default):**
  - **Committed snapshot:** `data/posts.parquet` (**1,593 posts**) and `data/comments.parquet` (**7,406 comments**) covering `2026-08-31` → `2026-11-29` IST.
  - **Live updates:** Checks [Arctic Shift](https://arctic-shift.photon-reddit.com) on session open, on **`Refresh now`** (30s cooldown), and optionally every **5 minutes** via a shared server-side cache. If the API is rate-limited or unreachable, the header honestly displays *"Archive snapshot through … · live check failed, retrying in N min"* and only shows *"last post N min ago"* after a successful live check.
  - **Live campus news:** Google News RSS (`feedparser`) for `"CHRIST University Bangalore"`.
- **Demo Data (Fallback):**
  - Clearly labelled **`Demo (Synthetic)`** in the sidebar and header. Uses 90 days of generated campus posts and synthetic polls for offline demonstration. Never mixed silently with real data.

---

## How Data Was Collected
- Historical posts and comments were fetched from Arctic Shift's `/api/posts/search` and `/api/comments/search` endpoints using [fetch_data.py](fetch_data.py) with small-page pagination (`limit=10`), sleep between requests, exponential backoff on `429`/`422`/5xx, and incremental Parquet checkpoints.
- You can also upload an Arctic Shift `.jsonl`/`.json` dump under **Advanced** in the sidebar (used for history, with the API used only for live updates).

---

## Method Summary
- **Topic Discovery (`Tab 1: Topic lifecycle`):** Fit on **posts only** using `TfidfVectorizer` (custom campus/Reddit noise-word filter) → `TruncatedSVD(50)` + `Normalizer` (LSA) → `KMeans` at `k=8` (selected via 5-seed Adjusted Rand Index stability `0.5900`). Topic names are generated automatically from the top 3 terms per cluster and can vary slightly between runs/library versions. Comments inherit their parent post's topic via `reply_to`. Weekly stages (`Emerging`, `Peaking`, `Fading`, `Dormant`, `Evergreen`, `Too few to tell`) include a minimum-volume guard.
- **Mood & Activity (`Tab 2: Mood & activity`):** `0.5 * whole-post + 0.5 * mean(sentence)` VADER compound score with a 13-term campus/Hinglish lexicon (`cooked`, `backlog`, `detained`, `chill`, `maza`, etc.), contextual `"fine"` replacement near attendance, and a `-0.30` cap on attendance-trouble (`<75%`/detained/condonation) posts. Includes a 7-day rolling average, topic × group heatmap (`<5` items greyed out), and 12-hour IST hour × weekday heatmap.
- **User Reply Network (`Tab 3: Discussion network`):** Directed/undirected `networkx` graph of user-to-user replies (`reply_to` → parent `user_id`, top 40 users labelled `User 1–40`, sized by replies received, coloured by `greedy_modularity_communities`).
- **Conversation Health (`Tab 4`):** Unanswered question rate, median time to first reply, reply-time histogram, participation concentration (Lorenz curve), and unanswered questions by topic.
- **Community Comparisons (`Tab 5`):** 100% stacked mood-mix bars on **posts only** with chi-square test and Cramér's V effect size.

---

## Limitations
- **Weak topic separation:** Silhouette scores (~`0.06–0.09`) are naturally low on short, overlapping Reddit posts.
- **Sentiment on Hinglish/slang:** Even with the campus lexicon, VADER is English-centric and can misscore code-switched Hinglish or sarcasm.
- **Inferred dimensions:** Reddit has no department or campus field; `Campus` (~`32%` post coverage) and `Programme` (~`35%` post coverage) are inferred from flairs/keywords, and comments inherit their post's label.
- **Volunteer-run API:** Live updates depend on Arctic Shift, which has no uptime guarantees and rate-limits heavy queries.

---

## Content and Privacy
- Public `r/ChristUniversity` data only; `[deleted]`/`[removed]` authors are dropped.
- All usernames are salted-hashed (`u_<12 hex>`) before storage or display (`HASH_SALT` in `.streamlit/secrets.toml`, never committed; random per-session salt if unset).
- Text columns are scrubbed for PII (`[email]`, `[url]`, `[phone]`, `[id]`, `[handle]`) in both the committed snapshots and live/uploaded ingestion.
- **Display-only profanity masking & Posts explorer:** `mask_profanity()` / `format_excerpt()` masks a small curated English + Hinglish word list on dashboard previews (~100-char snippets; >2 masked words show `[post hidden: profanity]`) without altering stored data, topics, or sentiment scores. The full-screen **Posts explorer** shows original public Reddit text (with an optional `"Mask strong language"` switch defaulting OFF and commenters labelled `Commenter A/B/C` — never usernames or hashes). Redaction (`[email]`, `[url]`, `[phone]`, `[id]`, `[handle]`) is applied at ingestion; masking is display-level only, word lists have limits, and displayed excerpts are public Reddit text that may still be searchable.

---

## How to Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run automated tests
python tests/test_app.py

# Launch dashboard
streamlit run app.py
```

---

## Screenshots

| Desktop (`1440px`) | Mobile (`390px`) |
|---|---|
| ![Desktop overview](docs/screenshots/desktop_top.png) | ![Phone overview](docs/screenshots/phone_top.png) |

Additional tab screenshots are in [docs/screenshots/](docs/screenshots/).

---

## Credits
- [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) (Reddit archive API)
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment)
- [Streamlit](https://streamlit.io), [Plotly](https://plotly.com), [NetworkX](https://networkx.org), [scikit-learn](https://scikit-learn.org), [SciPy](https://scipy.org), [feedparser](https://github.com/kurtmckee/feedparser)
