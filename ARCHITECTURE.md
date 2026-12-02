# ChristNet — Architecture & Viva Walkthrough

---

## 1. Data-Flow Diagram

```text
  [Arctic Shift API]  (live r/ChristUniversity posts & comments)
          │
          ▼  (small pages + sleep + backoff on 429/422)
   [fetch_data.py]
          │
          ▼  (incremental checkpoints)
  [data/posts.parquet & data/comments.parquet]  ◄──(or user-uploaded .jsonl/.json dump)
          │
          ▼  (normalize IDs, IST time, salted-hash users, VADER mood, programme keywords)
   [data_loader.py] ──► (also polls Arctic Shift every 60s via fetch_live_updates)
          │
          ▼  (unified DataFrame: post_id, ts, user_id, programme, text, polarity, reply_to, ...)
      [app.py]
          ├──► Tab 1 (Topic lifecycle): TF-IDF + LSA(50) + KMeans (k=8) → stage table + area chart + examples
          ├──► Tab 2 (Mood & activity): Daily + 7-day rolling VADER mood + masked heatmap + hour×weekday + News RSS
          ├──► Tab 3 (Discussion network): NetworkX user reply graph (top 40 users, modularity communities)
          ├──► Tab 4 (Conversation health): Unanswered %, first-reply histogram, Lorenz curve, unanswered by topic
          └──► Tab 5 (Community comparisons): 100% stacked mood mix + posts-only chi-square & Cramér's V
```

---

## 2. Every Function Explained (Plain English + Inputs/Outputs)

### `fetch_data.py` (Downloads historical data from Arctic Shift)
- `_save_df(df, stem)` — Saves a table to `data/<stem>.parquet` (or `.csv` if Parquet isn't available). **In:** DataFrame, filename stem. **Out:** Saved file `Path`.
- `_load_existing(stem)` — Reads an already-saved Parquet or CSV file so we don't re-download old data. **In:** filename stem. **Out:** DataFrame (empty if none exists).
- `fetch_endpoint(kind, subreddit, after, before, limit, sleep_sec, max_retries, on_checkpoint)` — Fetches pages of posts or comments starting after a timestamp, slowing down and shrinking page size if the server is busy. **In:** endpoint type (`"posts"`/`"comments"`) and pagination settings. **Out:** list of raw JSON dicts.
- `sync_kind(kind, days, limit)` — Resumes from the newest cached timestamp (or `days` ago), fetches new items, removes duplicate IDs, and saves the combined table. **In:** `"posts"` or `"comments"`, optional days window. **Out:** combined DataFrame.
- `main()` — Parses command-line flags (`--days`, `--limit`), syncs posts and comments, and prints row counts and IST date ranges. **In:** CLI args. **Out:** None (prints summary).

### `data_loader.py` (Cleans, anonymizes, and enriches data)
- `_get_salt()` — Reads the secret hashing salt from Streamlit secrets or environment variables (with a default fallback). **In:** None. **Out:** salt string.
- `hash_author(author, salt)` — Scrambles a Reddit username with SHA-256 + salt (a one-way fingerprint) so real usernames are never shown. **In:** raw username, optional salt. **Out:** `"u_<12 hex chars>"`.
- `score_sentiment(text)` — Computes `0.5 * whole-post + 0.5 * mean(sentence)` **VADER** compound score with a campus slang/Hinglish lexicon, contextual `"fine"` replacement near attendance/fined, and a `-0.30` cap on attendance-trouble posts (`below`/`short`/`detained`/`debarred`/`condonation` or `<75%`). **In:** text string. **Out:** float in `[-1.0, +1.0]`.
- `infer_programme(text)` — Checks text against keyword patterns (BBA, BCom, BCA, MCA, Law, etc.) to guess the student's academic programme. **In:** text string. **Out:** programme label or `"Unspecified"`.
- `_norm_id(raw_id, prefix)` — Adds Reddit's standard `t3_` (post) or `t1_` (comment) prefix if missing so parent-child reply links always match. **In:** raw ID, prefix. **Out:** normalized ID string or `None`.
- `redact_pii(text)` — Replaces emails, URLs, phone numbers, 10+ digit numbers, register numbers, and `u/`/`@` handles with `[email]`, `[url]`, `[phone]`, `[id]`, `[handle]` so no PII reaches the dashboard. **In:** text string. **Out:** redacted string.
- `format_full_post(text, mask)` — Returns full post/comment text for the Posts explorer, optionally applying display-only profanity masking (`[post hidden: profanity]` when >2 masked words). **In:** text string, bool. **Out:** string.
- `build_comment_tree(df, root_post_id, max_depth)` — Builds an oldest-first, depth-indented (up to 3 levels) reply thread for a post using `reply_to`, labelling commenters `Commenter A/B/C` per thread without exposing `user_id` hashes. **In:** DataFrame, root post ID. **Out:** list of comment dicts.
- `_clean_text(s)` — Strips whitespace, turns `[deleted]`/`[removed]`/`NaN` into an empty string, and runs `redact_pii`. **In:** raw cell value. **Out:** clean redacted string.
- `normalize_posts(raw, salt)` — Filters out deleted authors/empty posts, converts UTC timestamps to naive IST, hashes users, and computes sentiment and programme. **In:** raw posts DataFrame. **Out:** dashboard-schema DataFrame.
- `normalize_comments(raw, post_meta, salt)` — Does the same for comments, links `reply_to` to parent IDs, and inherits the parent post's programme/flair if the comment didn't mention one. **In:** raw comments DataFrame + optional posts metadata. **Out:** dashboard-schema DataFrame.
- `_read_table(stem)` — Reads `data/<stem>.parquet` or `.csv` safely. **In:** filename stem. **Out:** DataFrame.
- `load_archive_data()` — Loads local posts + comments, normalizes both, merges them, and sorts by time. **In:** None. **Out:** unified DataFrame.
- `load_uploaded_dump(file_obj)` — Parses a user-uploaded Arctic Shift `.jsonl` or `.json` file into the same unified schema. **In:** uploaded file object or path. **Out:** unified DataFrame.
- `fetch_live_updates(after_utc, post_meta)` — Queries Arctic Shift once for posts and comments newer than `after_utc`, returning an error message instead of crashing if the API fails. **In:** Unix epoch timestamp, optional posts metadata. **Out:** `(new_items_df, error_message_or_None)`.

### `app.py` (The Streamlit dashboard)
- `_bump(d, lo, hi)` — *(Demo only)* Creates a smooth bell-shaped spike between `lo` and `hi` days ago. **In:** day offset, start/end day. **Out:** weight float.
- `_topic_weights(d, days)` — *(Demo only)* Mixes synthetic topic probabilities by day. **In:** days ago. **Out:** dict of topic weights.
- `_make_demo_post(rng, ts, d, users)` — *(Demo only)* Generates one fake campus post. **In:** random generator, timestamp, day offset, user dict. **Out:** post dict.
- `build_demo_base(days)` — *(Demo only)* Generates 90 days of synthetic posts with simulated reply chains. **In:** number of days. **Out:** `(demo_df, users_dict)`.
- `add_demo_live_posts(n)` — *(Demo only)* Appends `n` new synthetic posts to `st.session_state.demo_df`. **In:** count `n`. **Out:** None.
- `demo_poll_data()` — *(Demo only)* Generates fake poll answers for Demo mode. **In:** None. **Out:** dict of poll DataFrames.
- `_archive_mtime_key()` — Checks the last-modified times of `posts.parquet` and `comments.parquet` so Streamlit auto-reloads when background fetches finish. **In:** None. **Out:** `(posts_mtime, comments_mtime)`.
- `get_cached_archive(_mtime_key)` — Caches `load_archive_data()` in memory until the underlying files change. **In:** mtime tuple. **Out:** unified DataFrame.
- `fetch_google_news(query, limit)` — Fetches recent Google News RSS headlines for CHRIST University and scores each headline with VADER (cached 5 minutes). **In:** search query, max items. **Out:** list of headline dicts.
- `load_calendar_events()` — *(Optional future work, off by default)* Reads `calendar.json` if present (not used by default because exam/CIA dates differ by programme and trimester). **In:** None. **Out:** list of `(name, start_ts, end_ts)`.
- `fit_topic_model(texts, cache_tag, use_lsa)` — Fits **TF-IDF** on posts only, reduces to 50 **LSA** (`TruncatedSVD` + `Normalizer`) dimensions (`USE_LSA=True`), and runs **KMeans** at `k=8` (chosen for highest 5-seed ARI stability `0.5900` vs `0.4811` at `k=10` and `0.5113` at `k=14`; `use_lsa=False` runs the old raw TF-IDF `k=4..10` search for comparison). **In:** tuple of post texts, cache key, LSA flag. **Out:** `(vec, svd, norm, km, topic_names, best_k, silhouette_score)`.
- `assign_topics(df, vec, svd, norm, km, topic_names)` — Predicts topics on posts, propagates each post's topic down comment reply chains (`reply_to`), and predicts orphan comments from their own text. **In:** DataFrame and fitted model parts. **Out:** topic `Series`.
- `lifecycle(df, ref_ts)` — Compares each topic's volume over the last 10 weeks to label it Emerging, Peaking, Fading, Dormant, or Evergreen. **In:** DataFrame, reference timestamp. **Out:** summary DataFrame.
- `reply_stats(df)` — Matches each comment's `reply_to` to its parent's timestamp to compute reply counts, minutes to first reply, and whether the item is a question (`?`). **In:** DataFrame. **Out:** DataFrame with `replies`, `first_reply_min`, `is_question`.
- `shade_events(fig, is_demo, cal_events)` — Draws vertical shaded bands on Plotly charts for academic events (from `calendar.json` in Real mode, or `DEMO_EVENTS` in Demo mode). **In:** Plotly figure, mode flag, events list. **Out:** updated Plotly figure.
- `dashboard()` — Runs on a live timer (`@st.fragment(run_every=...)`), applies sidebar filters, runs topic/reply/lifecycle analysis, and renders the 5 tabs. **In:** None (reads `st.session_state` and sidebar widgets). **Out:** None (renders UI).

---

## 3. End-to-End Trace of One Real Post

Let's trace real `r/ChristUniversity` post **`1w3k0x4`** from `data/posts.parquet`:

1. **Raw Arctic Shift fields:**
   - `id`: `"1w3k0x4"`
   - `created_utc`: `1788196159`
   - `author`: `<raw Reddit handle>` (never stored in the dashboard)
   - `title`: `"Low Attendance"`
   - `selftext`: `"We have a subject in BBA - excel . There is no midsem in that subject and my attendance is 73.3 % \nWhat consequences would I have to face in that situation?"`
   - `link_flair_text`: `"Delhi-NCR"`, `score`: `4`, `num_comments`: `2`
2. **Cleaning & normalization (`normalize_posts` in `data_loader.py`):**
   - `post_id`: `"t3_1w3k0x4"` (`t3_` prefix added)
   - `ts`: `2026-08-31 22:39:19` (converted from Unix epoch to `Asia/Kolkata`, naive)
   - `user_id`: `"u_5240ade75766"` (salted SHA-256 hash of author)
   - `text`: `"Low Attendance\nWe have a subject in BBA - excel ..."`
   - `polarity`: `-0.0772` (VADER compound score; slightly negative because of `"Low"` and `"consequences"`, so `mood` = `"Negative"` since `< -0.05`)
   - `programme`: `"BBA"` (matched `\bbba\b`)
   - `flair`: `"Delhi-NCR"`, `item_type`: `"post"`, `reply_to`: `None`
3. **Topic clustering (`fit_topic_model` in `app.py`):**
   - `TfidfVectorizer` removes stop words/noise and scores words like `attendance`, `subject`, `midsem`.
   - `KMeans` assigns it to a cluster whose name is generated automatically from the top 3 TF-IDF terms (e.g. `attendance / fine / clubs` at time of writing; exact cluster labels can vary slightly across library versions).
4. **Where it appears on each tab:**
   - **Tab 1 (Topic lifecycle):** Counted under its assigned topic cluster in the weekly volume table and stacked area chart.
   - **Tab 2 (Mood & activity):** Contributes `-0.0772` to the `2026-08-31` point on the daily sentiment line chart and its topic's `Delhi-NCR` cell in the heatmap.
   - **Tab 3 (Discussion network):** Links replies to `t3_1w3k0x4`'s hashed `user_id` (`u_5240ade75766`), contributing to the anonymised **User reply network** (`User 1..40`, greedy modularity communities). *(Lesson learned: an earlier campus/programme network was dropped because comments inherit their post's label, making cross-group replies zero by construction.)*
   - **Tab 4 (Conversation health):** Counted as an answered question (`is_question=True`, `replies=2`, `first_reply_min=412.75`), and its `user_id` contributes to the participation concentration curve.
   - **Tab 5 (Community comparisons):** Adds +1 to the `Delhi-NCR` Negative segment in the 100% stacked mood mix and the posts-only chi-square + Cramér's V test.

---

## 4. Top 5 Viva Questions (Honest Answers & Limitations)

1. **Why VADER instead of TextBlob or an LLM?**
   - *Answer:* VADER is fast (runs on 9,000 items in ~1 second without a GPU or API key) and is built for informal social-media text (caps, punctuation, slang).
   - *Limitation:* It is English-only, so Hinglish (e.g., *"bhai attendance lag gayi"*), campus acronyms, and sarcasm can be misscored.
2. **Why KMeans instead of LDA or BERTopic?**
   - *Answer:* KMeans on TF-IDF is lightweight, deterministic (`random_state=0`), needs no heavy transformer downloads on Streamlit Cloud, and runs fast enough for live re-clustering.
   - *Limitation:* Hard clustering forces every post into one topic, and short Reddit comments can pull clusters toward generic words (which is why we added `NOISE_WORDS`).
3. **Why is silhouette low (~0.06–0.09) and why did we pick `k=8`?**
   - *Answer:* Silhouette scores on short, noisy Reddit posts are naturally low (weak cluster structure) because posts share overlapping campus vocabulary (*exam*, *sem*, *help*). Note that raw TF-IDF and LSA silhouettes cannot be compared directly because they live in different feature spaces. We chose `k=8` using a 5-seed Adjusted Rand Index (ARI) stability test (`0.5900` at `k=8` vs `0.4811` at `k=10` and `0.5113` at `k=14`), which also keeps all 8 topics large (89–437 posts) and readable.
   - *Limitation:* Hard clustering still forces multi-topic posts into one bucket, and topics with `<30` posts in filtered views are merged into `"Other / small topics"`.
4. **How are lifecycle stages decided?**
   - *Answer:* Simple, transparent rules comparing the latest 7 days (`w[0]`) against last week (`w[1]`), 4 weeks ago (`w[4]`), and the 10-week mean/max (`Emerging`, `Peaking`, `Fading`, `Dormant`, `Evergreen`).
   - *Limitation:* Sensitive to small counts — a topic with 2 posts last week and 4 this week looks like `+100%`, which is why `Emerging` requires `last > 5`.
5. **Why is `programme` inferred instead of exact?**
   - *Answer:* Reddit posts don't have a structured "Department" field. Keyword regexes catch ~27% of posts/threads (and comments inherit from their parent post), while the rest stay `Unspecified`.
   - *Limitation:* Many general campus posts (mess, parking, gate) don't mention a degree, so we also offer **Post Flair** (`HELP`, `Central Campus`, `Exam`, `Yeshwantpur`, etc.) in Tabs 2, 3, and 5.

---

## 5. Five Small Experiments to Try

1. **Change `k` range in `app.py` (`fit_topic_model`):** Change `k_min, k_max = 4, min(10, ...)` to `k_min, k_max = 5, 5` (fixed `k=5`). *What you'll see:* Broader, merged topic names in Tab 1 and fewer stacked colors in the area chart.
2. **Change lifecycle thresholds in `app.py` (`lifecycle`):** Change `if last > 2 * base and last > 5:` to `if last > 1.3 * base and last > 2:`. *What you'll see:* More topics in the Tab 1 table get tagged `Emerging` instead of `Evergreen`.
3. **Adjust VADER mood cutoffs in `app.py` (`dashboard`):** Change `pd.cut(df.polarity, [-2, -0.05, 0.05, 2], ...)` to `[-2, -0.2, 0.2, 2]`. *What you'll see:* The `Neutral` bar in Tab 5 grows much larger, and the chi-square p-value changes.
4. **Filter out `Unspecified` in the sidebar:** Deselect `Unspecified` in the `Programme (inferred)` multiselect. *What you'll see:* Metrics drop to only degree-specific discussions (~27% of items), and the Tab 3 network becomes much cleaner.
5. **Test offline resilience:** Turn off Wi-Fi (or pass a bogus URL in `fetch_live_updates`) with `Live updates` toggled ON. *What you'll see:* A non-blocking notice (`Live source unavailable...; last successful update: HH:MM:SS IST`), while all 5 tabs keep working from the Parquet snapshot.

---

## 6. How Live Refresh and Caching Work

- **Gentle, good-citizen live design:** Arctic Shift is a free, volunteer-run API, so instead of 60s per-session polling, the app fetches once on session open, on **`Refresh now`** (with a 30s cooldown), and optionally every **5 minutes** (`@st.fragment(run_every="300s")`, stopped when toggled off).
- **Shared server-side cache (`_SHARED_LIVE_STATE` + `threading.Lock`):** Multiple browser tabs or user sessions share **one** Arctic Shift request per 5-minute window. Repeated `Refresh now` clicks within 30s return a `"Checked N seconds ago, please wait."` notice without hitting the API.
- **Incremental fetch, dedupe & backoff:** `fetch_live_updates(after_utc)` queries only items newer than the latest `created_utc`, runs PII redaction, hashing, and VADER **only on new rows**, and deduplicates by `post_id`. On `429`/`422`/`5xx`, exponential backoff pauses polling (60s → up to 600s); each call has an <=8s timeout (~10s total budget) and falls back to cached data with the last successful IST time.
- **Two cache layers:**
  - `@st.cache_data`: Caches `load_archive_data()` (keyed by Parquet file mtime) and Google News RSS (`ttl=300`).
  - `@st.cache_resource`: Caches the fitted TF-IDF + LSA(50) + KMeans model once from the snapshot (keyed by `topic_refit_n`, so it only refits when `"Re-fit topics"` is clicked).

### Persistence & Restart Behaviour
- **GitHub snapshot (disk):** `data/posts.parquet` and `data/comments.parquet` are read-only at runtime. The app **never** writes back to Parquet files or GitHub.
- **Server memory (process-wide):** `_SHARED_LIVE_STATE` (protected by `threading.Lock`) holds the 5-minute fetch timestamp, backoff state, and any live items fetched since server boot; `@st.cache_data` caches the Parquet load and network graph; `@st.cache_resource` caches the fitted topic model.
- **Session memory (`st.session_state`):** Holds `real_df` (snapshot + live-merged items for that session), explorer page/filters, and `topic_refit_n`.
- **On server restart:** All server and session memory resets cleanly back to the committed GitHub Parquet snapshot, and live updates resume from the snapshot's latest `created_utc`.

### Content and Privacy Note
- Usernames are salted-hashed (`u_<12 hex>`), and profanity masking (`mask_profanity` / `format_excerpt`) is display-only so it never alters topic clustering or VADER sentiment. A curated word list has limits (novel slang/typos may not match), and displayed excerpts are public Reddit text that may be searchable.
