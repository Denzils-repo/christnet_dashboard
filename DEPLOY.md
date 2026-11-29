# Deploying ChristNet to Streamlit Community Cloud

## 1. Push Repository to GitHub
1. Create a new public (or private) GitHub repository (e.g., `christnet`).
2. Add the remote and push `main`:
   ```bash
   git remote add origin git@github.com:<your-username>/christnet.git
   git push -u origin main
   ```
3. Confirm `data/posts.parquet` and `data/comments.parquet` are in the repository (Streamlit Cloud's filesystem is ephemeral, so the committed snapshot guarantees the app works immediately even if Arctic Shift is temporarily down).

---

## 2. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Fill in the deployment settings:
   - **Repository:** `<your-username>/christnet`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** Pick **`3.12`** (compatible ranges in `requirements.txt` support Python `3.11`–`3.14`; tested locally on Python `3.14.10`).

---

## 3. Configure Secrets
In **App Settings → Secrets**, paste the following TOML block (copy the value from your local `.streamlit/secrets.toml`):

```toml
HASH_SALT = "<same value as my local .streamlit/secrets.toml>"
```

---

## 4. Verify Deployment
1. Click **Deploy** and wait for dependencies in `requirements.txt` to install.
2. Confirm the header shows `Real (r/ChristUniversity)` with the CHRIST logo in the sidebar.
3. Click through all 5 tabs (`Topic lifecycle`, `Mood & activity`, `Discussion network`, `Conversation health`, `Community comparisons`) and toggle `Demo (Synthetic)` to verify both modes work cleanly.
