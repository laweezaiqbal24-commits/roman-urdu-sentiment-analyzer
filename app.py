"""
Roman Urdu Sentiment Analyzer - Web App (Streamlit)
Run: streamlit run app.py

Features:
1. Analyze a single comment
2. Fetch and analyze YouTube video comments (no API key required)
3. Paste multiple comments (e.g., from Instagram or Facebook)
4. Upload a CSV or Excel file
"""

from itertools import islice
import joblib
import pandas as pd
import streamlit as st
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader
from train_utils import clean_text

st.set_page_config(page_title="Roman Urdu Sentiment Analyzer", page_icon="💬", layout="centered")

EMOJI = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}
COLOR = {"Positive": "green", "Negative": "red", "Neutral": "gray"}
LABELS = ["Positive", "Negative", "Neutral"]


@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.pkl")


saved = load_model()
model, model_name = saved["model"], saved["name"]


def predict(texts):
    """Predict sentiment for a list of texts."""
    return model.predict([clean_text(t) for t in texts])


def fetch_youtube_comments_live(url, max_comments=0, progress_bar=None, status_box=None):
    """
    Fetch comments without a YouTube API key while updating the progress bar and total count live.
    max_comments == 0 fetches all available comments (up to a safety cap of 2000).
    """
    downloader = YoutubeCommentDownloader()
    cap = 2000 if max_comments == 0 else max_comments
    stream = islice(downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR), cap)

    comments = []
    for item in stream:
        txt = item.get("text", "").strip()
        if txt:
            comments.append(txt)
            count = len(comments)
            if status_box is not None:
                status_box.info(f"Fetching comments... Total comments: **{count}**")
            if progress_bar is not None:
                pct = min(int((count / cap) * 100), 95)
                progress_bar.progress(pct)

    return comments


def show_results(df, col):
    """Display summary metrics, chart, categorized tables, and a CSV download button."""
    df = df.dropna(subset=[col]).copy()
    df = df[df[col].astype(str).str.strip() != ""]
    if df.empty:
        st.warning("No valid comments found.")
        return
    df["Sentiment"] = predict(df[col].astype(str).tolist())

    total = len(df)
    counts = df["Sentiment"].value_counts().reindex(LABELS, fill_value=0)

    st.subheader(f"Results: {total} comments")
    for box, label in zip(st.columns(3), LABELS):
        n = int(counts[label])
        box.metric(f"{EMOJI[label]} {label}", f"{n}  ({n / total:.0%})")

    st.bar_chart(counts)

    st.subheader("Comments by Sentiment")
    for label in ("Negative", "Positive", "Neutral"):
        part = df[df["Sentiment"] == label][[col]]
        with st.expander(f"{EMOJI[label]} {label} ({len(part)})", expanded=(label == "Negative")):
            st.dataframe(part, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download Results (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="sentiment_results.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------
# PAGE
# ---------------------------------------------------------------
st.title("💬 Roman Urdu Sentiment Analyzer")
st.caption(f"Model: {model_name}  |  Classifies Roman Urdu comments as Positive, Negative, or Neutral")

tab1, tab2, tab3, tab4 = st.tabs(["✍️ Single Comment", "▶️ YouTube Link", "📋 Paste Comments", "📁 Upload File"])

# TAB 1: SINGLE COMMENT
with tab1:
    text = st.text_area("Enter your text:", placeholder="e.g. yeh product bohat acha hai, delivery bhi jaldi hui")
    if st.button("Analyze") and text.strip():
        pred = predict([text])[0]
        st.markdown(f"### Result: :{COLOR[pred]}[{pred} {EMOJI[pred]}]")

    st.divider()
    st.write("**Examples:**")
    examples = ["kya zabardast service hai, shukriya", "bilkul bakwas cheez hai, paise zaya", "parcel kal pohanch jayega"]
    for ex, p in zip(examples, predict(examples)):
        st.write(f"• {ex} → **{p} {EMOJI[p]}**")

# TAB 2: YOUTUBE LINK (NO API KEY REQUIRED)
with tab2:
    st.write("Enter a YouTube video URL—no API key required.")
    yt_url = st.text_input("YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=...")
    limit = st.slider(
        "How many comments to check? (0 = All comments)",
        min_value=0,
        max_value=500,
        value=0,
        step=10,
    )

    if st.button("Analyze YouTube Comments") and yt_url.strip():
        status_box = st.empty()
        progress_bar = st.progress(0)
        try:
            comments = fetch_youtube_comments_live(
                yt_url.strip(),
                max_comments=limit,
                progress_bar=progress_bar,
                status_box=status_box,
            )
        except Exception as e:
            progress_bar.empty()
            st.error(f"Error fetching comments: {e}")
            st.stop()

        if not comments:
            progress_bar.empty()
            status_box.warning("No comments found or comments are disabled for this video.")
        else:
            status_box.success(f"Total comments fetched: **{len(comments)}** — analyzing sentiment...")
            progress_bar.progress(100)
            show_results(pd.DataFrame({"Comment": comments}), "Comment")

# TAB 3: PASTE COMMENTS
with tab3:
    st.write("Copy comments from Instagram, Facebook, or elsewhere and paste them below. Put **one comment per line**.")
    pasted = st.text_area("Comments:", height=220, placeholder="bohat acha product hai\nbakwas service\norder kab aayega")
    if st.button("Analyze All") and pasted.strip():
        lines = [l.strip() for l in pasted.splitlines() if l.strip()]
        show_results(pd.DataFrame({"Comment": lines}), "Comment")

# TAB 4: UPLOAD FILE
with tab4:
    st.write("Upload a CSV or Excel file containing a column of comments.")
    file = st.file_uploader("Choose a file", type=["csv", "xlsx"])
    if file is not None:
        try:
            df = pd.read_csv(file, encoding_errors="ignore") if file.name.endswith(".csv") else pd.read_excel(file)
        except Exception as e:
            st.error(f"Error reading file: {e}")
            st.stop()
        if df.empty:
            st.warning("The uploaded file is empty.")
            st.stop()
        text_cols = [c for c in df.columns if df[c].dtype == object] or list(df.columns)
        default = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
        col = st.selectbox("Select the column containing comments:", text_cols, index=text_cols.index(default))
        if st.button("Analyze File Comments"):
            show_results(df, col)