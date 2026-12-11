"""
Roman Urdu Sentiment Analyzer - Web App (Streamlit)
Run: streamlit run app.py

Chaar features:
1. Ek comment check karo
2. YouTube video ka link do -> app khud comments nikal ke check kare
3. Bohat saare comments paste karo (Instagram / Facebook se copy kar ke)
4. Poori file (CSV / Excel) upload karo
"""

import os
import re
import joblib
import requests
import pandas as pd
import streamlit as st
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
    """Bohat saare comments ek saath check karo."""
    return model.predict([clean_text(t) for t in texts])


def show_results(df, col):
    """Ginti, chart, alag lists aur download button dikhao."""
    df = df.dropna(subset=[col]).copy()
    df = df[df[col].astype(str).str.strip() != ""]
    if df.empty:
        st.warning("Koi comment nahi mila.")
        return
    df["Sentiment"] = predict(df[col].astype(str).tolist())

    total = len(df)
    counts = df["Sentiment"].value_counts().reindex(LABELS, fill_value=0)

    st.subheader(f"Nateeja: {total} comments")
    for box, label in zip(st.columns(3), LABELS):
        n = int(counts[label])
        box.metric(f"{EMOJI[label]} {label}", f"{n}  ({n / total:.0%})")

    st.bar_chart(counts)

    st.subheader("Alag alag comments")
    for label in ("Negative", "Positive", "Neutral"):
        part = df[df["Sentiment"] == label][[col]]
        with st.expander(f"{EMOJI[label]} {label} ({len(part)})", expanded=(label == "Negative")):
            st.dataframe(part, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Result download karo (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="sentiment_results.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------
# YOUTUBE: link se video ID nikalo, phir official API se comments lao
# ---------------------------------------------------------------
def get_video_id(url):
    """youtube.com/watch?v=ID, youtu.be/ID, /shorts/ID, /live/ID, /embed/ID sab chalte hain."""
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"/(?:shorts|live|embed)/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()
    return None


def fetch_youtube_comments(video_id, api_key, limit):
    """YouTube Data API v3 se top-level comments lao (100 ek page mein)."""
    comments, token = [], None
    while len(comments) < limit:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "key": api_key,
            "maxResults": 100,
            "textFormat": "plainText",
            "order": "relevance",
        }
        if token:
            params["pageToken"] = token
        r = requests.get("https://www.googleapis.com/youtube/v3/commentThreads", params=params, timeout=20)
        data = r.json()
        if "error" in data:
            reason = (data["error"].get("errors") or [{}])[0].get("reason", "")
            messages = {
                "commentsDisabled": "Is video pe comments band hain.",
                "videoNotFound": "Video nahi mili. Link check karein.",
                "quotaExceeded": "Aaj ki free limit khatam ho gayi. Kal dobara try karein.",
                "keyInvalid": "API key ghalat hai.",
            }
            raise RuntimeError(messages.get(reason, data["error"].get("message", "YouTube se error aaya.")))
        for item in data.get("items", []):
            s = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({"Comment": s["textDisplay"], "Likes": s.get("likeCount", 0)})
        token = data.get("nextPageToken")
        if not token:
            break
    return pd.DataFrame(comments[:limit])


# ---------------------------------------------------------------
# PAGE
# ---------------------------------------------------------------
st.title("💬 Roman Urdu Sentiment Analyzer")
st.caption(f"Model: {model_name}  |  Roman Urdu comments ka mood batata hai: khush, naraz ya normal")

tab1, tab2, tab3, tab4 = st.tabs(["✍️ Ek comment", "▶️ YouTube link", "📋 Paste karo", "📁 File"])

# TAB 1: EK COMMENT
with tab1:
    text = st.text_area("Apna jumla likhein:", placeholder="e.g. yeh product bohat acha hai, delivery bhi jaldi hui")
    if st.button("Analyze karo") and text.strip():
        pred = predict([text])[0]
        st.markdown(f"### Result: :{COLOR[pred]}[{pred} {EMOJI[pred]}]")

    st.divider()
    st.write("**Examples:**")
    examples = ["kya zabardast service hai, shukriya", "bilkul bakwas cheez hai, paise zaya", "parcel kal pohanch jayega"]
    for ex, p in zip(examples, predict(examples)):
        st.write(f"• {ex} → **{p} {EMOJI[p]}**")

# TAB 2: YOUTUBE LINK
with tab2:
    url = st.text_input("YouTube video ka link:", placeholder="https://www.youtube.com/watch?v=...")
    api_key = st.text_input(
        "YouTube API key:",
        value=os.environ.get("YOUTUBE_API_KEY", ""),
        type="password",
        help="Google Cloud Console se free milti hai. Har dafa likhna na pare to YOUTUBE_API_KEY naam ka environment variable bana lein.",
    )
    limit = st.slider("Kitne comments check karne hain?", 50, 1000, 200, step=50)

    if st.button("Comments nikalo aur check karo"):
        vid = get_video_id(url)
        if not vid:
            st.error("Yeh YouTube link sahi nahi lag raha.")
        elif not api_key:
            st.error("Pehle API key daalein.")
        else:
            try:
                with st.spinner("YouTube se comments aa rahe hain..."):
                    yt = fetch_youtube_comments(vid, api_key, limit)
                st.video(f"https://www.youtube.com/watch?v={vid}")
                show_results(yt, "Comment")
            except requests.RequestException:
                st.error("Internet connection ka masla hai. Dobara try karein.")
            except RuntimeError as e:
                st.error(str(e))

# TAB 3: PASTE
with tab3:
    st.write("Instagram, Facebook ya kahin se bhi comments copy kar ke yahan paste karein. **Har comment nayi line mein** ho.")
    pasted = st.text_area("Comments:", height=220, placeholder="bohat acha product hai\nbakwas service\norder kab aayega")
    if st.button("Sab check karo") and pasted.strip():
        lines = [l.strip() for l in pasted.splitlines() if l.strip()]
        show_results(pd.DataFrame({"Comment": lines}), "Comment")

# TAB 4: FILE
with tab4:
    st.write("CSV ya Excel file upload karein jis mein comments ka ek column ho.")
    file = st.file_uploader("File chunein", type=["csv", "xlsx"])
    if file is not None:
        try:
            df = pd.read_csv(file, encoding_errors="ignore") if file.name.endswith(".csv") else pd.read_excel(file)
        except Exception as e:
            st.error(f"File parhne mein masla aaya: {e}")
            st.stop()
        if df.empty:
            st.warning("File khali hai.")
            st.stop()
        text_cols = [c for c in df.columns if df[c].dtype == object] or list(df.columns)
        default = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
        col = st.selectbox("Comments kis column mein hain?", text_cols, index=text_cols.index(default))
        if st.button("File ke comments check karo"):
            show_results(df, col)
