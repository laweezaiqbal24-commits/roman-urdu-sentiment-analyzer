"""Cleaning function jo app.py aur train.py dono use karte hain."""
import re

NORMALIZE = {
    "bht": "bohat", "buhat": "bohat", "bohot": "bohat", "boht": "bohat",
    "achha": "acha", "accha": "acha", "acchi": "achi", "achhi": "achi",
    "nai": "nahi", "nhi": "nahi", "nahin": "nahi", "ni": "nahi",
    "h": "hai", "he": "hai", "hy": "hai", "hain": "hai",
    "kia": "kya", "kiya": "kya",
    "bekar": "bekaar", "bakwas": "bakwaas",
    "zbrdst": "zabardast", "zabardust": "zabardast",
    "shukria": "shukriya", "thnx": "thanks", "thx": "thanks",
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+|#", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return " ".join(NORMALIZE.get(w, w) for w in text.split())
