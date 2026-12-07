import re

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Pembersihan teks, sama dengan di notebook
KATA_DIPERTAHANKAN = {"no", "not", "never", "nothing", "alone", "together", "love", "dark", "fear", "death"}
STOPWORDS = set(ENGLISH_STOP_WORDS) - KATA_DIPERTAHANKAN


def bersihkan(teks):
    t = re.sub(r"[^a-z\s]", " ", str(teks).lower())
    return " ".join(w for w in t.split() if w not in STOPWORDS and len(w) > 1)


@st.cache_resource
def muat_model():
    return joblib.load("random_forest_genre_film.joblib")


st.title("Klasifikasi Genre Film (Random Forest + TF-IDF)")
st.caption("Demo tugas kuliah. Model dilatih pada 7 kalimat unik, sehingga sinopsis baru sering salah ditebak.")

sinopsis = st.text_area("Sinopsis (bahasa Inggris)", "A touching love story with heartwarming moments.")

if st.button("Tebak genre"):
    model = muat_model()
    bersih = bersihkan(sinopsis)
    jumlah = model.named_steps["tfidf"].transform([bersih]).nnz
    if jumlah == 0:
        st.warning("Tidak ada kata yang dikenali model, jadi genre tidak dapat ditentukan.")
    else:
        proba = pd.Series(model.predict_proba([bersih])[0], index=model.classes_).sort_values(ascending=False)
        st.success(f"Prediksi genre: {proba.index[0]}")
        for genre, p in proba.head(3).items():
            st.progress(float(p), text=f"{genre}: {p:.0%}")
        st.write(f"Fitur yang dikenali: {jumlah}")
