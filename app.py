from pathlib import Path
import re
import warnings

import joblib
import pandas as pd
import streamlit as st
import emoji
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

warnings.filterwarnings("ignore", category=UserWarning)
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Dashboard Analisis Sentimen YouTube",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED_FILES = {
    "dataset": "Dataset_Dashboard_Final.csv",
    "model": "model_dashboard_nb.joblib",
    "topics": "Ringkasan_Topik_Fase.csv",
    "topic_words": "Kata_Dominan_Topik.csv",
    "lda_eval": "Evaluasi_LDA.csv",
}


def missing_files():
    return [name for name in REQUIRED_FILES.values() if not (BASE_DIR / name).exists()]


@st.cache_data(show_spinner=False)
def load_dataset(path: str):
    df = pd.read_csv(path, keep_default_na=False)
    # Empty strings represent missing values; retain literal "NA" as adjudication status.
    for col in ["sentiment_final", "predicted_sentiment"]:
        if col in df.columns:
            df[col] = df[col].replace("", pd.NA)
    if "published_at" in df.columns:
        df["published_at_dt"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
        df["tanggal"] = df["published_at_dt"].dt.floor("D")
    return df


@st.cache_resource(show_spinner=False)
def load_bundle(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_csv(path: str):
    return pd.read_csv(path)


def preprocess_for_prediction(text: str, bundle: dict) -> str:
    """Apply the stored training-time preprocessing assets to one new comment."""
    slang_dict = bundle["slang_dict"]
    contractions = bundle["kontraksi"]
    stopwords = bundle["stopwords_selektif"]
    negations = bundle["kata_negasi"]
    exceptions = bundle["kata_pengecualian_stemming"]
    stem_reference = bundle["referensi_stemming_train"]

    text = str(text or "").lower()
    text = emoji.demojize(text, language="en")
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    for contraction, expansion in sorted(contractions.items(), key=lambda x: len(x[0]), reverse=True):
        text = re.sub(rf"\b{re.escape(contraction)}\b", expansion, text)

    text = re.sub(r"\b(\w+)n't\b", r"\1 not", text)
    text = text.replace("'", "")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [slang_dict.get(word, word) for word in text.split()]
    tokens = [word for word in tokens if word not in stopwords]

    stemmer = StemmerFactory().create_stemmer()
    result = []
    for word in tokens:
        if word in negations or word in exceptions:
            result.append(word)
        elif word in stem_reference:
            result.append(stem_reference[word])
        else:
            result.append(stemmer.stem(word))
    return " ".join(result).strip()


def sentiment_color_label(label: str) -> str:
    colors = {"Negatif": "🔴", "Netral": "🟡", "Positif": "🟢"}
    return f"{colors.get(label, '⚪')} {label}"


missing = missing_files()
if missing:
    st.error("Ada file yang belum berada di folder aplikasi:")
    for filename in missing:
        st.write(f"- `{filename}`")
    st.info("Letakkan semua file aset yang tercantum di atas dalam satu folder bersama `app.py`, lalu jalankan ulang aplikasi.")
    st.stop()

try:
    df = load_dataset(str(BASE_DIR / REQUIRED_FILES["dataset"]))
    bundle = load_bundle(str(BASE_DIR / REQUIRED_FILES["model"]))
    topic_df = load_csv(str(BASE_DIR / REQUIRED_FILES["topics"]))
    topic_words = load_csv(str(BASE_DIR / REQUIRED_FILES["topic_words"]))
    lda_eval = load_csv(str(BASE_DIR / REQUIRED_FILES["lda_eval"]))
except Exception as exc:
    st.exception(exc)
    st.stop()

model = bundle["model"]

# Sidebar navigation
st.sidebar.title("📊 Navigasi Dashboard")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Overview", "Analisis Sentimen", "Analisis Temporal", "Topic Modeling", "Simulasi Prediksi", "Hasil Uji Statistik"],
)
st.sidebar.divider()
st.sidebar.caption("Penelitian: Analisis Temporal Distribusi Sentimen dan Pergeseran Topik Komentar YouTube")
st.sidebar.caption("Sumber label ditampilkan terpisah antara Gold Label dan prediksi model.")

st.title("Dashboard Analisis Sentimen YouTube")
st.caption("Konten: ‘Mindfulness in the Age of Bad News’ — eksplorasi sentimen, perubahan temporal, dan topik komentar.")

# Core counts
n_total = len(df)
source_counts = df["sumber_label"].value_counts() if "sumber_label" in df.columns else pd.Series(dtype=int)
n_gold = int(source_counts.get("Gold Label", 0))
n_pred = int(source_counts.get("Prediksi Model", 0))
n_empty = int(source_counts.get("Tidak dapat diprediksi", 0))
n_ambiguous = int(source_counts.get("NA - Ambigu", 0))
classified = df["sentiment_final"].notna().sum() if "sentiment_final" in df.columns else 0

if page == "Overview":
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total komentar", f"{n_total:,}")
    c2.metric("Gold Label", f"{n_gold:,}")
    c3.metric("Prediksi model", f"{n_pred:,}")
    c4.metric("Sentimen tersedia", f"{classified:,}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Tidak dapat diprediksi", f"{n_empty:,}")
    c6.metric("NA / ambigu", f"{n_ambiguous:,}")
    c7.metric("Jumlah fase", str(df["fase"].nunique()) if "fase" in df.columns else "—")

    st.divider()
    st.subheader("Distribusi Sentimen Final")
    valid = df[df["sentiment_final"].isin(["Negatif", "Netral", "Positif"])]
    dist = valid["sentiment_final"].value_counts().reindex(["Negatif", "Netral", "Positif"], fill_value=0)
    left, right = st.columns([1, 1])
    with left:
        st.bar_chart(dist.rename("Jumlah komentar"))
    with right:
        st.dataframe(
            pd.DataFrame({"Sentimen": dist.index, "Jumlah": dist.values, "Persentase (%)": (dist.values / max(dist.sum(), 1) * 100).round(2)}),
            hide_index=True,
            use_container_width=True,
        )

    st.info("Distribusi Sentimen Final menggabungkan 998 Gold Label dan 11.303 prediksi model. Karena itu, angka ini adalah hasil gabungan anotasi dan klasifikasi otomatis, bukan seluruhnya label manusia.")

elif page == "Analisis Sentimen":
    st.subheader("Eksplorasi Distribusi Sentimen")
    phases = [p for p in df["fase"].dropna().unique().tolist() if p]
    selected_phases = st.multiselect("Pilih fase", phases, default=phases)
    source_options = df["sumber_label"].dropna().unique().tolist() if "sumber_label" in df.columns else []
    selected_sources = st.multiselect("Sumber label", source_options, default=source_options)

    filtered = df[df["fase"].isin(selected_phases)].copy()
    if selected_sources and "sumber_label" in filtered.columns:
        filtered = filtered[filtered["sumber_label"].isin(selected_sources)]
    filtered = filtered[filtered["sentiment_final"].isin(["Negatif", "Netral", "Positif"])]

    if filtered.empty:
        st.warning("Tidak ada data untuk kombinasi filter yang dipilih.")
    else:
        cross = pd.crosstab(filtered["fase"], filtered["sentiment_final"])
        cross = cross.reindex(columns=["Negatif", "Netral", "Positif"], fill_value=0)
        st.bar_chart(cross)
        pct = cross.div(cross.sum(axis=1).replace(0, 1), axis=0) * 100
        st.markdown("**Persentase sentimen per fase (%)**")
        st.dataframe(pct.round(2), use_container_width=True)
        st.caption(f"Data terfilter: {len(filtered):,} komentar berlabel. Gunakan filter sumber label untuk membandingkan anotasi manusia dengan prediksi model.")

    st.divider()
    st.subheader("Contoh Komentar")
    cols = [c for c in ["comment_text", "fase", "comment_type", "sentiment_final", "sumber_label"] if c in df.columns]
    search = st.text_input("Cari kata/frasa pada komentar")
    samples = filtered if "filtered" in locals() else df
    if search:
        samples = samples[samples["comment_text"].astype(str).str.contains(search, case=False, na=False)]
    st.dataframe(samples[cols].head(200), use_container_width=True, hide_index=True)

elif page == "Analisis Temporal":
    st.subheader("Perubahan Volume dan Sentimen dari Waktu ke Waktu")
    if "tanggal" not in df.columns:
        st.warning("Kolom tanggal tidak tersedia.")
    else:
        temporal = df[df["sentiment_final"].isin(["Negatif", "Netral", "Positif"])].dropna(subset=["tanggal"]).copy()
        if temporal.empty:
            st.warning("Tidak ada data temporal yang dapat ditampilkan.")
        else:
            min_date = temporal["tanggal"].min().date()
            max_date = temporal["tanggal"].max().date()
            date_range = st.date_input("Rentang tanggal (UTC)", value=(min_date, max_date), min_value=min_date, max_value=max_date)
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start, end = date_range
                temporal = temporal[(temporal["tanggal"].dt.date >= start) & (temporal["tanggal"].dt.date <= end)]
            trend = temporal.groupby(["tanggal", "sentiment_final"]).size().unstack(fill_value=0)
            trend = trend.reindex(columns=["Negatif", "Netral", "Positif"], fill_value=0)
            st.line_chart(trend)
            st.caption("Setiap titik menunjukkan jumlah komentar per tanggal berdasarkan sentimen final. Tanggal mengikuti timestamp UTC pada dataset.")

            if "fase" in temporal.columns:
                st.markdown("**Volume komentar per fase**")
                st.bar_chart(temporal["fase"].value_counts())

elif page == "Topic Modeling":
    st.subheader("Eksplorasi Tiga Topik LDA")
    topic_names = {
        1: "Kritik terhadap kebijakan publik dan akuntabilitas",
        2: "Kritik terhadap kurangnya empati dan kesenjangan perspektif",
        3: "Pengalaman masyarakat menghadapi kesulitan sosial dan ekonomi",
    }
    cols = st.columns(3)
    for idx, row in topic_words.iterrows():
        topic_no = int(row["topik"])
        with cols[idx % 3]:
            st.markdown(f"### Topik {topic_no}")
            st.write(row.get("interpretasi", topic_names.get(topic_no, "")))
            st.caption(str(row.get("kata_dominan", "")))

    st.divider()
    st.markdown("**Rata-rata proporsi topik berdasarkan fase (%)**")
    prob_cols = ["prob_topik_1", "prob_topik_2", "prob_topik_3"]
    if all(c in topic_df.columns for c in prob_cols):
        chart = topic_df.set_index("fase")[prob_cols].rename(columns={
            "prob_topik_1": "Topik 1", "prob_topik_2": "Topik 2", "prob_topik_3": "Topik 3"
        })
        st.bar_chart(chart)
        st.dataframe(topic_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Evaluasi kandidat jumlah topik**")
    st.dataframe(lda_eval, use_container_width=True, hide_index=True)
    if "coherence_cv" in lda_eval.columns:
        best = lda_eval.loc[lda_eval["coherence_cv"].idxmax()]
        st.success(f"K=3 memiliki coherence C_v tertinggi ({best['coherence_cv']:.4f}) pada kandidat yang diuji.")
    st.info("Halaman ini menampilkan ringkasan hasil LDA penelitian. Model LDA belum diekspor sebagai objek terpisah, sehingga halaman simulasi komentar baru saat ini hanya memprediksi sentimen dengan Naive Bayes.")

elif page == "Simulasi Prediksi":
    st.subheader("Simulasi Prediksi Sentimen Komentar Baru")
    st.write("Masukkan komentar untuk melihat prediksi sentimen dari model Multinomial Naive Bayes.")
    new_comment = st.text_area("Teks komentar", height=150, placeholder="Tulis atau tempel komentar YouTube di sini...")
    if st.button("Prediksi Sentimen", type="primary", disabled=not new_comment.strip()):
        with st.spinner("Memproses komentar dan menjalankan model..."):
            processed = preprocess_for_prediction(new_comment, bundle)
            if not processed:
                st.warning("Teks tidak memiliki kata yang tersisa setelah preprocessing. Coba masukkan komentar yang lebih lengkap.")
            else:
                prediction = model.predict([processed])[0]
                probabilities = model.predict_proba([processed])[0]
                classes = model.classes_
                st.success(f"Prediksi sentimen: {sentiment_color_label(prediction)}")
                prob_df = pd.DataFrame({"Sentimen": classes, "Probabilitas (%)": probabilities * 100}).sort_values("Probabilitas (%)", ascending=False)
                st.bar_chart(prob_df.set_index("Sentimen"))
                st.dataframe(prob_df.round(2), use_container_width=True, hide_index=True)
                with st.expander("Lihat hasil preprocessing"):
                    st.write(processed)
                st.caption("Probabilitas adalah keluaran model untuk komentar yang dimasukkan, bukan kepastian bahwa label tersebut benar.")

elif page == "Hasil Uji Statistik":
    st.subheader("Hubungan Fase Peristiwa dan Distribusi Sentimen")
    left, right = st.columns(2)
    with left:
        st.markdown("**Rao–Scott seluruh sampel Gold Label**")
        st.metric("F-statistic", "139,55")
        st.write("df = (1,9469; 1931,3557)")
        st.write("p = 5,467 × 10⁻⁵⁶ (p < 0,001)")
    with right:
        st.markdown("**Robustness check: top-level**")
        st.metric("F-statistic", "101,33")
        st.write("df = (1,9387; 1539,2921)")
        st.write("p = 6,116 × 10⁻⁴¹ (p < 0,001)")

    st.divider()
    st.metric("Cramér’s V deskriptif (tabel estimasi berbobot)", "0,0885")
    st.warning("Cramér’s V dihitung secara deskriptif dari tabel estimasi berbobot dan belum dikoreksi dengan desain survei. Adjusted standardized residual yang dihitung juga bersifat eksploratif, bukan uji signifikansi sel yang telah dikoreksi desain survei.")
    st.write("Kesimpulan: terdapat hubungan yang signifikan antara fase peristiwa dan distribusi sentimen. Hasil tetap signifikan pada analisis komentar top-level.")

st.divider()
st.caption("Catatan: hasil prediksi otomatis dan Gold Label ditandai secara terpisah. Distribusi gabungan bukan seluruhnya hasil anotasi manusia.")
