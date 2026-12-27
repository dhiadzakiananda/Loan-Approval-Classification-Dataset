"""Web prediksi persetujuan pinjaman.  Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf
from xgboost import XGBClassifier

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"
DATA_PATH = BASE / "data" / "loan_data.csv"
ORANGE, DARK = "#F0562B", "#22211F"

CSS = """
<style>
.block-container {max-width: 1250px; padding-top: 3rem;}
[class*="st-key-card"] {background: #FFF; border-radius: 20px; padding: 1.1rem; border: 1px solid #E8E7E3;}
.brand {font-weight: 700; font-size: 1.1rem;}
.brand span {background: #F0562B; color: #FFF; border-radius: 50%; padding: .3rem .55rem; margin-right: .5rem;}
.kpi {background: #FFF; border: 1px solid #E8E7E3; border-radius: 20px; padding: 1.1rem 1.2rem; margin-bottom: .5rem;}
.kpi.hot {background: linear-gradient(135deg, #FF7A3D, #E8431C); color: #FFF; border: 0;}
.kpi small {opacity: .75;}
.kpi b {display: block; font-size: 1.9rem; margin: .7rem 0 .2rem;}
[data-baseweb="tab-list"] {background: #FFF; border-radius: 40px; padding: .3rem 1rem; width: fit-content; max-width: 100%;}
</style>
"""

LABELS = {
    "person_age": "Umur (tahun)",
    "person_gender": "Jenis kelamin",
    "person_education": "Pendidikan terakhir",
    "person_income": "Pendapatan per tahun (USD)",
    "person_emp_exp": "Pengalaman kerja (tahun)",
    "person_home_ownership": "Status tempat tinggal",
    "loan_amnt": "Jumlah pinjaman (USD)",
    "loan_intent": "Tujuan pinjaman",
    "loan_int_rate": "Suku bunga (% per tahun)",
    "cb_person_cred_hist_length": "Lama riwayat kredit (tahun)",
    "credit_score": "Skor kredit",
    "previous_loan_defaults_on_file": "Pernah gagal bayar?",
}
GROUPS = {
    "👤 Data diri": ["person_age", "person_gender", "person_education",
                    "person_income", "person_emp_exp", "person_home_ownership"],
    "💰 Data pinjaman": ["loan_amnt", "loan_intent", "loan_int_rate"],
    "📊 Riwayat kredit": ["cb_person_cred_hist_length", "credit_score",
                         "previous_loan_defaults_on_file"],
}

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="wide")


@st.cache_resource
def load_artifacts():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    pre = joblib.load(MODEL_DIR / "preprocessor.joblib")
    fnn = tf.keras.models.load_model(MODEL_DIR / "fnn.keras")
    xgb = XGBClassifier()
    xgb.load_model(MODEL_DIR / "xgboost.json")
    return meta, pre, fnn, xgb


def widget(col, meta):
    label = LABELS.get(col, col)
    if col in meta["categorical"]:
        return st.selectbox(label, meta["categorical"][col], key=col)
    info = meta["numeric"][col]
    cast = int if info["integer"] else float
    return st.number_input(label, min_value=cast(info["min"]), max_value=cast(info["max"]),
                           value=cast(info["median"]), key=col)


st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="brand"><span>L</span>LoanWise</div>', unsafe_allow_html=True)
st.title("Dashboard Persetujuan Pinjaman")
st.caption("Ringkasan data dan prediksi dengan FNN serta XGBoost. "
           "Proyek akademik, bukan keputusan kredit sungguhan.")

if not (MODEL_DIR / "meta.json").exists():
    st.error("Model belum ada. Jalankan `python train.py` terlebih dahulu.")
    st.stop()

meta, pre, fnn, xgb = load_artifacts()


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH).drop_duplicates().query("person_age <= 100")


def kpi(column, title, value, note, hot=False):
    column.markdown(f'<div class="kpi{" hot" if hot else ""}">{title}<b>{value}</b>'
                    f"<small>{note}</small></div>", unsafe_allow_html=True)


def overview():
    if not DATA_PATH.exists():
        st.info("Simpan dataset sebagai data/loan_data.csv untuk melihat ringkasan.")
        return
    df = load_dataset()
    total, ok = len(df), int(df["loan_status"].sum())

    c = st.columns(4)
    kpi(c[0], "Disetujui", f"{ok:,}", f"{ok / total:.1%} dari pengajuan", hot=True)
    kpi(c[1], "Ditolak", f"{total - ok:,}", f"{1 - ok / total:.1%} dari pengajuan")
    kpi(c[2], "Total pengajuan", f"{total:,}", "baris data")
    kpi(c[3], "Rata-rata pinjaman", f"${df['loan_amnt'].mean():,.0f}", "per pengajuan")

    left, right = st.columns([2, 1])
    with left, st.container(key="card_chart"):
        st.subheader("Pengajuan per tujuan pinjaman")
        data = (df.assign(Status=df["loan_status"].map({1: "Disetujui", 0: "Ditolak"}))
                .groupby(["loan_intent", "Status"]).size().reset_index(name="Jumlah"))
        chart = alt.Chart(data).mark_bar(cornerRadius=5, size=30).encode(
            x=alt.X("loan_intent:N", title=None, axis=alt.Axis(labelAngle=-30, labelLimit=200)),
            y=alt.Y("Jumlah:Q", title=None),
            color=alt.Color("Status:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Disetujui", "Ditolak"],
                                            range=[ORANGE, DARK])),
            tooltip=["loan_intent", "Status", "Jumlah"]).properties(height=320, background="transparent")
        st.altair_chart(chart, width="stretch")
    with right, st.container(key="card_rate"):
        st.subheader("Tingkat disetujui")
        st.caption("Berdasarkan status tempat tinggal")
        for name, rate in df.groupby("person_home_ownership")["loan_status"].mean().items():
            st.progress(float(rate), text=f"{name}: {rate:.1%}")

    with st.container(key="card_table"):
        st.subheader("Data pengajuan")
        f1, f2 = st.columns(2)
        intent = f1.selectbox("Tujuan", ["Semua"] + sorted(df["loan_intent"].unique()))
        status = f2.selectbox("Status", ["Semua", "Disetujui", "Ditolak"])
        view = df
        if intent != "Semua":
            view = view[view["loan_intent"] == intent]
        if status != "Semua":
            view = view[view["loan_status"] == int(status == "Disetujui")]
        view = view.head(50)
        st.dataframe(pd.DataFrame({
            "Umur": view["person_age"].astype(int),
            "Pendapatan (USD)": view["person_income"],
            "Pinjaman (USD)": view["loan_amnt"],
            "Tujuan": view["loan_intent"],
            "Bunga (%)": view["loan_int_rate"],
            "Status": view["loan_status"].map({1: "🟢 Disetujui", 0: "🔴 Ditolak"}),
        }), hide_index=True, width="stretch")
        st.caption("Menampilkan maksimal 50 baris pertama.")


tab_home, tab_pred, tab_eval = st.tabs(["🏠 Overview", "🔮 Prediksi", "📈 Performa Model"])

with tab_home:
    overview()

with tab_pred:
    with st.form("form"):
        values = {}
        for column, (title, fields) in zip(st.columns(3), GROUPS.items()):
            with column:
                st.subheader(title)
                for field in fields:
                    if field in meta["columns"]:
                        values[field] = widget(field, meta)
        submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if submitted:
        # loan_percent_income dihitung otomatis dari jumlah pinjaman dan pendapatan
        if "loan_percent_income" in meta["columns"]:
            income = values["person_income"]
            values["loan_percent_income"] = round(values["loan_amnt"] / income, 2) if income else 0.0
        # kolom lain yang tidak ada di form diisi nilai default
        for col in meta["columns"]:
            if col not in values:
                values[col] = (meta["numeric"][col]["median"] if col in meta["numeric"]
                               else meta["categorical"][col][0])

        Xt = pre.transform(pd.DataFrame([values])[meta["columns"]])
        proba = {"FNN": float(fnn.predict(Xt, verbose=0)[0, 0]),
                 "XGBoost": float(xgb.predict_proba(Xt)[0, 1])}
        proba["Ensemble (rata-rata)"] = (proba["FNN"] + proba["XGBoost"]) / 2

        st.subheader("Hasil prediksi")
        for column, (name, p) in zip(st.columns(3), proba.items()):
            with column, st.container(border=True):
                star = " ⭐" if name == meta["best_model"] else ""
                st.markdown(f"**{name}{star}**")
                if p >= 0.5:
                    st.success("✅ DISETUJUI")
                else:
                    st.error("❌ DITOLAK")
                st.progress(p, text=f"Peluang disetujui: {p:.1%}")
        st.caption(f"⭐ = model terbaik pada data validasi ({meta['best_model']})")

        st.session_state.setdefault("history", []).insert(0, {
            "Pendapatan (USD)": values["person_income"],
            "Pinjaman (USD)": values["loan_amnt"],
            "Tujuan": values["loan_intent"],
            **{name: f"{p:.1%}" for name, p in proba.items()},
        })

    if st.session_state.get("history"):
        st.subheader("Riwayat prediksi")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, width="stretch")

with tab_eval:
    if (REPORT_DIR / "metrics.csv").exists():
        st.dataframe(pd.read_csv(REPORT_DIR / "metrics.csv"), hide_index=True, width="stretch")
        for image in ["perbandingan_metrik.png", "confusion_matrix.png",
                      "roc_curve.png", "kurva_fnn.png"]:
            if (REPORT_DIR / image).exists():
                st.image(str(REPORT_DIR / image))
    else:
        st.info("Laporan belum tersedia.")
