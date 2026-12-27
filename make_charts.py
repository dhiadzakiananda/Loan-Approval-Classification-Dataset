"""Membuat grafik distribusi data untuk README.  Jalankan: python make_charts.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/loan_data.csv")
count = df["loan_status"].value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bars = axes[0].bar(["Ditolak", "Disetujui"], count, color=["#22211F", "#F0562B"])
axes[0].bar_label(bars, labels=[f"{n:,} ({n / len(df):.1%})" for n in count])
axes[0].set_title("Distribusi kelas target")
axes[0].set_ylim(0, count.max() * 1.15)
df["loan_intent"].value_counts().sort_values().plot.barh(ax=axes[1], color="#F0562B")
axes[1].set_title("Jumlah pengajuan per tujuan")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig("reports/distribusi_data.png", dpi=150)
print("Tersimpan: reports/distribusi_data.png")
