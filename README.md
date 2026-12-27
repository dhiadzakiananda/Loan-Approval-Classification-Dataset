# Loan Approval Prediction Using Feedforward Neural Network and XGBoost

**LoanWise** adalah aplikasi web untuk memprediksi persetujuan pinjaman dan membandingkan dua model.

- **Nama:** Dhia Dzaki Ananda
- **NIM:** 202510370110118
- **Mata kuliah:** Pembelajaran Mesin
- **Institusi:** Universitas Muhammadiyah Malang
- **Tema:** Economy
- **Jenis data:** Tabular

## Deskripsi Proyek
**Latar belakang.** Penilaian pengajuan pinjaman secara manual memakan waktu dan bisa tidak konsisten. Model machine learning dapat membantu memberi penilaian awal berdasarkan data pemohon.

**Tujuan.** Memprediksi apakah pinjaman disetujui atau ditolak, membandingkan Feedforward Neural Network (FNN) dengan XGBoost, dan menyajikannya sebagai dashboard web.

## Fitur Aplikasi
- **Overview:** ringkasan dataset, grafik per tujuan pinjaman, dan tabel pengajuan
- **Prediksi:** hasil FNN, XGBoost, dan ensemble beserta riwayat prediksi
- **Performa Model:** tabel metrik dan grafik evaluasi

## Dataset
- Sumber: [Loan Approval Classification Data (Kaggle)](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data)
- 45.000 baris, 14 kolom (13 fitur dan target `loan_status`: 1 = disetujui, 0 = ditolak)
- Dataset bersifat sintetis

## Struktur Proyek
```
├── .streamlit/config.toml   # tema web
├── data/loan_data.csv       # dataset
├── models/                  # model hasil training
├── reports/                 # metrik dan grafik
├── app.py                   # aplikasi web
├── train.py                 # training dan evaluasi
└── requirements.txt
```

## Instalasi dan Menjalankan
Gunakan Python 3.12 sampai 3.14.

```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train.py                  # opsional, model sudah tersedia
streamlit run app.py
```

## Deskripsi Model
**Preprocessing:** menghapus duplikat dan umur di atas 100, StandardScaler untuk fitur numerik, One-Hot Encoding untuk fitur kategorikal. Data dibagi 70% train, 15% validasi, 15% test (stratified).

1. **FNN:** Dense 128, 64, 32 (ReLU) dengan BatchNormalization dan Dropout, output sigmoid. Optimizer Adam, class weight, early stopping.
2. **XGBoost:** hyperparameter dicari dengan RandomizedSearchCV (20 kombinasi, 3-fold, skor F1), dengan `scale_pos_weight` untuk ketidakseimbangan kelas.

## Hasil dan Analisis
Hasil pada data test:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| FNN | 88,84% | 69,14% | 89,93% | 78,18% | 96,90% |
| XGBoost | **93,35%** | **83,45%** | 87,40% | **85,38%** | **97,99%** |

![Perbandingan metrik](reports/perbandingan_metrik.png)
![Confusion matrix](reports/confusion_matrix.png)
![ROC curve](reports/roc_curve.png)
![Kurva belajar FNN](reports/kurva_fnn.png)

**Analisis**
- XGBoost unggul pada accuracy, precision, F1, dan ROC-AUC, sehingga dipilih sebagai model terbaik.
- FNN memiliki recall sedikit lebih tinggi, tetapi precision-nya jauh lebih rendah: sekitar 31% prediksi "disetujui" sebenarnya ditolak.
- Kemungkinan penyebabnya, model berbasis pohon umumnya cocok untuk data tabular, dan class weight membuat FNN lebih mudah memprediksi kelas "disetujui".

**Keterbatasan**
- Dataset bersifat sintetis. Saat diuji di web, pemohon berpendapatan rendah dengan pinjaman besar dan bunga tinggi diprediksi disetujui, berlawanan dengan logika perbankan pada umumnya.
- Ensemble (rata-rata peluang) belum dievaluasi pada data test.
- Aplikasi ini proyek akademik, bukan alat keputusan kredit.

## Demo Langsung
[isi link Streamlit]
