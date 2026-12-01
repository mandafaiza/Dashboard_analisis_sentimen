DASHBOARD ANALISIS SENTIMEN YOUTUBE

ISI FOLDER
- app.py
- requirements.txt
- Dataset_Dashboard_Final.csv
- model_dashboard_nb.joblib
- Ringkasan_Topik_Fase.csv
- Kata_Dominan_Topik.csv
- Evaluasi_LDA.csv

CARA MENJALANKAN DI LAPTOP
1. Pastikan Python 3.10 atau 3.11 terpasang.
2. Letakkan seluruh file aset yang disebutkan di atas dalam folder yang sama dengan app.py.
3. Buka terminal/Command Prompt di folder tersebut.
4. Jalankan:
   python -m venv .venv
5. Aktifkan environment:
   Windows: .venv\Scripts\activate
6. Instal dependensi:
   pip install -r requirements.txt
7. Jalankan dashboard:
   streamlit run app.py
8. Browser akan membuka dashboard pada alamat lokal Streamlit.

FILE ASET DARI GOOGLE DRIVE
Salin file berikut dari folder Google Drive Metopen_Analisis_Sentimen_Maudy ke folder app.py:
- Dataset_Dashboard_Final.csv
- model_dashboard_nb.joblib
- Ringkasan_Topik_Fase.csv
- Kata_Dominan_Topik.csv
- Evaluasi_LDA.csv

CATATAN METODOLOGI
- Distribusi sentimen gabungan memakai 998 Gold Label dan 11.303 prediksi model.
- 35 komentar tidak dapat diprediksi karena teks kosong setelah preprocessing.
- 2 komentar berstatus NA/ambigu.
- Halaman Topic Modeling menampilkan ringkasan output LDA penelitian, bukan model LDA yang dipanggil langsung.
- Simulasi komentar baru menggunakan model Multinomial Naive Bayes yang disimpan pada model_dashboard_nb.joblib.
- Cramer's V ditampilkan sebagai ukuran efek deskriptif dari tabel estimasi berbobot.
