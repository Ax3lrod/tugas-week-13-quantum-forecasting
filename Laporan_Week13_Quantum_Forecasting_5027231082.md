# Tugas Week 13: Quantum Forecasting

- **Nama Lengkap:** Aryasatya Alaauddin
- **NRP:** 5027231082
- **Mata Kuliah:** Quantum Computing for Cybersecurity — Departemen Teknologi Informasi, ITS
- **Repositori GitHub:** [https://github.com/Ax3lrod/tugas-week-13-quantum-forecasting](https://github.com/Ax3lrod/tugas-week-13-quantum-forecasting)
- **Referensi Tutorial & Dataset:** [quantum-forecasting-its.gagatsatya.chatgpt.site](https://quantum-forecasting-its.gagatsatya.chatgpt.site/) (`Beban_Spanyol_2018.csv`)

---

## 1. Lingkungan Eksekusi & Ringkasan Data

Seluruh notebook (`Quantum_Forecasting_Week13_5027231082.ipynb`) dijalankan secara lokal pada CPU menggunakan virtual environment yang sudah tersedia di workspace (`qml/.venv`):

- **Runtime:** Python 3.12.3, Qiskit 2.5.2, PyTorch 2.15.0+cpu, scikit-learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2.
- **Dataset:** `Beban_Spanyol_2018.csv` memuat 8.760 jam grid (tahun kalender Madrid 2018 dalam UTC) dengan 2 nilai kosong (`NaN`).
- **Pembentukan Jendela & Pembagian Kronologis:** Menggunakan jendela maksimum 24 jam untuk memprediksi beban 1 jam berikutnya (jendela yang melintasi `NaN` dilewati), diperoleh **8.686 sampel valid**:
  - **Train (Jan–Agu):** 5.757 target (`min = 18.688 MW`, `max = 40.693 MW`, ambang beban tinggi `P90 = 35.460 MW`)
  - **Validasi (Sep–Okt):** 1.465 target (dipakai eksklusif untuk memilih `alfa` Ridge dan `epoch` terbaik LSTM)
  - **Uji (November):** 720 target (51 jam tergolong beban tinggi `> 35.460 MW`)
  - **Cadangan (Desember):** 744 target (tidak digunakan selama pelatihan maupun evaluasi)

![Pekan contoh beban listrik Spanyol di data latih](hasil_hands_on_qrc_lstm/02_pekan_train.png)

---

## 2. Hasil Hands-On (Sel 1–9)

### 2.1 Uji Jejak Riwayat (Memori Reservoir)

Dua urutan input sintetis (Riwayat A dan Riwayat B) dibedakan pada langkah 1–4 lalu dibuat identik pada langkah 5–12. Pengukuran selisih rata-rata absolut 8 fitur (`Z0..Z3`, `Z0Z1..Z3Z0`) menunjukkan:

| Mode Reservoir | Selisih Langkah 5 | Selisih Langkah 12 | Interpretasi |
|---|---:|---:|---|
| Reset tiap langkah (`retensi = 0,00`) | `0,000` | `0,000` | Jejak riwayat langsung hilang begitu input sama. |
| Reservoir acuan (`retensi = 0,85`) | `0,230` | `0,040` | Jejak riwayat bertahan dan meluruh bertahap. |

![Uji jejak riwayat memori reservoir](hasil_hands_on_qrc_lstm/01_uji_memori.png)

Pada `retensi = 0,85`, peluruhan tidak sepenuhnya monoton (selisih sempat naik lagi di langkah ke-8 menjadi `0,156`) karena evolusi uniter rangkaian 4 qubit dan gerbang keterbelitan `CZ` memproyeksikan perbedaan fase ke observabel `Z`/`ZZ` secara bergantung pada sudut input saat itu.

### 2.2 Perbandingan MAE Model pada Periode November

Tabel berikut merangkum hasil validasi (Sep–Okt) dan evaluasi periode uji November (720 jam; 51 jam beban tinggi):

| Model | Hyperparameter Terpilih (Validasi) | MAE Validasi (MW) | MAE Uji Nov Semua Jam (MW) | MAE Uji Nov Beban Tinggi (MW) | Prediksi Puncak Nov (Aktual 38.496,0 MW) |
|---|---|---:|---:|---:|---:|
| QRC + Ridge 6 jam | `alfa = 0,01` | 1.406,0 | 1.323,5 | 1.171,4 | 35.767,5 MW (err 2.728,5) |
| LSTM 6 jam | `epoch = 28` | 536,8 | 537,1 | 541,7 | 38.040,5 MW (err 455,5) |
| QRC + Ridge 24 jam | `alfa = 10` | 1.245,4 | 1.262,6 | 1.989,1 | 36.120,1 MW (err 2.375,9) |
| **LSTM 24 jam** | `epoch = 21` | **371,8** | **372,3** | **484,4** | **38.101,2 MW (err 394,8)** |

![Kurva validasi LSTM](hasil_hands_on_qrc_lstm/03_validasi_lstm.png)
![Perbandingan MAE November](hasil_hands_on_qrc_lstm/05_mae_november.png)
![Prediksi di sekitar puncak November](hasil_hands_on_qrc_lstm/04_puncak_november.png)

**Analisis Hands-On:**
1. **QRC + Ridge vs LSTM pada jendela yang sama:** LSTM unggul jauh dibanding QRC + Ridge acuan (~2,5× lebih rendah pada jendela 6 jam dan ~3,4× lebih rendah pada jendela 24 jam). LSTM mengoptimalkan seluruh bobot gerbang internalnya (*forget, input, output gate*, 32 unit tersembunyi) terhadap error prediksi, sedangkan QRC memakai rangkaian tetap 4 qubit dan hanya melatih 8 bobot regresi linear Ridge.
2. **Pengaruh panjang jendela (6 jam vs 24 jam):** Pada LSTM, jendela 24 jam konsisten menurunkan MAE semua jam (−164,8 MW) maupun beban tinggi (−57,3 MW). Sebaliknya, pada QRC + Ridge acuan (`retensi = 0,85`), jendela 24 jam sedikit memperbaiki MAE semua jam (−60,9 MW), tetapi justru menaikkan MAE beban tinggi secara tajam (+817,7 MW, dari 1.171,4 ke 1.989,1 MW).
3. **Evaluasi puncak November (`2018-11-01 20:00+01:00`, aktual 38.496,0 MW):** LSTM 24 jam mengikuti lonjakan puncak secara ketat (error 394,8 MW), sementara QRC + Ridge 24 jam acuan meremehkan puncak sebesar 2.375,9 MW.

---

## 3. Hasil Tugas PR: Tiga Eksperimen QRC + Ridge (24 Jam)

Seluruh lima konfigurasi menggunakan riwayat 24 jam, dataset, rangkaian 4 qubit, pembagian waktu, dan prosedur `latih_ridge()` yang identik, dengan mengubah **satu faktor** per eksperimen terhadap konfigurasi acuan. Pemilihan `alfa` tetap dilakukan hanya dari MAE validasi (Sep–Okt).

### Rekapitulasi Lima Konfigurasi QRC + Ridge (24 Jam)

| Konfigurasi | Retensi | Fitur Ridge | Rentang Sudut | Alfa Terpilih | MAE Validasi (MW) | Δ Validasi vs Acuan | MAE Uji Nov Semua Jam (MW) | Δ Uji Nov vs Acuan | MAE Uji Nov Beban Tinggi (MW) | Δ Beban Tinggi vs Acuan |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| Acuan hands-on | 0,85 | Z + ZZ (8) | 0–180° | 10 | 1.245,4 | 0,0 | 1.262,6 | 0,0 | 1.989,1 | 0,0 |
| **Retensi 0,50** | **0,50** | Z + ZZ (8) | 0–180° | 10 | **737,2** | **−508,2 (−40,8%)** | **692,8** | **−569,8 (−45,1%)** | **618,1** | **−1.371,0 (−68,9%)** |
| Retensi 0,95 | 0,95 | Z + ZZ (8) | 0–180° | 0,01 | 2.762,7 | +1.517,2 (+121,8%) | 2.740,0 | +1.477,4 (+117,0%) | 4.980,4 | +2.991,3 (+150,4%) |
| Z saja | 0,85 | Z (4) | 0–180° | 100 | 1.883,9 | +638,5 (+51,3%) | 1.935,7 | +673,1 (+53,3%) | 3.464,2 | +1.475,1 (+74,2%) |
| **Sudut maks 90°** | 0,85 | Z + ZZ (8) | **0–90°** | 0,01 | **881,7** | **−363,7 (−29,2%)** | **816,8** | **−445,8 (−35,3%)** | **744,8** | **−1.244,3 (−62,6%)** |

![Perbandingan lima konfigurasi QRC + Ridge 24 jam](hasil_hands_on_qrc_lstm/10_perbandingan_eksperimen_qrc.png)

---

### 3.1 Eksperimen 1 — Uji Retensi (`0,50` vs `0,85` vs `0,95`)

**Hasil Uji Memori Sintetis (Selisih Rata-rata 8 Fitur, Riwayat A vs B):**

| Retensi | Langkah 5 (awal input sama) | Langkah 12 (akhir urutan) | Rasio Bertahan (L12/L5) | Rata-rata Langkah 5–12 |
|---:|---:|---:|---:|---:|
| 0,00 (Reset) | 0,0000 | 0,0000 | 0,0% | 0,0000 |
| 0,50 | 0,0660 | 0,0003 | 0,4% | 0,0158 |
| 0,85 (Acuan) | 0,2302 | 0,0402 | 17,5% | 0,1061 |
| 0,95 | 0,3413 | 0,1428 | 41,9% | 0,2135 |

![Uji jejak memori reservoir untuk berbagai nilai retensi](hasil_hands_on_qrc_lstm/08_uji_memori_retensi.png)

**Temuan & Analisis:**
- Semakin besar nilai retensi, semakin panjang jejak memori reservoir bertahan (pada langkah ke-12, `0,95` masih menyisakan selisih `0,1428`, jauh lebih tinggi daripada `0,85` sebesar `0,0402` dan `0,50` sebesar `0,0003`).
- Namun untuk peramalan **1 jam ke depan**, memori yang lebih panjang **tidak menghasilkan akurasi lebih baik**:
  - **`Retensi 0,50` justru terbaik dari seluruh 5 konfigurasi**, memangkas MAE validasi sebesar **508,2 MW** (menjadi 737,2 MW), MAE uji November sebesar **569,8 MW** (menjadi 692,8 MW), dan MAE beban tinggi hampir 69% (dari 1.989,1 MW turun ke **618,1 MW**).
  - **`Retensi 0,95` terburuk**, menaikkan MAE validasi menjadi 2.762,7 MW (+121,8%) dan MAE beban tinggi menjadi 4.980,4 MW.
- **Penyebab:** Beban listrik 1 jam berikutnya sangat kuat ditentukan oleh beban jam terakhir dan tren beberapa jam terakhir. Diagnostik korelasi fitur terhadap `lag-1` pada data latih membuktikan hal ini: korelasi maksimum mencapai `|r| = 0,9841` pada `retensi = 0,50`, turun ke `0,8684` pada `retensi = 0,85`, dan anjlok menjadi `0,5027` pada `retensi = 0,95`. Pada `retensi = 0,95`, akumulasi keadaan dari 10–24 jam sebelumnya mengencerkan (*dilute*) sinyal jam terbaru sehingga Ridge sulit memisahkan perubahan beban terkini.

---

### 3.2 Eksperimen 2 — Uji Manfaat Fitur ZZ (`Z saja` vs `Z + ZZ`)

Dari hasil simulasi rangkaian 4 qubit yang persis sama dengan acuan (`retensi = 0,85`, `0–180°`), menghapus 4 fitur korelasi pasangan qubit (`Z0Z1, Z1Z2, Z2Z3, Z3Z0`) berdampak langsung:
- MAE Validasi naik dari **1.245,4 MW** menjadi **1.883,9 MW** (**+638,5 MW** / +51,3% lebih buruk), dengan penalti regularisasi terpilih melonjak dari `alfa = 10` ke `alfa = 100`.
- MAE Uji November naik dari **1.262,6 MW** menjadi **1.935,7 MW** (**+673,1 MW**), MAE beban tinggi naik dari **1.989,1 MW** menjadi **3.464,2 MW** (**+1.475,1 MW**), dan error tepat pada jam puncak November membengkak menjadi **4.672,7 MW** (vs 2.375,9 MW pada Acuan).

![Perbandingan bobot fitur Ridge terstandarisasi Z vs ZZ](hasil_hands_on_qrc_lstm/12_bobot_ridge_fitur_zz.png)

**Temuan & Analisis:**
- Fitur `ZZ` **sangat bermanfaat dan esensial** bagi pembacaan QRC. Grafik bobot Ridge terstandarisasi memperlihatkan bahwa keempat fitur `ZZ` justru memegang magnitudo bobot terbesar pada model Acuan (`Z2Z3 = −8.440,4`, `Z1Z2 = +4.755,6`, `Z3Z0 = +3.681,8`, `Z0Z1 = −2.855,9` MW/SD) dibandingkan fitur `Z` tunggal (`Z0 = −1.943,4`, `Z1 = −1.315,1`, `Z2 = +274,2`, `Z3 = +87,9`).
- Secara fisis, input hanya diinjeksikan di `q0`, lalu disebarkan ke `q1, q2, q3` melalui gerbang keterbelitan `CZ` berbentuk cincin. Akibatnya, sebagian besar informasi interaksi antar-waktu tersimpan dalam korelasi dua-qubit (`ZZ`) yang tidak tertangkap oleh observabel marginal satu-qubit (`Z` saja).

---

### 3.3 Eksperimen 3 — Uji Skala Sudut Encoding (`0–90°` vs `0–180°`)

Memperkecil rentang encoding dari `0–180°` (`np.pi`) menjadi `0–90°` (`np.pi / 2`) dengan `retensi = 0,85` tetap dan batas min-max tetap dari data train memberikan peningkatan konsisten:
- MAE Validasi turun dari **1.245,4 MW** menjadi **881,7 MW** (**−363,7 MW** / −29,2%, `alfa = 0,01`).
- MAE Uji November semua jam turun dari **1.262,6 MW** menjadi **816,8 MW** (**−445,8 MW** / −35,3%).
- MAE Uji November beban tinggi turun drastis dari **1.989,1 MW** menjadi **744,8 MW** (**−1.244,3 MW** / −62,6%).
- Pada tepat jam puncak November (`38.496,0 MW`), konfigurasi `Sudut maks 90°` memprediksi **38.807,9 MW** (error hanya **311,9 MW** — paling dekat di jam puncak itu, meski secara rata-rata bulanan LSTM 24 jam tetap lebih unggul).

**Temuan & Analisis:**
- Verifikasi data menunjukkan **0,00% clipping** pada split train, validasi, maupun uji November (seluruh nilai beban berada di dalam rentang train `18.688–40.693 MW`), sehingga perbedaan murni berasal dari geometri encoding sudut.
- Pada skala penuh `0–180°`, ekspektasi berbasis rotasi `RY(θ)` bersifat sinusoidal (`cos θ`) yang mendatar di dekat sudut ekstrem `0°` dan `180°` (tepat di rezim beban sangat rendah dan beban puncak) serta mengalami pelipatan fase non-linear berulang selama 24 jam. Hal ini membuat Ridge kesulitan mengekstrapolasi beban tinggi (MAE beban tinggi acuan 1.989,1 MW).
- Dengan membatasi sudut ke kuadran pertama (`0–90°`), respons reservoir menjadi lebih halus dan kuasi-linear terhadap besaran input (korelasi maksimum fitur dengan `lag-1` meningkat dari `0,8684` menjadi `0,9413`), sehingga readout linear Ridge dapat merekonstruksi beban — terutama di rezim beban tinggi — jauh lebih akurat.

---

## 4. Kesimpulan

1. **Hands-On:** Simulasi reservoir 4 qubit Qiskit terbukti menyimpan jejak riwayat (selisih langkah 5 = `0,230`, langkah 12 = `0,040` vs `0,000` saat reset). Pada pengujian November, **LSTM 24 jam** memperoleh akurasi terbaik (`MAE = 372,3 MW`, beban tinggi `484,4 MW`), melampaui QRC + Ridge acuan 24 jam (`MAE = 1.262,6 MW`, beban tinggi `1.989,1 MW`).
2. **Uji Retensi:** Terdapat *trade-off* jelas antara durasi memori dan ketajaman input terbaru. `Retensi 0,50` menurunkan MAE validasi 40,8% dan uji November 45,1% (terbaik di antara 5 konfigurasi QRC), sedangkan `retensi 0,95` justru memperburuk MAE lebih dari dua kali lipat karena sinyal jam terbaru terencerkan oleh riwayat lama.
3. **Uji Manfaat Fitur ZZ:** Fitur korelasi dua-qubit `ZZ` sangat menentukan kinerja QRC; menghilangkannya (`Z saja`) menaikkan MAE validasi +51,3% dan MAE uji November +53,3%, karena sebagian besar informasi non-linear hasil gerbang `CZ` tersimpan pada observabel pasangan qubit.
4. **Uji Skala Sudut Encoding:** Memperkecil skala sudut ke `0–90°` (`π/2`) menurunkan MAE validasi −29,2%, uji November −35,3%, dan beban tinggi −62,6% karena menjaga pemetaan rotasi `RY(θ)` di wilayah yang lebih halus dan mudah dibaca secara linear oleh Ridge.

---

## 5. Daftar Artefak & Cara Menjalankan Lokal

- `Quantum_Forecasting_Week13_5027231082.ipynb` — Notebook lengkap (Sel 1–13) beserta seluruh output dan grafik tereksekusi.
- `Beban_Spanyol_2018.csv` — Dataset beban listrik Spanyol 2018 (diunduh dari tautan tutorial).
- `Laporan_Week13_Quantum_Forecasting_5027231082.md` — Laporan pengerjaan ini (tersedia juga versi PDF).
- `hasil_hands_on_qrc_lstm/` — Seluruh output grafik (`.png`) dan tabel numerik (`.csv`) dari Hands-On (`01`–`07`) dan Tugas PR (`08`–`13`).

Untuk menjalankan ulang notebook secara lokal memakai venv yang sama (`qml/.venv`):
```powershell
& "C:\Users\Aryasatya Alaauddin\quantum\qml\.venv\Scripts\python.exe" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=qml "Quantum_Forecasting_Week13_5027231082.ipynb"
```
