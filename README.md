# tugas-week-13-quantum-forecasting

**Tugas Week 13: Quantum Forecasting** — Mata Kuliah *Quantum Computing for Cybersecurity*, Departemen Teknologi Informasi, Institut Teknologi Sepuluh Nopember (ITS).

- **Nama Lengkap:** Aryasatya Alaauddin
- **NRP:** 5027231082
- **Referensi Tutorial & Dataset:** [quantum-forecasting-its.gagatsatya.chatgpt.site](https://quantum-forecasting-its.gagatsatya.chatgpt.site/)

---

## Ringkasan Pengerjaan

Repositori ini berisi implementasi lokal lengkap, hasil eksekusi, grafik, tabel evaluasi, dan laporan pengerjaan untuk:

1. **Hands-On (Sel 1–9):**
   - Simulasi Quantum Reservoir Computing (QRC) 4 qubit menggunakan `qiskit.quantum_info.DensityMatrix` + regresi `Ridge` vs `PyTorch LSTM` pada dataset beban listrik Spanyol 2018 (`Beban_Spanyol_2018.csv`, horizon 1 jam, jendela 6 jam dan 24 jam).
   - Uji jejak memori sintetis (`retensi = 0,85` vs `reset = 0,00`) dan perbandingan MAE pada periode uji November (720 jam; 51 jam beban tinggi > P90 train 35.460 MW).
2. **Tugas PR — Tiga Eksperimen Terkontrol QRC + Ridge 24 Jam (Sel 10–13):**
   - **Eksperimen 1 (Uji Retensi):** `0,50` vs `0,85` (Acuan) vs `0,95` beserta uji memori langkah 5 & langkah 12.
   - **Eksperimen 2 (Uji Manfaat Fitur ZZ):** `Z saja` (4 fitur) vs `Z + ZZ` (8 fitur).
   - **Eksperimen 3 (Uji Skala Sudut Encoding):** `0–90°` (`π/2`) vs `0–180°` (`π`).

## Ringkasan Hasil Utama

### Hands-On (Uji November)

| Model | MAE Validasi (MW) | MAE Uji Nov Semua Jam (MW) | MAE Uji Nov Beban Tinggi (MW) |
|---|---:|---:|---:|
| QRC + Ridge 6 jam (`α = 0,01`) | 1.406,0 | 1.323,5 | 1.171,4 |
| LSTM 6 jam (`epoch = 28`) | 536,8 | 537,1 | 541,7 |
| QRC + Ridge 24 jam (`α = 10`) | 1.245,4 | 1.262,6 | 1.989,1 |
| **LSTM 24 jam (`epoch = 21`)** | **371,8** | **372,3** | **484,4** |

### Tugas PR (Lima Konfigurasi QRC + Ridge 24 Jam)

| Konfigurasi | Retensi | Fitur | Rentang Sudut | Alfa | MAE Validasi (MW) | MAE Uji Nov Semua Jam (MW) | MAE Uji Nov Beban Tinggi (MW) |
|---|---:|---|---|---:|---:|---:|---:|
| Acuan hands-on | 0,85 | Z + ZZ (8) | 0–180° | 10 | 1.245,4 | 1.262,6 | 1.989,1 |
| **Retensi 0,50** | **0,50** | Z + ZZ (8) | 0–180° | 10 | **737,2** | **692,8** | **618,1** |
| Retensi 0,95 | 0,95 | Z + ZZ (8) | 0–180° | 0,01 | 2.762,7 | 2.740,0 | 4.980,4 |
| Z saja | 0,85 | Z (4) | 0–180° | 100 | 1.883,9 | 1.935,7 | 3.464,2 |
| **Sudut maks 90°** | 0,85 | Z + ZZ (8) | **0–90°** | 0,01 | **881,7** | **816,8** | **744,8** |

![Perbandingan Lima Konfigurasi QRC + Ridge](hasil_hands_on_qrc_lstm/10_perbandingan_eksperimen_qrc.png)

## Struktur Repositori

- `Quantum_Forecasting_Week13_5027231082.ipynb` — Notebook lengkap (Sel 1–13) beserta seluruh output dan visualisasi tereksekusi.
- `Beban_Spanyol_2018.csv` — Dataset beban listrik Spanyol 2018 (UTC, per jam).
- `Laporan_Week13_Quantum_Forecasting_5027231082.md` — Laporan pengerjaan lengkap (Markdown).
- `Laporan_Week13_Quantum_Forecasting_5027231082.pdf` — Laporan pengerjaan lengkap (PDF).
- `hasil_hands_on_qrc_lstm/` — Seluruh grafik (`.png`) dan tabel numerik (`.csv`) dari Hands-On (`01`–`07`) dan Tugas PR (`08`–`13`).

## Menjalankan Secara Lokal

Dependensi inti: Python 3.12, `qiskit>=2.2.3,<3`, `torch` (CPU), `scikit-learn`, `pandas`, `matplotlib`, `threadpoolctl`, `tzdata`.

```bash
python -m nbconvert --to notebook --execute --inplace Quantum_Forecasting_Week13_5027231082.ipynb
```
