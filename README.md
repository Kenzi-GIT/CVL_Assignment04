# Pelacakan Objek pada Video — CVL Assignment 04

**Kenji Ratanaputra | 24/534421/PA/22664**  
Penglihatan Komputer Analisis Citra — Universitas Gadjah Mada

---

## Tentang

Implementasi **whitebox** dari dua metode pelacakan objek pada video lalu lintas:

| Metode | Fungsi Inti | Whitebox? |
|--------|-------------|-----------|
| Template Matching | `hitung_ssd()` — SSD sliding window manual | ✅ NumPy |
| Optical Flow | `optical_flow_lucas_kanade()` — LK solver manual | ✅ NumPy |

> **Whitebox** = semua logika inti ditulis dari nol menggunakan NumPy.  
> OpenCV **hanya** digunakan untuk I/O video dan visualisasi.

---

## Struktur Proyek

```
CVL_Assignment04/
├── vehicle_tracking.py      # Program utama
├── src/
│   └── algoritma_tracking.py  # Fungsi whitebox (SSD, LK, Sobel, IoU)
├── report/
│   └── laporan_tracking.tex   # Laporan LaTeX (Bahasa Indonesia)
├── dataset/                   # Video input (unduh dari Kaggle)
├── output/                    # Hasil tracking (otomatis dibuat)
│   ├── pelacakan_template.mp4
│   ├── pelacakan_optflow.mp4
│   ├── pelacakan_komparasi.mp4
│   └── grafik_perbandingan.png
├── requirements.txt
└── .gitignore
```

---

## Cara Menjalankan

```bash
pip install -r requirements.txt
python vehicle_tracking.py
```

Dataset video diletakkan di `dataset/video.mp4`.  
Untuk memilih ROI secara interaktif, ubah `"roi_interaktif": True` di `KONFIGURASI`.

---

## Dataset

Video lalu lintas dari [Kaggle](https://www.kaggle.com/).  
File video tidak disertakan di repositori (ukuran terlalu besar).

---

## Hasil

| Metrik | Template (SSD) | Optical Flow (LK) |
|--------|---------------|-------------------|
| FPS Rata-rata | 4.0 | 8.3 |
| Keberhasilan | 100% | 100% |
| Frame diproses | 200 | 200 |
