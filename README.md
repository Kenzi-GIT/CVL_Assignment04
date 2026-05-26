# Pelacakan Pejalan Kaki — CVL Assignment 04

**Kenji Ratanaputra | 24/534421/PA/22664**  
Penglihatan Komputer Analisis Citra — Universitas Gadjah Mada

---

## Deskripsi

Implementasi **whitebox** dua algoritma pelacakan objek klasik untuk melacak pejalan kaki pada video persimpangan jalan:

| Metode | Pendekatan | Library Inti |
|--------|-----------|-------------|
| Template Matching (SSD) | *Appearance-based* | NumPy (manual) |
| Optical Flow (Lucas-Kanade) | *Motion-based* | NumPy (manual) |

> **Whitebox** berarti seluruh logika inti (SSD sliding window, LK solver, gradien Sobel, IoU) diimplementasikan **dari nol menggunakan NumPy** — tanpa `cv2.matchTemplate()` atau `cv2.calcOpticalFlowPyrLK()`.

---

## Struktur Proyek

```
CVL_Assignment04/
├── pedestrian_tracking.py      # Pipeline utama (SSD + LK + komparasi)
├── src/
│   └── algoritma_tracking.py  # Fungsi whitebox inti
├── dataset/                    # Taruh video + CSV di sini (lihat setup)
│   ├── fourway.mp4
│   └── fourway.csv
├── output/                     # Hasil tracking (auto-generated)
│   ├── grafik_perbandingan.png
│   ├── pelacakan_template.mp4
│   ├── pelacakan_optflow.mp4
│   └── pelacakan_komparasi.mp4
└── report/
    ├── report.md               # Laporan lengkap (Bahasa Indonesia)
    └── laporan_tracking.tex    # Versi LaTeX
```

---

## Setup & Cara Jalankan

### 1. Install dependencies
```bash
pip install numpy opencv-python matplotlib
```

### 2. Download dataset
Unduh dari Kaggle: https://www.kaggle.com/datasets/smeschke/pedestrian-dataset  
Copy file berikut ke folder `dataset/`:
- `fourway.mp4`
- `fourway.csv`

### 3. Jalankan tracking
```bash
python pedestrian_tracking.py
```

Output tersimpan otomatis di folder `output/`.

---

## Hasil

| Metrik | Template SSD | Optical Flow LK |
|--------|-------------|-----------------|
| FPS Rata-rata | ~1.0 | ~4.8 |
| Tingkat Keberhasilan | ~31% | ~100% |
| IoU Rata-rata (vs GT) | ~0.033 | ~0.047 |

![Grafik Perbandingan](output/grafik_perbandingan.png)

---

## Referensi Algoritma

- **SSD**: `SSD(i,j) = Σ[I(x+i,y+j) - T(x,y)]²`
- **LK**: `A^T A · [u,v]^T = A^T b` (inversi 2×2 manual)
- **IoU**: `IoU = Area(∩) / Area(∪)`
