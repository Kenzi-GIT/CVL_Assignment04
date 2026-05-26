# CVL Assignment 04 — Object Tracking

## Template-Based Tracking vs Optical Flow (Lucas-Kanade)

Implementasi **whitebox** dari dua metode object tracking pada video data (traffic/vehicle).

### Metode yang Diimplementasikan

1. **Template-Based Tracking** — menggunakan Sum of Squared Difference (SSD) yang diimplementasikan dari nol (sliding window search manual)
2. **Optical Flow Tracking** — menggunakan metode Lucas-Kanade (single-scale) yang diimplementasikan dari nol (least-squares solver manual)

### ⚠️ Whitebox Implementation

Core algorithm diimplementasikan secara **manual menggunakan NumPy**:
- `compute_ssd()` — Sliding window SSD manual (menggantikan `cv2.matchTemplate()`)
- `lucas_kanade_flow()` — LK optical flow solver manual (menggantikan `cv2.calcOpticalFlowPyrLK()`)
- `compute_gradients()` — Sobel gradient manual

OpenCV digunakan untuk:
- I/O video (`VideoCapture`, `VideoWriter`)
- Visualisasi (`rectangle`, `putText`, `circle`, `line`)
- Deteksi fitur awal (`goodFeaturesToTrack` — diizinkan per instruksi)
- ROI selection (`selectROI`)

### 📁 Struktur Folder
```
CVL_Assignment04/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/                    # Video dari Kaggle
├── output/                     # Hasil tracking (auto-generated)
│   ├── output_template.mp4
│   ├── output_optflow.mp4
│   ├── output_comparison.mp4
│   └── tracking_report.png
└── vehicle_tracking.py         # Source code utama
```

### 🚀 Cara Menjalankan

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download video dataset dari Kaggle → letakkan di folder dataset/

# 3. Jalankan script
python vehicle_tracking.py
```

### 📊 Dataset
- **Source**: Kaggle (Vehicle Detection / Traffic Video)
- **Durasi**: 10-20 detik, pergerakan objek jelas
- Video file tidak di-include di repository (terlalu besar)
