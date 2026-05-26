# CVL Assignment 04 — Object Tracking

## Template-Based Tracking vs Optical Flow (Lucas-Kanade)

Implementasi **whitebox** dari dua metode object tracking pada video data:

1. **Template-Based Tracking** — menggunakan Normalized Cross-Correlation (NCC) yang diimplementasikan dari nol
2. **Optical Flow Tracking** — menggunakan metode Lucas-Kanade (single-scale) yang diimplementasikan dari nol

### ⚠️ Whitebox Implementation
Semua core algorithm diimplementasikan secara manual menggunakan **NumPy saja**, tanpa menggunakan fungsi bawaan OpenCV seperti `cv2.matchTemplate()`, `cv2.calcOpticalFlowPyrLK()`, atau `cv2.goodFeaturesToTrack()`.

OpenCV hanya digunakan untuk:
- Membaca/menulis video (`VideoCapture`, `VideoWriter`)
- Menggambar overlay (`rectangle`, `putText`, `circle`, `line`)
- Konversi warna untuk visualisasi

### 📁 Struktur Folder
```
CVL_Assignment04/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/                    # Video KITTI dari Kaggle
├── output/                     # Hasil tracking (auto-generated)
│   ├── output_template.mp4
│   ├── output_optflow.mp4
│   ├── output_comparison.mp4
│   └── tracking_report.png
└── vehicle_tracking.ipynb      # Notebook utama
```

### 🚀 Cara Menjalankan

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset KITTI dari Kaggle
#    Letakkan video file di folder dataset/

# 3. Jalankan notebook
jupyter notebook vehicle_tracking.ipynb
```

### 📊 Dataset
- **Source**: [Kaggle - KITTI Tracking Dataset](https://www.kaggle.com/)
- **Type**: Traffic / Vehicle video
- Video file tidak di-include di repository (terlalu besar)

### 📝 Metode yang Diimplementasikan

#### 1. Template Matching (NCC)
- Normalized Cross-Correlation manual (NumPy)
- Search window di sekitar posisi terakhir
- Template update setiap N frame

#### 2. Optical Flow (Lucas-Kanade)
- Sobel gradient manual (NumPy)
- Harris corner detection manual (NumPy)
- Lucas-Kanade solver per-point manual (NumPy)
- Single-scale (tanpa pyramid)
- Anti-drift protection dengan IoU check

### 📈 Hasil
Lihat `output/tracking_report.png` untuk perbandingan kinerja kedua metode.
