"""
Algoritma Pelacakan Pejalan Kaki - Implementasi Whitebox
=========================================================
Kenji Ratanaputra | 24/534421/PA/22664
Penglihatan Komputer Analisis Citra - UGM

Semua fungsi inti ditulis MANUAL menggunakan NumPy saja.
Tidak menggunakan cv2.matchTemplate() / cv2.calcOpticalFlowPyrLK().
"""

import numpy as np
import csv
from dataclasses import dataclass, field
from typing import List, Tuple


# ============================================================
# HELPER: Load Ground Truth dari CSV (x,y,w,h per baris)
# ============================================================
def muat_ground_truth(path_csv: str) -> List[Tuple[int,int,int,int]]:
    """
    Baca file CSV berformat: x,y,w,h (satu baris per frame).
    Baris header (non-angka) diabaikan otomatis.

    Args:
        path_csv: Path ke file .csv ground truth
    Returns:
        List of (x, y, w, h) per frame
    """
    hasil = []
    with open(path_csv, newline='') as f:
        reader = csv.reader(f)
        for baris in reader:
            if len(baris) < 4:
                continue
            try:
                x, y, w, h = int(baris[0]), int(baris[1]), int(baris[2]), int(baris[3])
                hasil.append((x, y, w, h))
            except ValueError:
                continue   # skip header atau baris kosong
    return hasil


# ============================================================
# HELPER: Evaluasi IoU per frame vs ground truth
# ============================================================
def evaluasi_iou(daftar_bbox: list, ground_truth: list) -> List[float]:
    """
    Hitung IoU antara setiap prediksi bbox dan ground truth yang sesuai.

    Args:
        daftar_bbox : Hasil prediksi tracker [(x,y,w,h), ...]
        ground_truth: Ground truth [(x,y,w,h), ...]
    Returns:
        List IoU per frame (0.0 jika tidak ada GT untuk frame tersebut)
    """
    iou_list = []
    n = min(len(daftar_bbox), len(ground_truth))
    for i in range(n):
        iou_list.append(hitung_iou(daftar_bbox[i], ground_truth[i]))
    return iou_list



# ============================================================
# DATACLASS: Wadah Hasil Pelacakan
# ============================================================
@dataclass
class HasilPelacakan:
    """Wadah untuk menyimpan semua hasil dari satu sesi pelacakan."""
    nama_metode:   str
    daftar_posisi: List[Tuple] = field(default_factory=list)
    daftar_bbox:   List[Tuple] = field(default_factory=list)
    daftar_fps:    List[float] = field(default_factory=list)
    daftar_status: List[bool]  = field(default_factory=list)

    def tambah(self, posisi, bbox, fps, berhasil: bool):
        self.daftar_posisi.append(posisi)
        self.daftar_bbox.append(bbox)
        self.daftar_fps.append(fps)
        self.daftar_status.append(berhasil)

    @property
    def rata_fps(self) -> float:
        return float(np.mean(self.daftar_fps)) if self.daftar_fps else 0.0

    @property
    def tingkat_keberhasilan(self) -> float:
        if not self.daftar_status:
            return 0.0
        return sum(self.daftar_status) / len(self.daftar_status) * 100.0


# ============================================================
# WHITEBOX 1: Gradien Sobel — Konvolusi Manual 3×3
# ============================================================
def hitung_gradien_sobel(citra: np.ndarray):
    """
    Hitung gradien spasial Ix dan Iy menggunakan kernel Sobel MANUAL.

    Kernel:
        Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        Ky = Kx^T

    Digunakan untuk membangun matriks A pada persamaan Lucas-Kanade:
        A = [Ix, Iy] per piksel dalam jendela K×K

    Args:
        citra: Citra grayscale float64 (H × W)
    Returns:
        Ix, Iy: Array gradien horizontal dan vertikal (float64)
    """
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = Kx.T

    img    = citra.astype(np.float64)
    pad    = np.pad(img, 1, mode='reflect')
    h, w   = citra.shape[:2]
    Ix     = np.zeros((h, w), dtype=np.float64)
    Iy     = np.zeros((h, w), dtype=np.float64)

    for di in range(3):
        for dj in range(3):
            irisan = pad[di:di+h, dj:dj+w]
            Ix    += Kx[di, dj] * irisan
            Iy    += Ky[di, dj] * irisan

    return Ix, Iy


# ============================================================
# WHITEBOX 2: SSD — Sum of Squared Difference (Sliding Window)
# ============================================================
def hitung_ssd(template: np.ndarray, area_pencarian: np.ndarray) -> np.ndarray:
    """
    Hitung peta kemiripan SSD antara template dan area pencarian secara MANUAL.

    Rumus (Topik 08):
        SSD(i, j) = Σ_{x,y} [ I(x+i, y+j) - T(x, y) ]²

    Nilai SSD TERKECIL = posisi kecocokan terbaik.
    Cocok untuk pejalan kaki karena mencocokkan penampilan fisik (pakaian, postur).

    Args:
        template      : Patch pejalan kaki (h × w, float64)
        area_pencarian: Area lokal di sekitar posisi terakhir (H × W, float64)
    Returns:
        peta_ssd: Response map berukuran (H-h+1) × (W-w+1)
    """
    T  = template.astype(np.float64)
    S  = area_pencarian.astype(np.float64)
    th, tw = T.shape[:2]
    sh, sw = S.shape[:2]

    baris = sh - th + 1
    kolom = sw - tw + 1

    if baris <= 0 or kolom <= 0:
        return np.array([[float('inf')]])

    peta = np.zeros((baris, kolom), dtype=np.float64)
    for i in range(baris):
        for j in range(kolom):
            patch    = S[i:i+th, j:j+tw]
            peta[i, j] = np.sum((patch - T) ** 2)

    return peta


# ============================================================
# WHITEBOX 3: IoU — Intersection over Union
# ============================================================
def hitung_iou(bbox_a: tuple, bbox_b: tuple) -> float:
    """
    Hitung IoU antara dua bounding box (x, y, w, h).

    Digunakan sebagai perlindungan anti-drift pada LK tracker:
    jika kandidat bbox bergeser terlalu jauh → IoU rendah → tolak.

    Args:
        bbox_a, bbox_b: tuple (x, y, w, h)
    Returns:
        float: Nilai IoU ∈ [0, 1]
    """
    ax, ay, aw, ah = bbox_a
    bx, by, bw, bh = bbox_b

    ix1 = max(ax, bx);          iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw); iy2 = min(ay + ah, by + bh)

    irisan   = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    gabungan = aw * ah + bw * bh - irisan

    return irisan / gabungan if gabungan > 0 else 0.0


# ============================================================
# WHITEBOX 4: Lucas-Kanade Optical Flow (Single-Scale, Manual)
# ============================================================
def optical_flow_lucas_kanade(frame_lama: np.ndarray,
                               frame_baru: np.ndarray,
                               titik_fitur: np.ndarray,
                               ukuran_jendela: int = 7) -> tuple:
    """
    Estimasi optical flow per titik fitur menggunakan Lucas-Kanade MANUAL.

    Tiga Asumsi (Topik 10):
    1. Brightness Constancy : I(x,y,t) = I(x+u, y+v, t+1)
    2. Small Motion         : (u,v) kecil sehingga bisa diaproksimasi linier
    3. Spatial Coherence    : piksel dalam jendela K×K bergerak serupa

    Dari asumsi tersebut, turunan Taylor menghasilkan:
        Ix·u + Iy·v + It = 0

    Dengan jendela K×K (overconstrained), selesaikan Least Squares:
        A^T A · d = A^T b

        [u]   [Σ Ix²    Σ IxIy]⁻¹   [-Σ Ix·It]
        [v] = [Σ IxIy   Σ Iy² ]   × [-Σ Iy·It]

    Invers matriks 2×2 dihitung MANUAL (bukan np.linalg.inv).

    Args:
        frame_lama    : Frame t, grayscale (H × W)
        frame_baru    : Frame t+1, grayscale (H × W)
        titik_fitur   : Array titik fitur (N, 1, 2) float32
        ukuran_jendela: Ukuran jendela K×K (default 7)
    Returns:
        titik_baru (N, 1, 2), status (N, 1) — 1=berhasil, 0=gagal
    """
    setengah = ukuran_jendela // 2
    H, W     = frame_lama.shape[:2]

    Ix, Iy   = hitung_gradien_sobel(frame_lama)
    It       = frame_baru.astype(np.float64) - frame_lama.astype(np.float64)

    pts      = titik_fitur.reshape(-1, 2)
    N        = len(pts)
    titik_baru = np.zeros((N, 1, 2), dtype=np.float32)
    status     = np.zeros((N, 1),    dtype=np.uint8)

    for k in range(N):
        px = int(round(pts[k, 0]))
        py = int(round(pts[k, 1]))

        # Titik terlalu dekat tepi — lewati
        if (py - setengah < 0 or py + setengah >= H or
                px - setengah < 0 or px + setengah >= W):
            titik_baru[k, 0] = pts[k]
            continue

        a  = py - setengah;  b = py + setengah + 1
        c  = px - setengah;  d = px + setengah + 1

        jIx = Ix[a:b, c:d];  jIy = Iy[a:b, c:d];  jIt = It[a:b, c:d]

        # Bangun A^T A
        s_ix2  = np.sum(jIx * jIx)
        s_iy2  = np.sum(jIy * jIy)
        s_ixiy = np.sum(jIx * jIy)

        det = s_ix2 * s_iy2 - s_ixiy ** 2
        if abs(det) < 1e-6:           # tidak invertibel → bukan corner
            titik_baru[k, 0] = pts[k]
            continue

        # Bangun A^T b
        s_ixit = np.sum(jIx * jIt)
        s_iyit = np.sum(jIy * jIt)

        # Invers 2×2 manual → [u, v]
        inv = 1.0 / det
        u   =  inv * ( s_iy2  * (-s_ixit) - s_ixiy * (-s_iyit))
        v   =  inv * (-s_ixiy * (-s_ixit) + s_ix2  * (-s_iyit))

        titik_baru[k, 0, 0] = pts[k, 0] + u
        titik_baru[k, 0, 1] = pts[k, 1] + v
        status[k, 0]        = 1

    return titik_baru, status
