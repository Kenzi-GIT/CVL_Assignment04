"""
Algoritma Tracking - Implementasi Whitebox dari Nol
====================================================
Kenji Ratanaputra | 24/534421/PA/22664
Penglihatan Komputer Analisis Citra - UGM

Semua fungsi inti ditulis secara manual menggunakan NumPy.
TIDAK menggunakan cv2.matchTemplate() atau cv2.calcOpticalFlowPyrLK().
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


# ============================================================
# DATACLASS: Wadah Hasil Tracking
# ============================================================
@dataclass
class HasilTracking:
    """Wadah untuk menyimpan semua hasil dari satu sesi tracking."""
    nama_metode: str
    daftar_posisi: List[Tuple] = field(default_factory=list)
    daftar_bbox:   List[Tuple] = field(default_factory=list)
    daftar_fps:    List[float] = field(default_factory=list)
    daftar_status: List[bool]  = field(default_factory=list)

    def tambah(self, posisi, bbox, fps, berhasil):
        self.daftar_posisi.append(posisi)
        self.daftar_bbox.append(bbox)
        self.daftar_fps.append(fps)
        self.daftar_status.append(berhasil)

    @property
    def rata_fps(self):
        return float(np.mean(self.daftar_fps)) if self.daftar_fps else 0.0

    @property
    def tingkat_keberhasilan(self):
        if not self.daftar_status:
            return 0.0
        return sum(self.daftar_status) / len(self.daftar_status) * 100.0


# ============================================================
# WHITEBOX FUNCTION 1: Gradien Sobel - Konvolusi Manual
# ============================================================
def hitung_gradien_sobel(citra):
    """
    Hitung gradien spasial Ix dan Iy menggunakan kernel Sobel secara MANUAL.

    Kernel Sobel:
        Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        Ky = Kx transpos

    Args:
        citra (np.ndarray): Citra grayscale 2D
    Returns:
        tuple: (Ix, Iy) — array gradien bertipe float64
    """
    kernel_x = np.array([[-1, 0, 1],
                          [-2, 0, 2],
                          [-1, 0, 1]], dtype=np.float64)
    kernel_y = kernel_x.T

    img = citra.astype(np.float64)
    padded = np.pad(img, pad_width=1, mode='reflect')
    h, w = citra.shape[:2]

    Ix = np.zeros((h, w), dtype=np.float64)
    Iy = np.zeros((h, w), dtype=np.float64)

    for di in range(3):
        for dj in range(3):
            irisan = padded[di:di + h, dj:dj + w]
            Ix += kernel_x[di, dj] * irisan
            Iy += kernel_y[di, dj] * irisan

    return Ix, Iy


# ============================================================
# WHITEBOX FUNCTION 2: SSD — Sum of Squared Difference
# ============================================================
def hitung_ssd(template, area_pencarian):
    """
    Hitung peta SSD antara template dan area pencarian secara MANUAL.

    Rumus (Topik 08, hal 14-17):
        SSD(i, j) = sum_{x,y} [ I(x+i, y+j) - T(x, y) ]^2

    Nilai SSD terkecil = posisi kecocokan terbaik.

    Args:
        template (np.ndarray): Potongan gambar template (h x w)
        area_pencarian (np.ndarray): Area pencarian yang lebih besar (H x W)
    Returns:
        np.ndarray: Peta SSD berukuran (H-h+1) x (W-w+1)
    """
    T = template.astype(np.float64)
    S = area_pencarian.astype(np.float64)

    th, tw = T.shape[:2]
    sh, sw = S.shape[:2]

    baris_hasil = sh - th + 1
    kolom_hasil = sw - tw + 1

    if baris_hasil <= 0 or kolom_hasil <= 0:
        return np.array([[float('inf')]])

    peta_ssd = np.zeros((baris_hasil, kolom_hasil), dtype=np.float64)

    for i in range(baris_hasil):
        for j in range(kolom_hasil):
            patch = S[i:i + th, j:j + tw]
            peta_ssd[i, j] = np.sum((patch - T) ** 2)

    return peta_ssd


# ============================================================
# WHITEBOX FUNCTION 3: IoU — Intersection over Union
# ============================================================
def hitung_iou(bbox_a, bbox_b):
    """
    Hitung Intersection over Union (IoU) antara dua bounding box.

    Digunakan untuk deteksi drift pada optical flow tracker:
    jika IoU terlalu kecil berarti pergeseran tidak wajar.

    Args:
        bbox_a, bbox_b: tuple (x, y, w, h)
    Returns:
        float: Nilai IoU antara 0 dan 1
    """
    ax, ay, aw, ah = bbox_a
    bx, by, bw, bh = bbox_b

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    luas_irisan = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    luas_gabungan = aw * ah + bw * bh - luas_irisan

    return luas_irisan / luas_gabungan if luas_gabungan > 0 else 0.0


# ============================================================
# WHITEBOX FUNCTION 4: Lucas-Kanade Optical Flow (Single-Scale)
# ============================================================
def optical_flow_lucas_kanade(frame_sebelum, frame_sekarang, titik_fitur,
                               ukuran_jendela=5):
    """
    Estimasi optical flow per titik menggunakan metode Lucas-Kanade MANUAL.

    3 Asumsi Dasar (Topik 10, hal 22-43):
    1. Brightness Constancy: I(x,y,t) = I(x+u, y+v, t+1)
    2. Small Motion      : perpindahan (u,v) kecil antar frame
    3. Spatial Coherence : piksel tetangga bergerak serupa (jendela KxK)

    Persamaan Least Squares (A^T A d = A^T b):

        [u]   [ sum(Ix^2)    sum(Ix*Iy) ]^{-1}   [ -sum(Ix*It) ]
        [v] = [ sum(Ix*Iy)  sum(Iy^2)  ]       * [ -sum(Iy*It) ]

    Args:
        frame_sebelum  : Frame t grayscale (np.ndarray)
        frame_sekarang : Frame t+1 grayscale (np.ndarray)
        titik_fitur    : Array titik (N, 1, 2) atau (N, 2)
        ukuran_jendela : Ukuran jendela KxK (default 5)
    Returns:
        titik_baru (N, 1, 2), status (N, 1) — 1=berhasil, 0=gagal
    """
    setengah_jendela = ukuran_jendela // 2
    h, w = frame_sebelum.shape[:2]

    # Hitung gradien spasial (Ix, Iy) pada frame sebelumnya
    Ix, Iy = hitung_gradien_sobel(frame_sebelum)

    # Gradien temporal (It = selisih antar frame)
    It = frame_sekarang.astype(np.float64) - frame_sebelum.astype(np.float64)

    pts = titik_fitur.reshape(-1, 2)
    jumlah_titik = len(pts)
    titik_baru = np.zeros((jumlah_titik, 1, 2), dtype=np.float32)
    status = np.zeros((jumlah_titik, 1), dtype=np.uint8)

    for k in range(jumlah_titik):
        px = int(round(pts[k, 0]))
        py = int(round(pts[k, 1]))

        # Abaikan titik di dekat tepi citra
        if (py - setengah_jendela < 0 or
                py + setengah_jendela >= h or
                px - setengah_jendela < 0 or
                px + setengah_jendela >= w):
            titik_baru[k, 0] = pts[k]
            continue

        # Ekstrak jendela lokal KxK di sekitar titik fitur
        atas  = py - setengah_jendela
        bawah = py + setengah_jendela + 1
        kiri  = px - setengah_jendela
        kanan = px + setengah_jendela + 1

        jendela_ix = Ix[atas:bawah, kiri:kanan]
        jendela_iy = Iy[atas:bawah, kiri:kanan]
        jendela_it = It[atas:bawah, kiri:kanan]

        # Bangun matriks second-moment A^T A
        sum_ix2  = np.sum(jendela_ix * jendela_ix)
        sum_iy2  = np.sum(jendela_iy * jendela_iy)
        sum_ixiy = np.sum(jendela_ix * jendela_iy)

        # Hitung determinan untuk cek invertibilitas
        det = sum_ix2 * sum_iy2 - sum_ixiy * sum_ixiy
        if abs(det) < 1e-6:
            # Matriks tidak invertibel (bukan corner yang baik)
            titik_baru[k, 0] = pts[k]
            continue

        # Bangun vektor A^T b
        sum_ixit = np.sum(jendela_ix * jendela_it)
        sum_iyit = np.sum(jendela_iy * jendela_it)

        # Selesaikan sistem: invers manual matriks 2x2
        inv_det = 1.0 / det
        u = inv_det * ( sum_iy2 * (-sum_ixit) - sum_ixiy * (-sum_iyit))
        v = inv_det * (-sum_ixiy * (-sum_ixit) + sum_ix2  * (-sum_iyit))

        titik_baru[k, 0, 0] = pts[k, 0] + u
        titik_baru[k, 0, 1] = pts[k, 1] + v
        status[k, 0] = 1

    return titik_baru, status
