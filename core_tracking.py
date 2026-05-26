"""
Core Whitebox Tracking Functions
================================
Semua fungsi inti diimplementasikan MANUAL menggunakan NumPy.
Tidak menggunakan cv2.matchTemplate() atau cv2.calcOpticalFlowPyrLK().
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple


# ============================================================
# DATA CLASS untuk menyimpan hasil tracking
# ============================================================
@dataclass
class TrackingResult:
    """Menyimpan hasil tracking dari satu metode."""
    method_name: str
    positions: List[Tuple] = field(default_factory=list)
    boxes: List[Tuple] = field(default_factory=list)
    fps_values: List[float] = field(default_factory=list)
    success_flags: List[bool] = field(default_factory=list)

    def add(self, pos, box, fps, success):
        self.positions.append(pos)
        self.boxes.append(box)
        self.fps_values.append(fps)
        self.success_flags.append(success)

    @property
    def avg_fps(self):
        return float(np.mean(self.fps_values)) if self.fps_values else 0.0

    @property
    def success_rate(self):
        if not self.success_flags:
            return 0.0
        return sum(self.success_flags) / len(self.success_flags) * 100


# ============================================================
# WHITEBOX: Sobel Gradients (Manual Convolution)
# ============================================================
def compute_gradients(image):
    """
    Menghitung gradien spasial Ix, Iy menggunakan kernel Sobel secara MANUAL.

    Sobel Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Sobel Ky = Kx.T

    Args:
        image: Gambar grayscale (2D array)
    Returns:
        (Ix, Iy) — gradient images (float64)
    """
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = sobel_x.T

    img = image.astype(np.float64)
    padded = np.pad(img, 1, mode='reflect')

    h, w = image.shape[:2]
    Ix = np.zeros((h, w), dtype=np.float64)
    Iy = np.zeros((h, w), dtype=np.float64)

    for di in range(3):
        for dj in range(3):
            Ix += sobel_x[di, dj] * padded[di:di+h, dj:dj+w]
            Iy += sobel_y[di, dj] * padded[di:di+h, dj:dj+w]

    return Ix, Iy


# ============================================================
# WHITEBOX: SSD — Sum of Squared Difference (Manual)
# ============================================================
def compute_ssd(template, search_region):
    """
    Menghitung Sum of Squared Difference (SSD) secara MANUAL.

    Rumus (dari Topik 08):
        SSD(i, j) = Σ_{x,y} [I(x+i, y+j) - T(x, y)]²

    Nilai terkecil = posisi match terbaik.

    Args:
        template: Template grayscale (float64)
        search_region: Area pencarian grayscale (float64)
    Returns:
        SSD response map (H-h+1, W-w+1)
    """
    template_f = template.astype(np.float64)
    search_f = search_region.astype(np.float64)

    th, tw = template_f.shape[:2]
    sh, sw = search_f.shape[:2]

    rh = sh - th + 1
    rw = sw - tw + 1

    if rh <= 0 or rw <= 0:
        return np.array([[float('inf')]])

    result = np.zeros((rh, rw), dtype=np.float64)

    for i in range(rh):
        for j in range(rw):
            patch = search_f[i:i+th, j:j+tw]
            result[i, j] = np.sum((patch - template_f) ** 2)

    return result


# ============================================================
# WHITEBOX: IoU — Intersection over Union
# ============================================================
def compute_iou(boxA, boxB):
    """
    Hitung IoU antara dua bounding box (x, y, w, h).
    Digunakan untuk deteksi drift pada optical flow tracker.
    """
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0


# ============================================================
# WHITEBOX: Lucas-Kanade Optical Flow (Single-Scale, Manual)
# ============================================================
def lucas_kanade_flow(prev_gray, curr_gray, points, win_size=5):
    """
    Estimasi optical flow menggunakan metode Lucas-Kanade secara MANUAL.

    3 Asumsi Utama (Topik 10):
        1. Brightness Constancy: I(x,y,t) = I(x+u, y+v, t+1)
        2. Small Motion: perpindahan (u,v) kecil antar frame
        3. Spatial Coherence: piksel tetangga bergerak serupa (window K×K)

    Persamaan Least Squares:
        A^T A · d = A^T b

        [u]   [Σ Ix²    Σ Ix·Iy]^{-1}  [-Σ Ix·It]
        [v] = [Σ Ix·Iy  Σ Iy²  ]       [-Σ Iy·It]

    Args:
        prev_gray: Frame sebelumnya (grayscale)
        curr_gray: Frame saat ini (grayscale)
        points: Array titik fitur (N, 1, 2) atau (N, 2)
        win_size: Ukuran jendela tetangga (default 5x5)
    Returns:
        new_points (N, 1, 2), status (N, 1)
    """
    half_win = win_size // 2
    h, w = prev_gray.shape[:2]

    # Hitung gradien spasial (Ix, Iy)
    Ix, Iy = compute_gradients(prev_gray)

    # Hitung gradien temporal (It = perbedaan antar frame)
    It = curr_gray.astype(np.float64) - prev_gray.astype(np.float64)

    pts = points.reshape(-1, 2)
    n = len(pts)
    new_points = np.zeros((n, 1, 2), dtype=np.float32)
    status = np.zeros((n, 1), dtype=np.uint8)

    for k in range(n):
        px = int(round(pts[k, 0]))
        py = int(round(pts[k, 1]))

        # Cek batas frame
        if (py - half_win < 0 or py + half_win >= h or
                px - half_win < 0 or px + half_win >= w):
            new_points[k, 0] = pts[k]
            continue

        # Ekstrak jendela lokal K×K
        ix_w = Ix[py - half_win:py + half_win + 1, px - half_win:px + half_win + 1]
        iy_w = Iy[py - half_win:py + half_win + 1, px - half_win:px + half_win + 1]
        it_w = It[py - half_win:py + half_win + 1, px - half_win:px + half_win + 1]

        # Bangun matriks A^T A (second-moment matrix)
        s_ix2 = np.sum(ix_w * ix_w)
        s_iy2 = np.sum(iy_w * iy_w)
        s_ixiy = np.sum(ix_w * iy_w)

        # Determinan untuk cek invertibilitas
        det = s_ix2 * s_iy2 - s_ixiy * s_ixiy

        if abs(det) < 1e-6:
            new_points[k, 0] = pts[k]
            continue

        # Bangun vektor A^T b
        s_ixit = np.sum(ix_w * it_w)
        s_iyit = np.sum(iy_w * it_w)

        # Invers matriks 2×2 secara manual
        inv_det = 1.0 / det
        u = inv_det * (s_iy2 * (-s_ixit) - s_ixiy * (-s_iyit))
        v = inv_det * (-s_ixiy * (-s_ixit) + s_ix2 * (-s_iyit))

        new_points[k, 0, 0] = pts[k, 0] + u
        new_points[k, 0, 1] = pts[k, 1] + v
        status[k, 0] = 1

    return new_points, status
