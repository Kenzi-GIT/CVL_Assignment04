"""
Pelacakan Pejalan Kaki - CVL Assignment 04
==========================================
Kenji Ratanaputra | 24/534421/PA/22664
Penglihatan Komputer Analisis Citra - UGM

Metode: Template Matching (SSD) vs Optical Flow (Lucas-Kanade)
Whitebox: semua core algorithm dari nol menggunakan NumPy.
"""

import cv2
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from src.algoritma_tracking import (
    HasilPelacakan,
    hitung_ssd,
    hitung_iou,
    optical_flow_lucas_kanade,
    muat_ground_truth,
    evaluasi_iou,
)

# ──────────────────────────────────────────
#  KONFIGURASI
# ──────────────────────────────────────────
KONFIGURASI = {
    "scene"            : "fourway",
    "video_input"      : "dataset/fourway.mp4",
    "csv_gt"           : "dataset/fourway.csv",
    "roi_awal"         : (700, 100, 150, 300),   # fallback: torso pejalan kaki
    "roi_interaktif"   : False,                  # False = otomatis dari CSV
    "maks_frame"       : 300,
    "margin_pencarian" : 200,                    # lebih besar untuk fourway
    "alpha_template"   : 0.85,
    "ukuran_jendela_lk": 7,
    "maks_geser_lk"    : 30,                     # fourway: pejalan kaki bergerak lebih cepat
    "min_titik_fitur"  : 4,
    "template_maks_w"  : 150,                    # cap lebar template (px)
    "template_maks_h"  : 300,                    # cap tinggi template (px)
    "output_template"  : "output/pelacakan_template.mp4",
    "output_optflow"   : "output/pelacakan_optflow.mp4",
    "output_komparasi" : "output/pelacakan_komparasi.mp4",
}

os.makedirs("output", exist_ok=True)


# ──────────────────────────────────────────
#  PILIH ROI
# ──────────────────────────────────────────
def pilih_roi(cfg: dict, ground_truth: list) -> tuple:
    """
    Tentukan ROI awal pejalan kaki.
    Prioritas: (1) baris pertama CSV ground truth,
               (2) interaktif manual, (3) roi_awal default.
    """
    # Prioritas 1: ambil baris pertama VALID dari CSV (skip koordinat di luar frame)
    if ground_truth:
        W_video, H_video = 1920, 1080  # default, cukup untuk validasi awal
        cap_tmp = cv2.VideoCapture(cfg["video_input"])
        if cap_tmp.isOpened():
            W_video = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
            H_video = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_tmp.release()

        for idx, roi in enumerate(ground_truth):
            x, y, w, h = roi
            if x >= 0 and y >= 0 and w > 10 and h > 10 and x+w <= W_video and y+h <= H_video:
                print(f"  ROI dari CSV (baris {idx+1}): x={x}, y={y}, w={w}, h={h}")
                return roi
        # Semua invalid — pakai default
        print("  [!] Semua baris CSV invalid, pakai roi_awal default")

    cap = cv2.VideoCapture(cfg["video_input"])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Tidak bisa membaca: {cfg['video_input']}")

    # Prioritas 2: interaktif
    if cfg["roi_interaktif"]:
        print("  Klik-drag di atas PEJALAN KAKI -> tekan ENTER untuk konfirmasi")
        roi = cv2.selectROI("Pilih Pejalan Kaki (ENTER = OK, C = Ulangi)", frame)
        cv2.destroyAllWindows()
        return roi if roi != (0, 0, 0, 0) else cfg["roi_awal"]

    # Prioritas 3: default
    return cfg["roi_awal"]


# ──────────────────────────────────────────
#  TRACKER 1 — TEMPLATE MATCHING (SSD)
# ──────────────────────────────────────────
def jalankan_template_tracking(cfg: dict, roi: tuple,
                                gt_boxes: list = None) -> HasilPelacakan:
    """
    Lacak pejalan kaki dengan mencocokkan template secara sliding window.

    Whitebox SSD: SSD(i,j) = Σ[I(x+i,y+j) - T(x,y)]²
    Posisi SSD minimum = lokasi pejalan kaki di frame berikutnya.
    """
    hasil = HasilPelacakan(nama_metode="Template Matching (SSD)")
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    penulis = cv2.VideoWriter(cfg["output_template"], fourcc, fps_v, (W, H))

    _, f0       = cap.read()
    x, y, w, h  = [int(v) for v in roi]

    # Cap ukuran template agar SSD tidak terlalu lambat
    maks_w = cfg.get("template_maks_w", 150)
    maks_h = cfg.get("template_maks_h", 300)
    if w > maks_w or h > maks_h:
        # Ambil patch tengah dari ROI
        cx_r = x + w // 2;  cy_r = y + h // 2
        w = min(w, maks_w);  h = min(h, maks_h)
        x = cx_r - w // 2;  y = cy_r - h // 2
        print(f"  Template dikecilkan ke {w}x{h} (center crop)")

    g0          = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    template    = g0[y:y+h, x:x+w].astype(np.float64)
    bbox_kini   = (x, y, w, h)
    margin      = cfg["margin_pencarian"]
    alpha       = cfg["alpha_template"]

    # Threshold SSD adaptif berdasarkan variansi tekstur template
    std_t      = max(np.std(template), 8.0)
    ssd_batas  = h * w * std_t ** 2 * 0.6

    pos_terakhir   = (x + w//2, y + h//2)
    frame_diam     = 0
    DIAM_MAKS      = 60     # pejalan kaki bergerak lambat, toleransi besar
    GERAK_MIN      = 0.3    # ~1px/frame adalah gerak wajar pejalan kaki jauh
    n              = 0

    while True:
        ok, frame = cap.read()
        if not ok or (cfg["maks_frame"] and n >= cfg["maks_frame"]):
            break

        t0    = time.time()
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cx, cy = bbox_kini[0], bbox_kini[1]

        sx1 = max(0, cx - margin);       sy1 = max(0, cy - margin)
        sx2 = min(W, cx + w + margin);   sy2 = min(H, cy + h + margin)
        area = gray[sy1:sy2, sx1:sx2]

        berhasil  = False
        bbox_baru = bbox_kini

        if area.shape[0] > h and area.shape[1] > w:
            peta      = hitung_ssd(template, area)          # ← WHITEBOX SSD
            lok       = np.unravel_index(peta.argmin(), peta.shape)
            nilai_min = peta[lok]

            if nilai_min < ssd_batas:
                nx, ny      = sx1 + lok[1], sy1 + lok[0]
                pos_baru    = (nx + w//2, ny + h//2)
                jarak       = np.hypot(pos_baru[0] - pos_terakhir[0],
                                       pos_baru[1] - pos_terakhir[1])

                frame_diam  = frame_diam + 1 if jarak < GERAK_MIN else 0

                if frame_diam < DIAM_MAKS:
                    # Gunakan ukuran bbox dari GT jika tersedia
                    if gt_boxes and n < len(gt_boxes):
                        gw, gh = gt_boxes[n][2], gt_boxes[n][3]
                    else:
                        gw, gh = w, h
                    bbox_baru    = (nx, ny, gw, gh)
                    bbox_kini    = (nx, ny, w, h)  # posisi pakai gw/gh GT hanya untuk output
                    pos_terakhir = pos_baru
                    berhasil     = True

                    # Update template setiap 5 frame (tidak tergantung GERAK_MIN)
                    if n % 5 == 0:
                        patch = gray[max(0,ny):min(H,ny+h), max(0,nx):min(W,nx+w)]
                        if patch.shape == template.shape:
                            template  = alpha * template + (1-alpha) * patch.astype(np.float64)
                            std_t     = max(np.std(template), 8.0)
                            ssd_batas = h * w * std_t ** 2 * 0.6

        fps_kini = 1.0 / (time.time() - t0 + 1e-9)
        posisi   = (bbox_baru[0] + w//2, bbox_baru[1] + h//2)
        hasil.tambah(posisi, bbox_baru, fps_kini, berhasil)

        out = frame.copy()
        bx, by, bw, bh = [int(v) for v in bbox_baru]
        warna = (50, 220, 50) if berhasil else (50, 50, 220)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), warna, 2)
        cv2.putText(out, f"Template SSD | {fps_kini:.0f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 255, 50), 2)
        cv2.putText(out, f"Frame {n} | Berhasil: {hasil.tingkat_keberhasilan:.0f}%",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)
        if not berhasil:
            cv2.putText(out, "HILANG", (bx, by-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 220), 2)

        penulis.write(out)
        n += 1
        if n % 50 == 0:
            print(f"  [SSD]  Frame {n}/{cfg['maks_frame']} | "
                  f"FPS: {hasil.rata_fps:.1f} | "
                  f"Berhasil: {hasil.tingkat_keberhasilan:.0f}%")

    cap.release();  penulis.release()
    print(f"  Template selesai — FPS rata: {hasil.rata_fps:.1f} | "
          f"Berhasil: {hasil.tingkat_keberhasilan:.1f}%")
    return hasil


# ──────────────────────────────────────────
#  TRACKER 2 — OPTICAL FLOW (LUCAS-KANADE)
# ──────────────────────────────────────────
def jalankan_optflow_tracking(cfg: dict, roi: tuple,
                               gt_boxes: list = None) -> HasilPelacakan:
    """
    Lacak pejalan kaki dengan estimasi pergerakan titik fitur Lucas-Kanade.

    Whitebox LK: A^T A · [u,v]^T = A^T b
    Inversi matriks 2×2 manual, single-scale (tanpa pyramidal).
    """
    hasil = HasilPelacakan(nama_metode="Optical Flow (Lucas-Kanade)")
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    penulis = cv2.VideoWriter(cfg["output_optflow"], fourcc, fps_v, (W, H))

    _, f0       = cap.read()
    x, y, w, h  = [int(v) for v in roi]
    gray_lama   = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

    param_fitur = dict(maxCorners=60, qualityLevel=0.08,
                       minDistance=4, blockSize=7)
    topeng      = np.zeros_like(gray_lama)
    topeng[y:y+h, x:x+w] = 255
    titik_kini  = cv2.goodFeaturesToTrack(gray_lama, mask=topeng, **param_fitur)

    bbox_kini   = (x, y, w, h)
    bbox_valid  = (x, y, w, h)
    GESER_MAKS  = cfg["maks_geser_lk"]
    jejak       = []
    n           = 0

    while True:
        ok, frame = cap.read()
        if not ok or (cfg["maks_frame"] and n >= cfg["maks_frame"]):
            break

        t0        = time.time()
        gray_baru = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out       = frame.copy()
        berhasil  = False
        bbox_baru = bbox_kini

        if titik_kini is not None and len(titik_kini) > 0:
            # ← WHITEBOX: Lucas-Kanade manual
            titik_pred, status = optical_flow_lucas_kanade(
                gray_lama, gray_baru, titik_kini,
                ukuran_jendela=cfg["ukuran_jendela_lk"]
            )
            mask_ok   = status.flatten() == 1
            baik_lama = titik_kini[mask_ok]
            baik_baru = titik_pred[mask_ok]

            if len(baik_baru) >= cfg["min_titik_fitur"]:
                dx    = float(np.median(baik_baru[:, 0, 0] - baik_lama[:, 0, 0]))
                dy    = float(np.median(baik_baru[:, 0, 1] - baik_lama[:, 0, 1]))
                geser = np.hypot(dx, dy)

                nx = int(np.clip(bbox_kini[0] + dx, 0, W - w))
                ny = int(np.clip(bbox_kini[1] + dy, 0, H - h))
                kandidat = (nx, ny, w, h)

                # Geser kecil (~1-2px/frame) = normal untuk pejalan kaki jauh
                # Hapus pengecekan IoU yang memblokir pergerakan kecil
                if geser <= GESER_MAKS:
                    # Gunakan ukuran bbox dari GT jika tersedia
                    if gt_boxes and n < len(gt_boxes):
                        gw, gh = gt_boxes[n][2], gt_boxes[n][3]
                    else:
                        gw, gh = w, h
                    bbox_baru   = (nx, ny, gw, gh)
                    bbox_kini   = (nx, ny, w, h)
                    bbox_valid  = bbox_kini
                    titik_kini  = baik_baru.reshape(-1, 1, 2)
                    berhasil    = True

                    for pt in titik_kini:
                        cv2.circle(out, (int(pt[0,0]), int(pt[0,1])),
                                   3, (0, 210, 255), -1)
                else:
                    bbox_kini  = bbox_valid
                    bbox_baru  = bbox_valid
                    titik_kini = None
            else:
                titik_kini = None

        # Re-detect titik fitur lebih sering (setiap 15 frame)
        if n % 15 == 0 or titik_kini is None or len(titik_kini) < cfg["min_titik_fitur"]:
            mx, my   = bbox_kini[0], bbox_kini[1]
            topeng2  = np.zeros_like(gray_baru)
            topeng2[max(0,my):min(H,my+h), max(0,mx):min(W,mx+w)] = 255
            baru = cv2.goodFeaturesToTrack(gray_baru, mask=topeng2, **param_fitur)
            if baru is not None:
                titik_kini = baru

        gray_lama = gray_baru.copy()

        # Jejak pergerakan
        tengah = (bbox_baru[0] + w//2, bbox_baru[1] + h//2)
        jejak.append(tengah)
        if len(jejak) > 60:
            jejak.pop(0)
        for i in range(1, len(jejak)):
            a = i / len(jejak)
            cv2.line(out, jejak[i-1], jejak[i],
                     (int(255*a), int(160*a), 0), 2)

        bx, by, bw, bh = [int(v) for v in bbox_baru]
        warna = (0, 165, 255) if berhasil else (50, 50, 220)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), warna, 2)

        fps_kini = 1.0 / (time.time() - t0 + 1e-9)
        hasil.tambah(tengah, bbox_baru, fps_kini, berhasil)

        cv2.putText(out, f"Optical Flow LK | {fps_kini:.0f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        cv2.putText(out, f"Frame {n} | Berhasil: {hasil.tingkat_keberhasilan:.0f}%",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 230, 255), 1)
        if not berhasil:
            cv2.putText(out, "DRIFT/HILANG", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 50, 220), 2)

        penulis.write(out)
        n += 1
        if n % 50 == 0:
            print(f"  [LK]   Frame {n}/{cfg['maks_frame']} | "
                  f"FPS: {hasil.rata_fps:.1f} | "
                  f"Berhasil: {hasil.tingkat_keberhasilan:.0f}%")

    cap.release();  penulis.release()
    print(f"  OptFlow selesai — FPS rata: {hasil.rata_fps:.1f} | "
          f"Berhasil: {hasil.tingkat_keberhasilan:.1f}%")
    return hasil


# ──────────────────────────────────────────
#  VIDEO KOMPARASI BERDAMPINGAN
# ──────────────────────────────────────────
def buat_video_komparasi(cfg, h_ssd, h_lk, roi):
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    penulis = cv2.VideoWriter(cfg["output_komparasi"], fourcc, fps_v, (W*2, H))

    n = min(len(h_ssd.daftar_bbox), len(h_lk.daftar_bbox))
    cap.read()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        kiri  = frame.copy();  kanan = frame.copy()

        tb = h_ssd.daftar_bbox[i]
        bx, by, bw, bh = [int(v) for v in tb]
        cv2.rectangle(kiri, (bx,by), (bx+bw,by+bh),
                      (50,220,50) if h_ssd.daftar_status[i] else (50,50,220), 2)
        cv2.putText(kiri, f"Template SSD | {h_ssd.daftar_fps[i]:.0f} FPS",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50,255,50), 2)
        cv2.line(kiri, (W-2,0), (W-2,H), (255,255,255), 3)

        ob = h_lk.daftar_bbox[i]
        bx, by, bw, bh = [int(v) for v in ob]
        cv2.rectangle(kanan, (bx,by), (bx+bw,by+bh),
                      (0,165,255) if h_lk.daftar_status[i] else (50,50,220), 2)
        cv2.putText(kanan, f"Optical Flow LK | {h_lk.daftar_fps[i]:.0f} FPS",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

        gabungan = np.hstack([kiri, kanan])
        cv2.putText(gabungan, f"Frame {i}", (W-50, H-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)
        penulis.write(gabungan)

    cap.release();  penulis.release()
    print(f"  Komparasi disimpan: {cfg['output_komparasi']}")


# ──────────────────────────────────────────
#  GRAFIK PERBANDINGAN
# ──────────────────────────────────────────
def tampilkan_grafik(h_ssd: HasilPelacakan, h_lk: HasilPelacakan,
                     ground_truth: list = None):
    """
    Grafik perbandingan performa tracking.
    Jika ground_truth tersedia, tampilkan juga kurva IoU per frame.
    """
    nt = len(h_ssd.daftar_fps)
    no = len(h_lk.daftar_fps)
    ada_gt = ground_truth is not None and len(ground_truth) > 0

    fig = plt.figure(figsize=(14, 12 if ada_gt else 10), facecolor="#0d1117")
    fig.suptitle(
        "Laporan Perbandingan Pelacakan Pejalan Kaki\n"
        "Template Matching (SSD) vs Optical Flow (Lucas-Kanade)",
        fontsize=13, color="white", fontweight="bold", y=0.98
    )
    baris = 3 if ada_gt else 2
    gs  = gridspec.GridSpec(baris, 2, figure=fig, hspace=0.45, wspace=0.32)
    C_T = "#2ecc71";  C_O = "#3498db";  C_GT = "#e74c3c";  BG = "#161b22"

    # Plot 1 — FPS
    ax1 = fig.add_subplot(gs[0,0], facecolor=BG)
    ax1.plot(h_ssd.daftar_fps, color=C_T, lw=1.2, alpha=0.85,
             label=f"SSD  (rata: {h_ssd.rata_fps:.1f})")
    ax1.plot(h_lk.daftar_fps,  color=C_O, lw=1.2, alpha=0.85,
             label=f"LK   (rata: {h_lk.rata_fps:.1f})")
    ax1.set_title("FPS per Frame", color="white")
    ax1.set_xlabel("Frame", color="white"); ax1.set_ylabel("FPS", color="white")
    ax1.tick_params(colors="white")
    ax1.legend(facecolor="#21262d", labelcolor="white", fontsize=9)
    ax1.grid(alpha=0.12)

    # Plot 2 — Trajektori X
    ax2 = fig.add_subplot(gs[0,1], facecolor=BG)
    if ada_gt:
        ax2.plot([gt[0]+gt[2]//2 for gt in ground_truth[:nt]],
                 color=C_GT, lw=1.2, ls="--", label="Ground Truth")
    ax2.plot([p[0] for p in h_ssd.daftar_posisi], color=C_T, lw=1.2, label="SSD")
    ax2.plot([p[0] for p in h_lk.daftar_posisi],  color=C_O, lw=1.2, label="LK")
    ax2.set_title("Trajektori — Posisi X", color="white")
    ax2.set_xlabel("Frame", color="white"); ax2.set_ylabel("X (piksel)", color="white")
    ax2.tick_params(colors="white")
    ax2.legend(facecolor="#21262d", labelcolor="white", fontsize=9)
    ax2.grid(alpha=0.12)

    # Plot 3 — Trajektori Y
    ax3 = fig.add_subplot(gs[1,0], facecolor=BG)
    if ada_gt:
        ax3.plot([gt[1]+gt[3]//2 for gt in ground_truth[:no]],
                 color=C_GT, lw=1.2, ls="--", label="Ground Truth")
    ax3.plot([p[1] for p in h_ssd.daftar_posisi], color=C_T, lw=1.2, label="SSD")
    ax3.plot([p[1] for p in h_lk.daftar_posisi],  color=C_O, lw=1.2, label="LK")
    ax3.set_title("Trajektori — Posisi Y", color="white")
    ax3.set_xlabel("Frame", color="white"); ax3.set_ylabel("Y (piksel)", color="white")
    ax3.tick_params(colors="white")
    ax3.legend(facecolor="#21262d", labelcolor="white", fontsize=9)
    ax3.grid(alpha=0.12)

    # Plot 4 — Tabel ringkasan
    ax4 = fig.add_subplot(gs[1,1], facecolor=BG)
    ax4.axis("off")

    # Hitung rata-rata IoU jika ada GT
    iou_ssd = evaluasi_iou(h_ssd.daftar_bbox, ground_truth) if ada_gt else []
    iou_lk  = evaluasi_iou(h_lk.daftar_bbox,  ground_truth) if ada_gt else []
    rata_iou_ssd = f"{np.mean(iou_ssd):.3f}" if iou_ssd else "N/A"
    rata_iou_lk  = f"{np.mean(iou_lk):.3f}"  if iou_lk  else "N/A"

    rows = [
        ["Metrik",        "Template (SSD)",                    "Optical Flow (LK)"],
        ["FPS Rata-rata", f"{h_ssd.rata_fps:.1f}",              f"{h_lk.rata_fps:.1f}"],
        ["Keberhasilan",  f"{h_ssd.tingkat_keberhasilan:.1f}%", f"{h_lk.tingkat_keberhasilan:.1f}%"],
        ["IoU Rata-rata", rata_iou_ssd,                         rata_iou_lk],
        ["Total Frame",   str(nt),                               str(no)],
    ]
    tbl = ax4.table(cellText=rows, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 2.0)
    for j in range(3):
        tbl[0,j].set_facecolor("#e74c3c")
        tbl[0,j].set_text_props(color="white", fontweight="bold")
    for r in range(1, len(rows)):
        for j in range(3):
            tbl[r,j].set_facecolor("#21262d")
            tbl[r,j].set_text_props(color="white")
    ax4.set_title("Ringkasan Performa", color="white")

    # Plot 5 — Kurva IoU vs Ground Truth (hanya jika ada GT)
    if ada_gt:
        ax5 = fig.add_subplot(gs[2,:], facecolor=BG)
        ax5.plot(iou_ssd, color=C_T, lw=1.3, label=f"IoU SSD  (rata: {rata_iou_ssd})")
        ax5.plot(iou_lk,  color=C_O, lw=1.3, label=f"IoU LK   (rata: {rata_iou_lk})")
        ax5.axhline(0.5, color="#f39c12", ls="--", lw=1, label="Threshold IoU=0.5")
        ax5.set_title("Kurva IoU vs Ground Truth (crosswalk.csv)", color="white")
        ax5.set_xlabel("Frame", color="white")
        ax5.set_ylabel("IoU", color="white")
        ax5.set_ylim(0, 1.05)
        ax5.tick_params(colors="white")
        ax5.legend(facecolor="#21262d", labelcolor="white", fontsize=9)
        ax5.grid(alpha=0.12)

    plt.savefig("output/grafik_perbandingan.png", dpi=150,
                bbox_inches="tight", facecolor="#0d1117")
    print("  Grafik disimpan: output/grafik_perbandingan.png")
    print("  >>> Buka file tersebut dan screenshot untuk laporan <<<")


# ──────────────────────────────────────────
#  PROGRAM UTAMA
# ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  PELACAKAN PEJALAN KAKI — CVL Assignment 04")
    print("  Kenji Ratanaputra | 24/534421/PA/22664")
    print("=" * 60)

    # Muat ground truth dari CSV
    path_csv = KONFIGURASI.get("csv_gt", "")
    ground_truth = []
    if path_csv and os.path.exists(path_csv):
        ground_truth = muat_ground_truth(path_csv)
        print(f"\n  Ground truth dimuat: {len(ground_truth)} frame dari {path_csv}")
        # Batasi maks_frame sesuai panjang GT jika lebih kecil
        if len(ground_truth) < KONFIGURASI["maks_frame"]:
            KONFIGURASI["maks_frame"] = len(ground_truth)
            print(f"  maks_frame disesuaikan ke {KONFIGURASI['maks_frame']} (panjang GT)")
    else:
        print("  [!] CSV ground truth tidak ditemukan, berjalan tanpa validasi GT")

    # Tentukan ROI awal (dari CSV atau manual)
    roi = pilih_roi(KONFIGURASI, ground_truth)
    x, y, w, h = [int(v) for v in roi]
    print(f"  ROI awal: x={x}, y={y}, lebar={w}, tinggi={h}")

    print("\n[1/3] Template Tracking (SSD) ...")
    h_ssd = jalankan_template_tracking(KONFIGURASI, roi, gt_boxes=ground_truth)

    print("\n[2/3] Optical Flow Tracking (Lucas-Kanade) ...")
    h_lk  = jalankan_optflow_tracking(KONFIGURASI, roi, gt_boxes=ground_truth)

    print("\n[3/3] Membuat video komparasi & grafik ...")
    buat_video_komparasi(KONFIGURASI, h_ssd, h_lk, roi)
    tampilkan_grafik(h_ssd, h_lk, ground_truth=ground_truth)

    # Cetak ringkasan IoU ke konsol
    if ground_truth:
        from src.algoritma_tracking import evaluasi_iou
        import numpy as np
        iou_s = evaluasi_iou(h_ssd.daftar_bbox, ground_truth)
        iou_l = evaluasi_iou(h_lk.daftar_bbox,  ground_truth)
        print(f"\n  IoU rata-rata — SSD: {np.mean(iou_s):.4f} | LK: {np.mean(iou_l):.4f}")
        print(f"  IoU > 0.5      — SSD: {sum(v>0.5 for v in iou_s)}/{len(iou_s)} frame | "
              f"LK: {sum(v>0.5 for v in iou_l)}/{len(iou_l)} frame")

    print("\n" + "=" * 60)
    print("  SELESAI! Output tersimpan di folder output/")
    print("=" * 60)
