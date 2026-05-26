"""
Program Pelacakan Objek - CVL Assignment 04
============================================
Kenji Ratanaputra | 24/534421/PA/22664
Penglihatan Komputer Analisis Citra - UGM

Dua metode pelacakan (whitebox):
  1. Template Matching berbasis SSD
  2. Optical Flow Lucas-Kanade (single-scale)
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
    HasilTracking,
    hitung_ssd,
    hitung_iou,
    optical_flow_lucas_kanade,
)

# ──────────────────────────────────────────
#  KONFIGURASI
# ──────────────────────────────────────────
KONFIGURASI = {
    "video_input"      : "dataset/video.mp4",
    "roi_awal"         : (300, 200, 80, 60),   # (x, y, lebar, tinggi)
    "roi_interaktif"   : False,                 # Ganti True untuk pilih manual
    "maks_frame"       : 200,
    "margin_pencarian" : 50,                    # px di sekitar posisi terakhir
    "alpha_template"   : 0.8,                   # Bobot update template
    "ukuran_jendela_lk": 5,                     # Jendela KxK untuk LK
    "maks_geser_lk"    : 40,                    # Batas shift per frame
    "min_titik_fitur"  : 5,                     # Minimum titik sebelum re-detect
    "output_template"  : "output/pelacakan_template.mp4",
    "output_optflow"   : "output/pelacakan_optflow.mp4",
    "output_komparasi" : "output/pelacakan_komparasi.mp4",
}

os.makedirs("output", exist_ok=True)


# ──────────────────────────────────────────
#  PILIH ROI
# ──────────────────────────────────────────
def pilih_roi(cfg: dict) -> tuple:
    cap = cv2.VideoCapture(cfg["video_input"])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Gagal membaca: {cfg['video_input']}")

    if cfg["roi_interaktif"]:
        print("Klik-drag untuk pilih objek, lalu tekan ENTER")
        roi = cv2.selectROI("Pilih Objek", frame)
        cv2.destroyAllWindows()
        return roi if roi != (0, 0, 0, 0) else cfg["roi_awal"]

    return cfg["roi_awal"]


# ──────────────────────────────────────────
#  TRACKER 1 — TEMPLATE MATCHING (SSD)
# ──────────────────────────────────────────
def jalankan_template_tracking(cfg: dict, roi: tuple) -> HasilTracking:
    """
    Melacak objek dengan mencocokkan template menggunakan SSD (whitebox).
    SSD(i,j) = Σ [I(x+i,y+j) - T(x,y)]²  →  posisi minimum = match terbaik.
    """
    hasil = HasilTracking(nama_metode="Template Matching (SSD)")
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    penulis = None
    if cfg["output_template"]:
        fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
        penulis = cv2.VideoWriter(cfg["output_template"], fourcc, fps_v, (W, H))

    # Inisialisasi template dari frame pertama
    _, f0      = cap.read()
    x, y, w, h = roi
    g0         = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    template   = g0[y:y+h, x:x+w].astype(np.float64)
    bbox_kini  = roi
    margin     = cfg["margin_pencarian"]
    ssd_batas  = h * w * 2500        # Threshold SSD
    n_frame    = 0

    while True:
        ok, frame = cap.read()
        if not ok or (cfg["maks_frame"] and n_frame >= cfg["maks_frame"]):
            break

        t0   = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cx, cy = bbox_kini[0], bbox_kini[1]
        sx1 = max(0, cx - margin);  sy1 = max(0, cy - margin)
        sx2 = min(W, cx+w+margin);  sy2 = min(H, cy+h+margin)
        area = gray[sy1:sy2, sx1:sx2]

        berhasil  = False
        bbox_baru = bbox_kini

        if area.shape[0] > h and area.shape[1] > w:
            peta = hitung_ssd(template, area)           # ← WHITEBOX
            nilai_min = peta.min()
            lok   = np.unravel_index(peta.argmin(), peta.shape)

            if nilai_min < ssd_batas:
                nx, ny    = sx1 + lok[1], sy1 + lok[0]
                bbox_baru = (nx, ny, w, h)
                bbox_kini = bbox_baru
                berhasil  = True

                if n_frame % 10 == 0:
                    patch = gray[max(0,ny):min(H,ny+h), max(0,nx):min(W,nx+w)]
                    if patch.shape == template.shape:
                        alpha    = cfg["alpha_template"]
                        template = alpha * template + (1 - alpha) * patch.astype(np.float64)

        fps_kini = 1.0 / (time.time() - t0 + 1e-9)
        posisi   = (bbox_baru[0]+w//2, bbox_baru[1]+h//2)
        hasil.tambah(posisi, bbox_baru, fps_kini, berhasil)

        # Visualisasi
        out = frame.copy()
        bx, by, bw, bh = [int(v) for v in bbox_baru]
        warna = (0, 210, 0) if berhasil else (0, 0, 200)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), warna, 2)
        cv2.putText(out, f"Template SSD | {fps_kini:.0f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 255, 50), 2)
        cv2.putText(out, f"Frame {n_frame} | Keberhasilan: {hasil.tingkat_keberhasilan:.0f}%",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

        if penulis:
            penulis.write(out)

        n_frame += 1
        if n_frame % 50 == 0:
            print(f"  [Template] Frame {n_frame}/{cfg['maks_frame']} | "
                  f"FPS rata: {hasil.rata_fps:.1f} | "
                  f"Keberhasilan: {hasil.tingkat_keberhasilan:.0f}%")

    cap.release()
    if penulis:
        penulis.release()
    print(f"  Template selesai — {n_frame} frame | "
          f"FPS: {hasil.rata_fps:.1f} | "
          f"Keberhasilan: {hasil.tingkat_keberhasilan:.1f}%")
    return hasil


# ──────────────────────────────────────────
#  TRACKER 2 — OPTICAL FLOW (LUCAS-KANADE)
# ──────────────────────────────────────────
def jalankan_optflow_tracking(cfg: dict, roi: tuple) -> HasilTracking:
    """
    Melacak objek dengan estimasi pergerakan titik fitur (LK whitebox).
    Penyelesaian: A^T A [u,v]^T = A^T b  →  invers manual matriks 2×2.
    """
    hasil = HasilTracking(nama_metode="Optical Flow (Lucas-Kanade)")
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    penulis = None
    if cfg["output_optflow"]:
        fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
        penulis = cv2.VideoWriter(cfg["output_optflow"], fourcc, fps_v, (W, H))

    _, f0       = cap.read()
    x, y, w, h  = roi
    gray_lama   = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

    # Deteksi titik fitur awal di dalam ROI (Shi-Tomasi / Harris)
    param_fitur = dict(maxCorners=50, qualityLevel=0.1, minDistance=5, blockSize=7)
    topeng      = np.zeros_like(gray_lama)
    topeng[y:y+h, x:x+w] = 255
    titik_kini  = cv2.goodFeaturesToTrack(gray_lama, mask=topeng, **param_fitur)

    bbox_kini   = roi
    bbox_valid  = roi
    jejak       = []
    GESER_MAKS  = cfg["maks_geser_lk"]
    n_frame     = 0

    while True:
        ok, frame = cap.read()
        if not ok or (cfg["maks_frame"] and n_frame >= cfg["maks_frame"]):
            break

        t0        = time.time()
        gray_baru = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out       = frame.copy()
        berhasil  = False
        bbox_baru = bbox_kini

        if titik_kini is not None and len(titik_kini) > 0:
            # ← WHITEBOX: Lucas-Kanade manual
            titik_prediksi, status = optical_flow_lucas_kanade(
                gray_lama, gray_baru, titik_kini,
                ukuran_jendela=cfg["ukuran_jendela_lk"]
            )
            mask_ok   = status.flatten() == 1
            baik_lama = titik_kini[mask_ok]
            baik_baru = titik_prediksi[mask_ok]

            if len(baik_baru) > 3:
                dx = float(np.median(baik_baru[:, 0, 0] - baik_lama[:, 0, 0]))
                dy = float(np.median(baik_baru[:, 0, 1] - baik_lama[:, 0, 1]))
                geser = np.hypot(dx, dy)

                nx = int(np.clip(bbox_kini[0] + dx, 0, W - w))
                ny = int(np.clip(bbox_kini[1] + dy, 0, H - h))
                kandidat = (nx, ny, w, h)

                if hitung_iou(bbox_kini, kandidat) > 0.3 and geser < GESER_MAKS:
                    bbox_baru  = kandidat
                    bbox_kini  = bbox_baru
                    bbox_valid = bbox_kini
                    titik_kini = baik_baru.reshape(-1, 1, 2)
                    berhasil   = True

                    # Gambar titik fitur
                    for pt in titik_kini:
                        cv2.circle(out, (int(pt[0,0]), int(pt[0,1])), 3, (0, 200, 255), -1)
                else:
                    bbox_kini  = bbox_valid
                    bbox_baru  = bbox_valid
                    titik_kini = None
            else:
                titik_kini = None

        # Re-deteksi titik fitur jika habis atau berkala
        if n_frame % 30 == 0 or titik_kini is None or len(titik_kini) < cfg["min_titik_fitur"]:
            mx, my = bbox_kini[0], bbox_kini[1]
            topeng2 = np.zeros_like(gray_baru)
            topeng2[max(0,my):min(H,my+h), max(0,mx):min(W,mx+w)] = 255
            titik_baru = cv2.goodFeaturesToTrack(gray_baru, mask=topeng2, **param_fitur)
            if titik_baru is not None:
                titik_kini = titik_baru

        gray_lama = gray_baru.copy()

        # Jejak pergerakan
        tengah = (bbox_baru[0]+w//2, bbox_baru[1]+h//2)
        jejak.append(tengah)
        if len(jejak) > 50:
            jejak.pop(0)
        for i in range(1, len(jejak)):
            a = i / len(jejak)
            cv2.line(out, jejak[i-1], jejak[i],
                     (int(0*a), int(180*a), int(255*a)), 2)

        bx, by, bw, bh = [int(v) for v in bbox_baru]
        warna = (0, 165, 255) if berhasil else (0, 0, 200)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), warna, 2)

        fps_kini = 1.0 / (time.time() - t0 + 1e-9)
        posisi   = tengah
        hasil.tambah(posisi, bbox_baru, fps_kini, berhasil)

        cv2.putText(out, f"Optical Flow LK | {fps_kini:.0f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        cv2.putText(out, f"Frame {n_frame} | Keberhasilan: {hasil.tingkat_keberhasilan:.0f}%",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 230, 255), 1)
        if not berhasil:
            cv2.putText(out, "DRIFT/HILANG", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

        if penulis:
            penulis.write(out)

        n_frame += 1
        if n_frame % 50 == 0:
            print(f"  [OptFlow]  Frame {n_frame}/{cfg['maks_frame']} | "
                  f"FPS rata: {hasil.rata_fps:.1f} | "
                  f"Keberhasilan: {hasil.tingkat_keberhasilan:.0f}%")

    cap.release()
    if penulis:
        penulis.release()
    print(f"  OptFlow selesai — {n_frame} frame | "
          f"FPS: {hasil.rata_fps:.1f} | "
          f"Keberhasilan: {hasil.tingkat_keberhasilan:.1f}%")
    return hasil


# ──────────────────────────────────────────
#  VIDEO KOMPARASI BERDAMPINGAN
# ──────────────────────────────────────────
def buat_video_komparasi(cfg: dict, hasil_t: HasilTracking,
                         hasil_o: HasilTracking, roi: tuple):
    cap   = cv2.VideoCapture(cfg["video_input"])
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    penulis = cv2.VideoWriter(cfg["output_komparasi"], fourcc, fps_v, (W*2, H))

    _, w, h = roi[0], roi[2], roi[3]
    n = min(len(hasil_t.daftar_bbox), len(hasil_o.daftar_bbox), cfg["maks_frame"] or 999)
    cap.read()   # skip frame init
    i = 0

    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        kiri  = frame.copy()
        kanan = frame.copy()

        tb = hasil_t.daftar_bbox[i]
        bx, by, bw, bh = [int(v) for v in tb]
        warna_t = (0, 210, 0) if hasil_t.daftar_status[i] else (0, 0, 200)
        cv2.rectangle(kiri, (bx, by), (bx+bw, by+bh), warna_t, 2)
        cv2.putText(kiri, f"Template SSD | {hasil_t.daftar_fps[i]:.0f} FPS",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 255, 50), 2)
        cv2.line(kiri, (W-2, 0), (W-2, H), (255, 255, 255), 3)

        ob = hasil_o.daftar_bbox[i]
        bx, by, bw, bh = [int(v) for v in ob]
        warna_o = (0, 165, 255) if hasil_o.daftar_status[i] else (0, 0, 200)
        cv2.rectangle(kanan, (bx, by), (bx+bw, by+bh), warna_o, 2)
        cv2.putText(kanan, f"Optical Flow LK | {hasil_o.daftar_fps[i]:.0f} FPS",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        gabungan = np.hstack([kiri, kanan])
        cv2.putText(gabungan, f"Frame {i}", (W-45, H-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        penulis.write(gabungan)
        i += 1

    cap.release()
    penulis.release()
    print(f"  Video komparasi disimpan: {cfg['output_komparasi']}")


# ──────────────────────────────────────────
#  TAMPILKAN GRAFIK (untuk di-screenshot)
# ──────────────────────────────────────────
def tampilkan_grafik(hasil_t: HasilTracking, hasil_o: HasilTracking):
    """
    Tampilkan grafik perbandingan performa di layar.
    Screenshot hasilnya secara manual untuk laporan.
    """
    nt = len(hasil_t.daftar_fps)
    no = len(hasil_o.daftar_fps)

    fig = plt.figure(figsize=(14, 10), facecolor="#1a1a2e")
    fig.suptitle("Laporan Perbandingan Pelacakan Objek\n"
                 "Template Matching (SSD) vs Optical Flow (Lucas-Kanade)",
                 fontsize=14, color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

    warna_tmpl = "#2ecc71"
    warna_opt  = "#3498db"
    bg_ax      = "#16213e"

    # 1. FPS per frame
    ax1 = fig.add_subplot(gs[0, 0], facecolor=bg_ax)
    ax1.plot(range(nt), hasil_t.daftar_fps, color=warna_tmpl, alpha=0.8,
             linewidth=1.2, label=f"Template (rata: {hasil_t.rata_fps:.1f})")
    ax1.plot(range(no), hasil_o.daftar_fps, color=warna_opt, alpha=0.8,
             linewidth=1.2, label=f"Optical Flow (rata: {hasil_o.rata_fps:.1f})")
    ax1.set_title("FPS per Frame", color="white")
    ax1.set_xlabel("Frame", color="white"); ax1.set_ylabel("FPS", color="white")
    ax1.tick_params(colors="white"); ax1.legend(facecolor="#0f3460", labelcolor="white")
    ax1.grid(True, alpha=0.15)

    # 2. Trajektori X
    ax2 = fig.add_subplot(gs[0, 1], facecolor=bg_ax)
    ax2.plot([p[0] for p in hasil_t.daftar_posisi], color=warna_tmpl, linewidth=1.2,
             label="Template")
    ax2.plot([p[0] for p in hasil_o.daftar_posisi], color=warna_opt, linewidth=1.2,
             label="Optical Flow")
    ax2.set_title("Trajektori — Posisi X", color="white")
    ax2.set_xlabel("Frame", color="white"); ax2.set_ylabel("X (piksel)", color="white")
    ax2.tick_params(colors="white"); ax2.legend(facecolor="#0f3460", labelcolor="white")
    ax2.grid(True, alpha=0.15)

    # 3. Trajektori Y
    ax3 = fig.add_subplot(gs[1, 0], facecolor=bg_ax)
    ax3.plot([p[1] for p in hasil_t.daftar_posisi], color=warna_tmpl, linewidth=1.2,
             label="Template")
    ax3.plot([p[1] for p in hasil_o.daftar_posisi], color=warna_opt, linewidth=1.2,
             label="Optical Flow")
    ax3.set_title("Trajektori — Posisi Y", color="white")
    ax3.set_xlabel("Frame", color="white"); ax3.set_ylabel("Y (piksel)", color="white")
    ax3.tick_params(colors="white"); ax3.legend(facecolor="#0f3460", labelcolor="white")
    ax3.grid(True, alpha=0.15)

    # 4. Tabel ringkasan
    ax4 = fig.add_subplot(gs[1, 1], facecolor=bg_ax)
    ax4.axis("off")
    data_tabel = [
        ["Metrik", "Template (SSD)", "Optical Flow (LK)"],
        ["FPS Rata-rata", f"{hasil_t.rata_fps:.1f}", f"{hasil_o.rata_fps:.1f}"],
        ["Keberhasilan", f"{hasil_t.tingkat_keberhasilan:.1f}%",
                         f"{hasil_o.tingkat_keberhasilan:.1f}%"],
        ["Total Frame",  str(nt), str(no)],
        ["Pemenang FPS", "—", "✓" if hasil_o.rata_fps > hasil_t.rata_fps else "✓"],
    ]
    tabel = ax4.table(cellText=data_tabel, loc="center", cellLoc="center")
    tabel.auto_set_font_size(False); tabel.set_fontsize(10); tabel.scale(1, 2.0)
    for j in range(3):
        tabel[0, j].set_facecolor("#e94560")
        tabel[0, j].set_text_props(color="white", fontweight="bold")
    for baris in range(1, 5):
        for col in range(3):
            tabel[baris, col].set_facecolor("#0f3460")
            tabel[baris, col].set_text_props(color="white")
    ax4.set_title("Ringkasan Performa", color="white")

    plt.savefig("output/grafik_perbandingan.png", dpi=150,
                bbox_inches="tight", facecolor="#1a1a2e")
    print("  Grafik disimpan: output/grafik_perbandingan.png")

    try:
        import matplotlib
        if matplotlib.get_backend() != 'Agg':
            plt.show()
        else:
            print("  (Mode non-GUI: grafik tidak ditampilkan, hanya disimpan)")
    except Exception:
        pass
    print("\n  >>> Buka output/grafik_perbandingan.png dan screenshot untuk laporan <<<")


# ──────────────────────────────────────────
#  PROGRAM UTAMA
# ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  PELACAKAN OBJEK — CVL Assignment 04")
    print("  Kenji Ratanaputra | 24/534421/PA/22664")
    print("=" * 60)

    roi = pilih_roi(KONFIGURASI)
    print(f"\nROI: x={roi[0]}, y={roi[1]}, lebar={roi[2]}, tinggi={roi[3]}")

    print("\n[1/3] Menjalankan Template Tracking (SSD) ...")
    h_template = jalankan_template_tracking(KONFIGURASI, roi)

    print("\n[2/3] Menjalankan Optical Flow Tracking (LK) ...")
    h_optflow = jalankan_optflow_tracking(KONFIGURASI, roi)

    print("\n[3/3] Membuat video komparasi & grafik ...")
    buat_video_komparasi(KONFIGURASI, h_template, h_optflow, roi)
    tampilkan_grafik(h_template, h_optflow)

    print("\n" + "=" * 60)
    print("  SELESAI! Output tersimpan di folder output/")
    print("=" * 60)
