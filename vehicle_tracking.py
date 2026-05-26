"""
CVL Assignment 04 — Vehicle Tracking
=====================================
Template-Based Tracking (SSD) vs Optical Flow (Lucas-Kanade)
Whitebox Implementation — core algorithms from scratch (NumPy only)
"""

import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
import os

from core_tracking import (
    TrackingResult, compute_ssd, compute_iou, lucas_kanade_flow
)

# ============================================================
# KONFIGURASI
# ============================================================
VIDEO_PATH = "dataset/video.mp4"       # Ganti sesuai nama file video
INITIAL_ROI = (300, 200, 80, 60)       # Default ROI (x, y, w, h)
INTERACTIVE_ROI = True                  # True = pilih ROI manual
MAX_FRAMES = 200

OUTPUT_TEMPLATE = "output/output_template.mp4"
OUTPUT_OPTFLOW = "output/output_optflow.mp4"
OUTPUT_COMPARISON = "output/output_comparison.mp4"
REPORT_PATH = "output/tracking_report.png"

# Pastikan folder output ada
os.makedirs("output", exist_ok=True)


# ============================================================
# ROI SELECTION
# ============================================================
def select_roi(video_path, interactive, default_roi):
    """Pilih Region of Interest pada frame pertama."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError(f"Tidak bisa membaca video: {video_path}")

    if interactive:
        print("Klik-drag untuk pilih area objek, lalu tekan ENTER")
        roi = cv2.selectROI("Pilih Objek (ENTER = konfirmasi)", frame)
        cv2.destroyAllWindows()
        if roi == (0, 0, 0, 0):
            print("ROI tidak dipilih, menggunakan default.")
            return default_roi
        return roi
    else:
        return default_roi


# ============================================================
# TEMPLATE-BASED TRACKING (menggunakan SSD whitebox)
# ============================================================
def run_template_tracking(video_path, initial_roi, max_frames=None,
                          output_path=None):
    """
    Template Matching: geser potongan gambar (template) ke area pencarian,
    cari posisi dengan SSD terkecil → posisi objek berikutnya.

    Whitebox: menggunakan compute_ssd() manual, BUKAN cv2.matchTemplate().
    """
    result = TrackingResult(method_name='Template Matching (SSD)')
    cap = cv2.VideoCapture(video_path)

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (W, H))

    ret, first_frame = cap.read()
    x, y, w, h = initial_roi
    gray_first = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    template = gray_first[y:y+h, x:x+w].copy().astype(np.float64)
    current_box = initial_roi
    frame_count = 0

    # Search margin: area pencarian lokal di sekitar posisi terakhir
    margin = 50

    while True:
        ret, frame = cap.read()
        if not ret or (max_frames and frame_count >= max_frames):
            break

        t0 = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cx, cy = current_box[0], current_box[1]
        # Batasi area pencarian (local search window)
        sx1 = max(0, cx - margin)
        sy1 = max(0, cy - margin)
        sx2 = min(W, cx + w + margin)
        sy2 = min(H, cy + h + margin)
        search = gray[sy1:sy2, sx1:sx2].astype(np.float64)

        success = False
        matched_box = current_box

        if search.shape[0] > template.shape[0] and search.shape[1] > template.shape[1]:
            # WHITEBOX: SSD manual
            ssd_map = compute_ssd(template, search)
            min_val = np.min(ssd_map)
            min_loc = np.unravel_index(np.argmin(ssd_map), ssd_map.shape)

            # Threshold: jika SSD terlalu besar → target hilang
            ssd_threshold = template.shape[0] * template.shape[1] * 2500
            if min_val < ssd_threshold:
                new_y = sy1 + min_loc[0]
                new_x = sx1 + min_loc[1]
                matched_box = (new_x, new_y, w, h)
                current_box = matched_box
                success = True

                # Update template setiap 10 frame
                if frame_count % 10 == 0:
                    ny1 = max(0, new_y)
                    ny2 = min(H, new_y + h)
                    nx1 = max(0, new_x)
                    nx2 = min(W, new_x + w)
                    new_tmpl = gray[ny1:ny2, nx1:nx2].astype(np.float64)
                    if new_tmpl.shape == template.shape:
                        template = 0.8 * template + 0.2 * new_tmpl

        fps = 1.0 / (time.time() - t0 or 1e-9)
        pos = (matched_box[0] + w // 2, matched_box[1] + h // 2)
        result.add(pos, matched_box, fps, success)

        # Visualisasi
        out_frame = frame.copy()
        bx, by, bw, bh = [int(v) for v in matched_box]
        color = (0, 220, 0) if success else (0, 0, 220)
        cv2.rectangle(out_frame, (bx, by), (bx + bw, by + bh), color, 2)
        label = f'Template SSD | {fps:.0f} FPS'
        cv2.putText(out_frame, label, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(out_frame, f'Frame: {frame_count} | Success: {result.success_rate:.0f}%',
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if writer:
            writer.write(out_frame)

        frame_count += 1
        if frame_count % 50 == 0:
            print(f'   [Template] Frame {frame_count}/{max_frames} | '
                  f'avg FPS: {result.avg_fps:.1f} | '
                  f'success: {result.success_rate:.0f}%')

    cap.release()
    if writer:
        writer.release()
        print(f'   Video disimpan: {output_path}')

    print(f'Template selesai | {frame_count} frame | '
          f'avg FPS: {result.avg_fps:.1f} | success: {result.success_rate:.1f}%')
    return result


# ============================================================
# OPTICAL FLOW TRACKING (menggunakan Lucas-Kanade whitebox)
# ============================================================
def run_optical_flow_tracking(video_path, initial_roi, max_frames=None,
                              output_path=None):
    """
    Lucas-Kanade Optical Flow dengan anti-drift protection.

    Whitebox: menggunakan lucas_kanade_flow() manual, BUKAN cv2.calcOpticalFlowPyrLK().
    Deteksi fitur: cv2.goodFeaturesToTrack() (diizinkan per instruksi).
    """
    result = TrackingResult(method_name='Optical Flow (Lucas-Kanade)')
    cap = cv2.VideoCapture(video_path)

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (W, H))

    ret, first_frame = cap.read()
    x, y, w, h = initial_roi

    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

    # Deteksi titik fitur di dalam ROI (cv2.goodFeaturesToTrack — diizinkan)
    feature_params = dict(maxCorners=50, qualityLevel=0.1,
                          minDistance=5, blockSize=7)
    mask = np.zeros_like(prev_gray)
    mask[y:y+h, x:x+w] = 255
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask, **feature_params)

    current_box = initial_roi
    last_valid_box = initial_roi
    frame_count = 0
    trail = []
    MAX_SHIFT = 40

    while True:
        ret, frame = cap.read()
        if not ret or (max_frames and frame_count >= max_frames):
            break

        t0 = time.time()
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out_frame = frame.copy()
        success = False
        matched_box = current_box

        if prev_pts is not None and len(prev_pts) > 0:
            # WHITEBOX: Lucas-Kanade manual
            next_pts, status = lucas_kanade_flow(
                prev_gray, curr_gray, prev_pts, win_size=5
            )

            if next_pts is not None:
                good_prev = prev_pts[status.flatten() == 1]
                good_next = next_pts[status.flatten() == 1]

                if len(good_next) > 3:
                    # Hitung median displacement
                    dx = np.median(good_next[:, 0, 0] - good_prev[:, 0, 0])
                    dy = np.median(good_next[:, 0, 1] - good_prev[:, 0, 1])
                    shift = np.sqrt(dx**2 + dy**2)

                    bx = int(np.clip(current_box[0] + dx, 0, W - w))
                    by = int(np.clip(current_box[1] + dy, 0, H - h))
                    candidate_box = (bx, by, w, h)

                    overlap = compute_iou(current_box, candidate_box)

                    if overlap > 0.3 and shift < MAX_SHIFT:
                        matched_box = candidate_box
                        current_box = matched_box
                        last_valid_box = current_box
                        prev_pts = good_next.reshape(-1, 1, 2)
                        success = True
                    else:
                        current_box = last_valid_box
                        matched_box = last_valid_box
                        prev_pts = None
                else:
                    prev_pts = None
            else:
                prev_pts = None

        # Re-detect features jika perlu
        if frame_count % 30 == 0 or prev_pts is None or \
                (prev_pts is not None and len(prev_pts) < 5):
            ref_mask = np.zeros_like(curr_gray)
            bx2, by2 = current_box[0], current_box[1]
            ref_mask[max(0, by2):min(H, by2+h),
                     max(0, bx2):min(W, bx2+w)] = 255
            new_pts = cv2.goodFeaturesToTrack(curr_gray, mask=ref_mask,
                                              **feature_params)
            if new_pts is not None:
                prev_pts = new_pts

        prev_gray = curr_gray.copy()

        # Visualisasi
        mbx, mby, mbw, mbh = [int(v) for v in matched_box]

        if prev_pts is not None and success:
            for pt in prev_pts:
                px_d, py_d = int(pt[0][0]), int(pt[0][1])
                cv2.circle(out_frame, (px_d, py_d), 3, (0, 200, 255), -1)

        center = (mbx + w // 2, mby + h // 2)
        trail.append(center)
        if len(trail) > 40:
            trail.pop(0)
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            cv2.line(out_frame, trail[i-1], trail[i],
                     (int(255*alpha), int(100*alpha), 0), 2)

        color = (0, 200, 255) if success else (0, 0, 220)
        cv2.rectangle(out_frame, (mbx, mby), (mbx+mbw, mby+mbh), color, 2)

        fps = 1.0 / (time.time() - t0 or 1e-9)
        label = f'Optical Flow LK | {fps:.0f} FPS'
        cv2.putText(out_frame, label, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(out_frame, f'Frame: {frame_count} | Success: {result.success_rate:.0f}%',
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if not success:
            cv2.putText(out_frame, 'DRIFT/LOST',
                        (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

        pos = (matched_box[0] + w // 2, matched_box[1] + h // 2)
        result.add(pos, matched_box, fps, success)

        if writer:
            writer.write(out_frame)

        frame_count += 1
        if frame_count % 50 == 0:
            print(f'   [OptFlow] Frame {frame_count}/{max_frames} | '
                  f'avg FPS: {result.avg_fps:.1f} | '
                  f'success: {result.success_rate:.0f}%')

    cap.release()
    if writer:
        writer.release()
        print(f'   Video disimpan: {output_path}')

    print(f'Optical Flow selesai | {frame_count} frame | '
          f'avg FPS: {result.avg_fps:.1f} | success: {result.success_rate:.1f}%')
    return result


# ============================================================
# SIDE-BY-SIDE COMPARISON VIDEO
# ============================================================
def export_side_by_side(video_path, template_res, optical_res,
                        initial_roi, output_path, max_frames=None):
    """Buat video perbandingan: Template (kiri) vs Optical Flow (kanan)."""
    cap = cv2.VideoCapture(video_path)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps_video, (W * 2, H))

    x, y, w, h = initial_roi
    n = min(len(template_res.boxes), len(optical_res.boxes),
            max_frames or 999999)
    # Skip first frame (used for init)
    ret, _ = cap.read()
    frame_count = 0

    while frame_count < n:
        ret, frame = cap.read()
        if not ret:
            break

        left = frame.copy()
        right = frame.copy()

        # Template result (kiri)
        tb = template_res.boxes[frame_count]
        ts = template_res.success_flags[frame_count]
        bx, by, bw, bh = [int(v) for v in tb]
        tc = (0, 220, 0) if ts else (0, 0, 220)
        cv2.rectangle(left, (bx, by), (bx+bw, by+bh), tc, 2)
        cv2.putText(left, f'TEMPLATE SSD | {template_res.fps_values[frame_count]:.0f} FPS',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)

        # Optical Flow result (kanan)
        ob = optical_res.boxes[frame_count]
        os_flag = optical_res.success_flags[frame_count]
        bx, by, bw, bh = [int(v) for v in ob]
        oc = (0, 165, 255) if os_flag else (0, 0, 220)
        cv2.rectangle(right, (bx, by), (bx+bw, by+bh), oc, 2)
        cv2.putText(right, f'OPTICAL FLOW LK | {optical_res.fps_values[frame_count]:.0f} FPS',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.line(left, (W-2, 0), (W-2, H), (255, 255, 255), 2)

        combined = np.hstack([left, right])
        cv2.putText(combined, f'Frame {frame_count}',
                    (W - 50, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        writer.write(combined)
        frame_count += 1

    cap.release()
    writer.release()
    print(f'Video perbandingan disimpan: {output_path}')


# ============================================================
# REPORT GENERATION
# ============================================================
def generate_report(template_res, optical_res, output_path):
    """Generate tracking comparison report as PNG."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Tracking Comparison Report\nTemplate Matching (SSD) vs Optical Flow (Lucas-Kanade)',
                 fontsize=14, fontweight='bold')

    n_t = len(template_res.fps_values)
    n_o = len(optical_res.fps_values)

    # 1. FPS Comparison
    ax = axes[0, 0]
    ax.plot(range(n_t), template_res.fps_values, 'g-', alpha=0.7, label='Template')
    ax.plot(range(n_o), optical_res.fps_values, 'b-', alpha=0.7, label='Optical Flow')
    ax.set_title('FPS per Frame')
    ax.set_xlabel('Frame')
    ax.set_ylabel('FPS')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Trajectory X
    ax = axes[0, 1]
    tx = [p[0] for p in template_res.positions]
    ox = [p[0] for p in optical_res.positions]
    ax.plot(range(n_t), tx, 'g-', label='Template X')
    ax.plot(range(n_o), ox, 'b-', label='OptFlow X')
    ax.set_title('Trajectory (X position)')
    ax.set_xlabel('Frame')
    ax.set_ylabel('X (pixel)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Trajectory Y
    ax = axes[1, 0]
    ty = [p[1] for p in template_res.positions]
    oy = [p[1] for p in optical_res.positions]
    ax.plot(range(n_t), ty, 'g-', label='Template Y')
    ax.plot(range(n_o), oy, 'b-', label='OptFlow Y')
    ax.set_title('Trajectory (Y position)')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Y (pixel)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Summary Table
    ax = axes[1, 1]
    ax.axis('off')
    table_data = [
        ['Metric', 'Template (SSD)', 'Optical Flow (LK)'],
        ['Avg FPS', f'{template_res.avg_fps:.1f}', f'{optical_res.avg_fps:.1f}'],
        ['Success Rate', f'{template_res.success_rate:.1f}%', f'{optical_res.success_rate:.1f}%'],
        ['Total Frames', str(n_t), str(n_o)],
    ]
    table = ax.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for i in range(4):
        table[0, i if i < 3 else 2].set_facecolor('#2c3e50')
        table[0, i if i < 3 else 2].set_text_props(color='white', fontweight='bold')
    ax.set_title('Performance Summary')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Report disimpan: {output_path}')


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("CVL Assignment 04 — Vehicle Tracking")
    print("Template Matching (SSD) vs Optical Flow (Lucas-Kanade)")
    print("=" * 60)

    # 1. Pilih ROI
    print(f"\nVideo: {VIDEO_PATH}")
    roi = select_roi(VIDEO_PATH, INTERACTIVE_ROI, INITIAL_ROI)
    print(f"ROI: x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}")

    # 2. Jalankan Template Tracking
    print(f"\n--- Template Tracking (SSD) ---")
    template_result = run_template_tracking(
        VIDEO_PATH, roi, max_frames=MAX_FRAMES, output_path=OUTPUT_TEMPLATE
    )

    # 3. Jalankan Optical Flow Tracking
    print(f"\n--- Optical Flow Tracking (Lucas-Kanade) ---")
    optical_result = run_optical_flow_tracking(
        VIDEO_PATH, roi, max_frames=MAX_FRAMES, output_path=OUTPUT_OPTFLOW
    )

    # 4. Side-by-side comparison video
    print(f"\n--- Generating Comparison Video ---")
    export_side_by_side(
        VIDEO_PATH, template_result, optical_result,
        roi, OUTPUT_COMPARISON, max_frames=MAX_FRAMES
    )

    # 5. Generate report
    print(f"\n--- Generating Report ---")
    generate_report(template_result, optical_result, REPORT_PATH)

    print(f"\n{'=' * 60}")
    print("SELESAI!")
    print(f"{'=' * 60}")
