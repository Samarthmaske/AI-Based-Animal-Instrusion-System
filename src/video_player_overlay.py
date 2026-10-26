import cv2
import numpy as np


def draw_player_overlay(
    frame: np.ndarray,
    current_frame: int = 0,
    total_frames: int = 0,
    fps: float = 30.0,
    is_live: bool = False,
    camera_name: str = "Surveillance Feed",
    show_center_play: bool = False,
    is_paused: bool = False,
    status_label: str = "Surveillance Active",
) -> np.ndarray:
    """Renders a YouTube-style broadcast video player overlay directly onto the frame.

    Includes:
      - Center play / pause overlay icon
      - Top status bar (live camera name, cast icon, CC badge, settings gear)
      - Bottom dark gradient bar
      - Red progress timeline bar with glowing red scrubber thumb dot
      - Time counter (e.g. 00:40 / 02:14) or LIVE indicator
      - Chapter / Zone badge pill (e.g. [ Zone A • Active ])
      - Fullscreen expand icon
    """
    if frame is None or frame.size == 0:
        return frame

    h, w = frame.shape[:2]

    # Top Gradient: Fades from 70% dark at top to 0% at y=top_bar_h
    top_bar_h = min(46, int(h * 0.15))
    if top_bar_h > 0:
        y_r = 1.0 - (np.arange(top_bar_h, dtype=np.float32) / float(top_bar_h))
        alphas = (0.70 * (y_r ** 1.2))[:, None, None]
        top_roi = frame[:top_bar_h, :].astype(np.float32)
        frame[:top_bar_h, :] = (top_roi * (1.0 - alphas) + np.array([8.0, 10.0, 14.0], dtype=np.float32) * alphas).astype(np.uint8)

    # Bottom Gradient: Fades from 0% at h - bot_bar_h to 88% dark at bottom
    bot_bar_h = min(68, int(h * 0.22))
    start_bot_y = h - bot_bar_h
    if bot_bar_h > 0:
        y_r = (np.arange(bot_bar_h, dtype=np.float32) / float(bot_bar_h)) ** 1.3
        alphas = (0.88 * y_r)[:, None, None]
        bot_roi = frame[start_bot_y:h, :].astype(np.float32)
        frame[start_bot_y:h, :] = (bot_roi * (1.0 - alphas) + np.array([6.0, 8.0, 12.0], dtype=np.float32) * alphas).astype(np.uint8)

    # --- 2. TOP BAR CONTROLS ---
    # Top-left Camera Info
    cam_text = f"CAM: {camera_name}" if len(camera_name) < 32 else f"CAM: {camera_name[:28]}..."
    cv2.putText(frame, cam_text, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 240), 1, cv2.LINE_AA)

    # Top-right: Sleek LIVE Badge
    badge_w, badge_h = 66, 22
    bx = w - badge_w - 18
    by = 12

    # Draw semi-transparent pill for top-right live badge
    sub_top = frame[by : by + badge_h, bx : bx + badge_w].copy()
    pill_overlay = np.full_like(sub_top, (18, 22, 32))
    cv2.addWeighted(pill_overlay, 0.75, sub_top, 0.25, 0, frame[by : by + badge_h, bx : bx + badge_w])
    cv2.rectangle(frame, (bx, by), (bx + badge_w, by + badge_h), (60, 72, 95), 1, cv2.LINE_AA)

    if is_paused:
        cv2.circle(frame, (bx + 11, by + 11), 4, (0, 190, 245), -1, cv2.LINE_AA)
        cv2.putText(frame, "PAUSE", (bx + 20, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 225, 240), 1, cv2.LINE_AA)
    else:
        pulse = 1 if (current_frame % 24) < 12 else 0
        glow_rad = 6 + pulse
        cv2.circle(frame, (bx + 11, by + 11), glow_rad, (40, 50, 240), 1, cv2.LINE_AA)
        cv2.circle(frame, (bx + 11, by + 11), 4, (25, 25, 235), -1, cv2.LINE_AA)
        cv2.putText(frame, "LIVE", (bx + 22, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    # --- 3. CENTER PLAY / PAUSE OVERLAY ---
    if show_center_play or is_paused:
        cx, cy = w // 2, h // 2
        r = min(36, int(min(w, h) * 0.12))

        c_roi = frame[cy - r - 4 : cy + r + 4, cx - r - 4 : cx + r + 4]
        if c_roi.shape[0] > 0 and c_roi.shape[1] > 0:
            c_mask = np.zeros(c_roi.shape[:2], dtype=np.uint8)
            cv2.circle(c_mask, (r + 4, r + 4), r, 255, -1)
            c_overlay = c_roi.copy()
            cv2.circle(c_overlay, (r + 4, r + 4), r, (12, 16, 22), -1)
            cv2.circle(c_overlay, (r + 4, r + 4), r, (220, 230, 240), 2, cv2.LINE_AA)
            frame[cy - r - 4 : cy + r + 4, cx - r - 4 : cx + r + 4] = np.where(
                c_mask[:, :, None] == 255,
                cv2.addWeighted(c_overlay, 0.75, c_roi, 0.25, 0),
                c_roi
            )

        # White play triangle
        tri_s = int(r * 0.44)
        p1 = (cx - int(tri_s * 0.5), cy - tri_s)
        p2 = (cx - int(tri_s * 0.5), cy + tri_s)
        p3 = (cx + tri_s, cy)
        cv2.fillPoly(frame, [np.array([p1, p2, p3], np.int32)], (255, 255, 255), cv2.LINE_AA)

        pause_txt = "PAUSED" if is_paused else "READY"
        t_sz = cv2.getTextSize(pause_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(frame, pause_txt, (cx - t_sz[0] // 2, cy + r + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 235, 245), 1, cv2.LINE_AA)

    # Sensor dark warning if live camera sensor is outputting completely black frames (shutter closed)
    if is_live and not is_paused and frame.mean() < 3.0:
        cx, cy = w // 2, h // 2
        warn_title = "WEBCAM SENSOR BLACK (SHUTTER CLOSED)"
        warn_sub = "Please slide open your laptop camera privacy shutter"
        t_sz = cv2.getTextSize(warn_title, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)[0]
        s_sz = cv2.getTextSize(warn_sub, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        box_w = max(t_sz[0], s_sz[0]) + 36
        box_h = 58
        by1, by2 = cy - box_h // 2, cy + box_h // 2
        bx1, bx2 = cx - box_w // 2, cx + box_w // 2
        if by1 >= 0 and by2 <= h and bx1 >= 0 and bx2 <= w:
            frame[by1:by2, bx1:bx2] = (30, 36, 48)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 180, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, warn_title, (cx - t_sz[0] // 2, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 210, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, warn_sub, (cx - s_sz[0] // 2, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 240, 255), 1, cv2.LINE_AA)

    # --- 4. BOTTOM CONTROLS ---
    ctrl_y = h - 34   # Buttons and badges vertical center

    # 1. Start / Pause Icon
    btn_x = 18
    if is_paused:
        # Play triangle ▶
        p1 = (btn_x + 1, ctrl_y - 7)
        p2 = (btn_x + 1, ctrl_y + 7)
        p3 = (btn_x + 13, ctrl_y)
        cv2.fillPoly(frame, [np.array([p1, p2, p3], np.int32)], (240, 245, 255), cv2.LINE_AA)
    else:
        # Two sleek pause bars ⏸
        cv2.rectangle(frame, (btn_x, ctrl_y - 7), (btn_x + 4, ctrl_y + 7), (240, 245, 255), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (btn_x + 8, ctrl_y - 7), (btn_x + 12, ctrl_y + 7), (240, 245, 255), -1, cv2.LINE_AA)

    # 2. Bottom LIVE Badge / Indicator
    live_x = btn_x + 28
    if is_paused:
        cv2.circle(frame, (live_x + 4, ctrl_y), 4, (0, 190, 245), -1, cv2.LINE_AA)
        cv2.putText(frame, "PAUSED", (live_x + 14, ctrl_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 220, 235), 1, cv2.LINE_AA)
        cur_x = live_x + 84
    else:
        cv2.circle(frame, (live_x + 4, ctrl_y), 5, (40, 50, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (live_x + 4, ctrl_y), 3, (25, 25, 235), -1, cv2.LINE_AA)
        cv2.putText(frame, "LIVE", (live_x + 14, ctrl_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        cur_x = live_x + 58

    # 3. Timestamp
    current_sec = int(current_frame / max(1.0, fps))
    cur_m, cur_s = divmod(current_sec, 60)
    if not is_live and total_frames > 0:
        tot_sec = int(total_frames / max(1.0, fps))
        tot_m, tot_s = divmod(tot_sec, 60)
        time_str = f"{cur_m:02d}:{cur_s:02d} / {tot_m:02d}:{tot_s:02d}"
    else:
        time_str = f"{cur_m:02d}:{cur_s:02d}"

    cv2.putText(frame, time_str, (cur_x, ctrl_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 200, 215), 1, cv2.LINE_AA)
    time_w = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]

    # 4. Status Badge Pill
    status_x = cur_x + time_w + 14
    is_threat = "HIGH" in status_label.upper() or "DETECTED" in status_label.upper()
    pill_border = (60, 60, 235) if is_threat else (60, 78, 105)
    pill_bg = (24, 16, 28) if is_threat else (16, 22, 34)
    pill_text_col = (255, 120, 120) if is_threat else (210, 225, 245)

    s_len = min(24, len(status_label))
    s_label_display = status_label[:s_len]
    s_sz = cv2.getTextSize(s_label_display, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
    pill_w = s_sz[0] + 16

    if status_x + pill_w < w - 30:
        py1, py2 = ctrl_y - 10, ctrl_y + 8
        pill_sub = frame[py1:py2, status_x : status_x + pill_w]
        if pill_sub.shape[0] > 0 and pill_sub.shape[1] > 0:
            p_fill = np.full_like(pill_sub, pill_bg)
            cv2.addWeighted(p_fill, 0.70, pill_sub, 0.30, 0, frame[py1:py2, status_x : status_x + pill_w])
            cv2.rectangle(frame, (status_x, py1), (status_x + pill_w, py2), pill_border, 1, cv2.LINE_AA)
            cv2.putText(frame, s_label_display, (status_x + 8, ctrl_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, pill_text_col, 1, cv2.LINE_AA)

    # 5. Fullscreen Bracket Icon on right
    fs_x = w - 22
    fs_y = ctrl_y
    cv2.line(frame, (fs_x - 5, fs_y - 5), (fs_x - 1, fs_y - 5), (180, 195, 210), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x - 5, fs_y - 5), (fs_x - 5, fs_y - 1), (180, 195, 210), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x + 5, fs_y + 5), (fs_x + 1, fs_y + 5), (180, 195, 210), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x + 5, fs_y + 5), (fs_x + 5, fs_y + 1), (180, 195, 210), 1, cv2.LINE_AA)

    # --- 5. TIMELINE SCRUBBER TRACK (y = h - 14) ---
    track_y = h - 14
    track_start_x = 18
    track_end_x = w - 18
    track_w = track_end_x - track_start_x

    if total_frames > 0 and not is_live:
        prog = max(0.0, min(1.0, current_frame / max(1, total_frames)))
    else:
        prog = 1.0 if not is_live else min(1.0, (current_frame % 300) / 300.0)

    # Background gray track (2px)
    cv2.line(frame, (track_start_x, track_y), (track_end_x, track_y), (60, 68, 80), 2, cv2.LINE_AA)

    # Red progress line (2px)
    fill_w = int(track_w * prog)
    if fill_w > 0:
        cv2.line(frame, (track_start_x, track_y), (track_start_x + fill_w, track_y), (25, 25, 235), 2, cv2.LINE_AA)

    # Scrubber thumb circle
    thumb_x = track_start_x + fill_w
    cv2.circle(frame, (thumb_x, track_y), 4, (25, 25, 235), -1, cv2.LINE_AA)
    cv2.circle(frame, (thumb_x, track_y), 5, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def generate_standby_frame(
    width: int = 640,
    height: int = 360,
    camera_name: str = "Surveillance Camera",
    source_type_label: str = "Ready to Stream",
) -> np.ndarray:
    """Generates an aesthetic standby player frame with the YouTube video player overlay and center play button."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        factor = 1.0 - 0.4 * (abs(y - height // 2) / (height // 2))
        frame[y, :] = (int(18 * factor), int(22 * factor), int(30 * factor))

    # Grid / CCTV subtle lines
    for gx in range(0, width, 80):
        cv2.line(frame, (gx, 0), (gx, height), (26, 32, 44), 1)
    for gy in range(0, height, 60):
        cv2.line(frame, (0, gy), (width, gy), (26, 32, 44), 1)

    # Standby hint text below center play button
    msg = f"[ {source_type_label.upper()} - CLICK START TO BEGIN ]"
    msg_size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
    cv2.putText(
        frame,
        msg,
        ((width - msg_size[0]) // 2, height // 2 + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (130, 150, 180),
        1,
        cv2.LINE_AA,
    )

    frame = draw_player_overlay(
        frame,
        current_frame=0,
        total_frames=100,
        fps=30.0,
        is_live=False,
        camera_name=camera_name,
        show_center_play=True,
        is_paused=True,
        status_label="System Standby",
    )
    return frame

