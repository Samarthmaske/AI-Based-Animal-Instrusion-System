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
    # Use copy for overlay blending
    overlay = frame.copy()

    # 1. Top dark gradient bar (42px high)
    top_bar_h = min(42, int(h * 0.12))
    top_roi = overlay[:top_bar_h, :]
    cv2.rectangle(top_roi, (0, 0), (w, top_bar_h), (12, 16, 22), -1)
    cv2.addWeighted(top_roi, 0.70, frame[:top_bar_h, :], 0.30, 0, frame[:top_bar_h, :])

    # 2. Bottom dark gradient bar (60px high)
    bot_bar_h = min(60, int(h * 0.18))
    bot_roi = overlay[h - bot_bar_h : h, :]
    cv2.rectangle(bot_roi, (0, 0), (w, bot_bar_h), (10, 12, 18), -1)
    cv2.addWeighted(bot_roi, 0.80, frame[h - bot_bar_h : h, :], 0.20, 0, frame[h - bot_bar_h : h, :])

    # --- TOP CONTROLS ---
    # Top-left: Camera Name & Mode pill
    cam_text = f"CAM: {camera_name}" if len(camera_name) < 32 else f"CAM: {camera_name[:28]}..."
    cv2.putText(frame, cam_text, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)

    # Top-right icons: Cast icon, CC, Gear
    # Settings Gear icon
    cv2.circle(frame, (w - 24, 22), 6, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.circle(frame, (w - 24, 22), 2, (220, 220, 220), -1, cv2.LINE_AA)
    # CC box
    cv2.rectangle(frame, (w - 58, 14), (w - 38, 30), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "CC", (w - 55, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA)
    # Cast icon box
    cv2.rectangle(frame, (w - 88, 14), (w - 68, 30), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (w - 85, 27), (w - 81, 27), (220, 220, 220), 1, cv2.LINE_AA)

    # --- CENTER PLAY / PAUSE BUTTON ---
    if show_center_play or is_paused:
        cx, cy = w // 2, h // 2
        r = min(40, int(min(w, h) * 0.12))
        circle_overlay = frame.copy()
        cv2.circle(circle_overlay, (cx, cy), r, (15, 15, 20), -1)
        cv2.circle(circle_overlay, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.addWeighted(circle_overlay, 0.65, frame, 0.35, 0, frame)

        # White Play Triangle
        tri_size = int(r * 0.45)
        pt1 = (cx - int(tri_size * 0.6), cy - tri_size)
        pt2 = (cx - int(tri_size * 0.6), cy + tri_size)
        pt3 = (cx + tri_size, cy)
        triangle_cnt = np.array([pt1, pt2, pt3], np.int32)
        cv2.fillPoly(frame, [triangle_cnt], (255, 255, 255), cv2.LINE_AA)

    # --- BOTTOM CONTROLS ---
    bar_y = h - 20
    bar_start_x = 16
    bar_end_x = w - 16
    total_bar_w = bar_end_x - bar_start_x

    if total_frames > 0 and not is_live:
        progress = max(0.0, min(1.0, current_frame / max(1, total_frames)))
    else:
        progress = 1.0

    current_sec = int(current_frame / max(1.0, fps))
    cur_m, cur_s = divmod(current_sec, 60)

    # 1. Timeline Scrubber Track (Gray background track)
    cv2.line(frame, (bar_start_x, bar_y), (bar_end_x, bar_y), (75, 80, 88), 3, cv2.LINE_AA)

    # 2. Red Progress Fill
    progress_w = int(total_bar_w * progress)
    fill_end_x = bar_start_x + progress_w
    if progress_w > 0:
        cv2.line(frame, (bar_start_x, bar_y), (fill_end_x, bar_y), (35, 35, 240), 3, cv2.LINE_AA)

    # 3. Bright Red Scrubber Thumb / Circle
    scrubber_x = fill_end_x
    cv2.circle(frame, (scrubber_x, bar_y), 6, (35, 35, 240), -1, cv2.LINE_AA)
    cv2.circle(frame, (scrubber_x, bar_y), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # 4. Bottom Information: Left side
    text_y = h - 35
    if is_live:
        # Red pulsing Live Dot + LIVE text
        cv2.circle(frame, (22, text_y - 4), 5, (30, 30, 235), -1, cv2.LINE_AA)
        cv2.circle(frame, (22, text_y - 4), 7, (80, 80, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "LIVE", (34, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)

        # Chapter / Zone Badge: e.g. [ Zone A • Active Feed ]
        cv2.rectangle(frame, (85, text_y - 14), (230, text_y + 4), (32, 42, 60), -1)
        cv2.rectangle(frame, (85, text_y - 14), (230, text_y + 4), (65, 85, 120), 1)
        cv2.putText(frame, status_label, (92, text_y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        tot_sec = int(total_frames / max(1.0, fps))
        tot_m, tot_s = divmod(tot_sec, 60)
        time_str = f"{cur_m:02d}:{cur_s:02d} / {tot_m:02d}:{tot_s:02d}"
        cv2.putText(frame, time_str, (16, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        time_w = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]

        # Chapter / Zone pill badge next to timestamp
        badge_x = 24 + time_w
        badge_w = 145
        cv2.rectangle(frame, (badge_x, text_y - 14), (badge_x + badge_w, text_y + 4), (32, 42, 60), -1)
        cv2.rectangle(frame, (badge_x, text_y - 14), (badge_x + badge_w, text_y + 4), (65, 85, 120), 1)
        cv2.putText(frame, status_label, (badge_x + 8, text_y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    # 5. Bottom Right: Fullscreen bracket icon
    fs_x = w - 24
    fs_y = text_y - 4
    cv2.line(frame, (fs_x - 7, fs_y - 6), (fs_x - 3, fs_y - 6), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x - 7, fs_y - 6), (fs_x - 7, fs_y - 2), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x + 7, fs_y + 6), (fs_x + 3, fs_y + 6), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x + 7, fs_y + 6), (fs_x + 7, fs_y + 2), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x - 5, fs_y - 4), (fs_x - 1, fs_y), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(frame, (fs_x + 5, fs_y + 4), (fs_x + 1, fs_y), (220, 220, 220), 1, cv2.LINE_AA)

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

