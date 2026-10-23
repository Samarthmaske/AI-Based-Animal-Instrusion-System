import numpy as np
import pytest
from src.video_player_overlay import draw_player_overlay, generate_standby_frame


def test_draw_player_overlay_recorded_mode():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out = draw_player_overlay(
        frame=frame,
        current_frame=40,
        total_frames=120,
        fps=30.0,
        is_live=False,
        camera_name="Sector 1",
        show_center_play=True,
        is_paused=False,
        status_label="Zone Active",
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == (360, 640, 3)
    # Ensure overlay actually modified pixel values from pure black
    assert np.any(out > 0)


def test_draw_player_overlay_live_mode():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_player_overlay(
        frame=frame,
        current_frame=15,
        total_frames=0,
        fps=30.0,
        is_live=True,
        camera_name="IP Webcam",
        show_center_play=False,
        is_paused=False,
        status_label="PULSING LIVE",
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == (480, 640, 3)
    assert np.any(out > 0)


def test_draw_player_overlay_empty_frame():
    assert draw_player_overlay(None) is None
    empty = np.array([])
    assert draw_player_overlay(empty).size == 0


def test_generate_standby_frame():
    standby = generate_standby_frame(width=640, height=360, camera_name="Front Gate")
    assert isinstance(standby, np.ndarray)
    assert standby.shape == (360, 640, 3)
    assert np.any(standby > 0)


def test_draw_player_overlay_paused_mode():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_player_overlay(
        frame=frame,
        current_frame=25,
        total_frames=100,
        fps=30.0,
        is_live=False,
        camera_name="Sector 2",
        show_center_play=True,
        is_paused=True,
        status_label="SURVEILLANCE PAUSED",
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == (480, 640, 3)
    # Ensure overlay rendered non-zero pixels
    assert np.any(out > 0)


def test_draw_player_overlay_live_icon_and_timeline():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Frame in playing live mode
    out_live = draw_player_overlay(
        frame=frame.copy(),
        current_frame=90,
        total_frames=0,
        fps=30.0,
        is_live=True,
        camera_name="Thermal Cam",
        show_center_play=False,
        is_paused=False,
        status_label="Surveillance Active",
    )
    assert isinstance(out_live, np.ndarray)
    assert np.any(out_live > 0)
    # Check bottom timeline area (around y=468, x=14 to 626) has non-zero pixels
    assert np.any(out_live[465:472, :] > 0)

