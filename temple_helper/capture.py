"""Захват экрана и мелочи Windows. В процесс игры ничего не внедряется, ввод не эмулируется."""
from __future__ import annotations

import sys

import mss
import numpy as np

WINDOWS = sys.platform == "win32"
WINDOW_TITLE = "Path of Exile 2"

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    _u32.FindWindowW.restype = wintypes.HWND
    _u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _u32.IsIconic.argtypes = [wintypes.HWND]
    _u32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _u32.GetAsyncKeyState.restype = ctypes.c_short


def game_rect():
    """(left, top, width, height) окна игры; None — окно не найдено или свёрнуто."""
    if not WINDOWS:
        return None
    hwnd = _u32.FindWindowW(None, WINDOW_TITLE)
    if not hwnd or _u32.IsIconic(hwnd):
        return None
    r, p = wintypes.RECT(), wintypes.POINT(0, 0)
    if not _u32.GetClientRect(hwnd, ctypes.byref(r)) or not _u32.ClientToScreen(hwnd, ctypes.byref(p)):
        return None
    if r.right < 640 or r.bottom < 480:
        return None
    return p.x, p.y, r.right, r.bottom


def hide_from_capture(hwnd: int, on: bool = True) -> bool:
    """Просит Windows не показывать наше окно в снимках экрана.

    До Windows 10 2004 тот же флаг делает окно чёрным вместо невидимого, поэтому там его не ставим.
    """
    if not WINDOWS or sys.getwindowsversion().build < 19041:
        return False
    return bool(_u32.SetWindowDisplayAffinity(hwnd, 0x11 if on else 0))


def key_down(vk: int) -> bool:
    return WINDOWS and bool(_u32.GetAsyncKeyState(vk) & 0x8000)


def _no_captureblt():
    """Флаг CAPTUREBLT заставляет курсор мерцать при каждом снимке и добавляет в кадр прозрачные окна."""
    import importlib
    for name in ("mss.windows.gdi", "mss.windows"):  # mss 10.2+ и более ранние
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "CAPTUREBLT"):
            module.CAPTUREBLT = 0


class Grabber:
    """Создавать и использовать в одном потоке: так требует mss."""

    def __init__(self):
        if WINDOWS:
            _no_captureblt()
        self.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    def rect(self):
        r = game_rect()
        if r:
            return r
        m = self.sct.monitors[1] if len(self.sct.monitors) > 1 else self.sct.monitors[0]
        return m["left"], m["top"], m["width"], m["height"]

    def grab(self, rect) -> np.ndarray:
        left, top, w, h = rect
        shot = self.sct.grab({"left": left, "top": top, "width": w, "height": h})
        return np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)[..., :3].copy()
