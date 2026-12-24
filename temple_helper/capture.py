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
    _u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, wintypes.UINT]
    _u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _u32.GetForegroundWindow.restype = wintypes.HWND
    _u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _u32.IsWindowVisible.argtypes = [wintypes.HWND]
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


def be_gentle():
    """Понижает приоритет всей программы: игра важнее."""
    if WINDOWS:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)


def exclusive_fullscreen() -> bool:
    """Игра в настоящем Fullscreen: поверх неё ничего показать нельзя."""
    if not WINDOWS:
        return False
    state = ctypes.c_int(0)
    try:
        ctypes.WinDLL("shell32").SHQueryUserNotificationState(ctypes.byref(state))
    except (OSError, AttributeError):
        return False
    return state.value == 3


def keep_on_top(hwnd: int):
    """Поднимает окно над всеми, не забирая фокус у игры."""
    if WINDOWS:
        _u32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0200)


def describe(hwnd: int) -> str:
    """Строка для журнала: что Windows думает о нашем окне и об окне игры."""
    if not WINDOWS:
        return "не Windows"

    def info(h):
        r = wintypes.RECT()
        _u32.GetWindowRect(h, ctypes.byref(r))
        return (f"rect=({r.left},{r.top},{r.right},{r.bottom}) ex=0x{_u32.GetWindowLongW(h, -20) & 0xFFFFFFFF:08x} "
                f"visible={bool(_u32.IsWindowVisible(h))}")
    game = _u32.FindWindowW(None, WINDOW_TITLE)
    title = ctypes.create_unicode_buffer(200)
    _u32.GetWindowTextW(_u32.GetForegroundWindow(), title, 200)
    v = sys.getwindowsversion()
    return (f"Windows {v.major}.{v.minor}.{v.build}; оверлей: {info(hwnd)}; "
            f"игра: {info(game) if game else 'окно не найдено'}; сверху: {title.value!r}")


def key_down(vk: int) -> bool:
    return WINDOWS and bool(_u32.GetAsyncKeyState(vk) & 0x8000)


def _captureblt(on: bool):
    """Флаг CAPTUREBLT добавляет в снимок прозрачные окна, но от него мерцает курсор.

    Обычно он выключен; включаем на один снимок, чтобы проверить, виден ли оверлей на экране.
    """
    import importlib
    for name in ("mss.windows.gdi", "mss.windows"):  # mss 10.2+ и более ранние
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "CAPTUREBLT"):
            module.CAPTUREBLT = 0x40000000 if on else 0


class Grabber:
    """Создавать и использовать в одном потоке: так требует mss."""

    def __init__(self):
        if WINDOWS:
            _captureblt(False)
        self.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    def rect(self):
        r = game_rect()
        if r:
            return r
        m = self.sct.monitors[1] if len(self.sct.monitors) > 1 else self.sct.monitors[0]
        return m["left"], m["top"], m["width"], m["height"]

    def grab_layered(self, rect) -> np.ndarray:
        """Снимок вместе с прозрачными окнами — то, что видит человек."""
        if not WINDOWS:
            return self.grab(rect)
        _captureblt(True)
        try:
            return self.grab(rect)
        finally:
            _captureblt(False)

    def grab(self, rect) -> np.ndarray:
        left, top, w, h = rect
        shot = self.sct.grab({"left": left, "top": top, "width": w, "height": h})
        return np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)[..., :3].copy()
