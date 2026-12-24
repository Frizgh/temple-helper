"""Собирает dist/temple_helper_portable.zip: Python и библиотеки внутри, ставить ничего не нужно.

Запускать на любой ОС: python tools/build_portable.py <рабочая папка>. Нужны pip и pefile.
"""
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = "3.12.10"
PY_URL = f"https://www.python.org/ftp/python/{PY}/python-{PY}-embed-amd64.zip"

# Из PySide6 нужны только окна и рисование; остальное (QML, дизайнер, сеть) — балласт.
QT_KEEP = {"__init__.py", "_config.py", "_git_pyside_version.py", "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd",
           "Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "pyside6.abi3.dll", "qt.conf"}
QT_PLUGINS = {"platforms/qwindows.dll", "platforms/qoffscreen.dll", "styles/qmodernwindowsstyle.dll"}
RUN = r"""@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "python\python.exe" goto unpacked
"python\python.exe" -X utf8 -u -B -m temple_helper %*
if errorlevel 1 pause
exit /b

:unpacked
echo Please extract the whole zip archive to a folder first, then start run.bat from there.
pause
exit /b 1
"""


def wanted(name: str) -> bool:
    if name.startswith("PySide6/"):
        rest = name[len("PySide6/"):]
        return (rest in QT_KEEP or rest.lower().startswith(("msvcp140", "vcruntime140", "concrt140"))
                or (rest.startswith("plugins/") and rest[len("plugins/"):] in QT_PLUGINS))
    if "/tests/" in name or name.endswith((".pyi", ".lib", ".h")) or "opencv_videoio_ffmpeg" in name:
        return False
    return True


def missing_dlls(folder: Path) -> dict:
    """Каких DLL не хватает: ни в сборке, ни среди системных."""
    import pefile
    files = [p for p in folder.rglob("*") if p.suffix.lower() in (".dll", ".pyd", ".exe")]
    have = {p.name.lower() for p in files}
    bad = {}
    for p in files:
        pe = pefile.PE(str(p), fast_load=True)
        pe.parse_data_directories([1, 13])
        for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
            for e in getattr(pe, attr, []):
                dll = e.dll.decode().lower()
                if dll not in have and not dll.startswith(("api-ms-", "ext-ms-")):
                    bad.setdefault(dll, set()).add(p.name)
        pe.close()
    return bad


def main(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    embed = work / f"python-{PY}-embed.zip"
    if not embed.exists():
        urllib.request.urlretrieve(PY_URL, embed)
    wheels = work / "wheels"
    shutil.rmtree(wheels, ignore_errors=True)  # иначе в сборку попадут библиотеки прошлых версий
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-r", str(ROOT / "tools/requirements-portable.txt"),
                    "--no-deps", "--only-binary=:all:", "--platform", "win_amd64", "--python-version", PY[:4],
                    "-d", str(wheels)], check=True)
    out = work / "temple_helper"
    shutil.rmtree(out, ignore_errors=True)
    py = out / "python"
    site = py / "Lib/site-packages"
    zipfile.ZipFile(embed).extractall(py)
    for whl in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(whl) as z:
            z.extractall(site, [n for n in z.namelist() if not n.endswith("/") and wanted(n)])
    # ._pth задаёт пути поиска: стандартная библиотека, пакеты и папка программы
    (py / f"python{PY[:4].replace('.', '')}._pth").write_text(
        f"python{PY[:4].replace('.', '')}.zip\n.\nLib\\site-packages\n..\n", encoding="ascii")
    shutil.copytree(ROOT / "temple_helper", out / "temple_helper", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "README.md", out)
    (out / "run.bat").write_text(RUN, encoding="ascii", newline="\r\n")

    for dll, users in sorted(missing_dlls(out).items()):
        print(f"снаружи: {dll:28} <- {', '.join(sorted(users)[:3])}")
    target = ROOT / "dist/temple_helper_portable.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work))
    print(f"{target}: {target.stat().st_size / 1e6:.0f} МБ")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
