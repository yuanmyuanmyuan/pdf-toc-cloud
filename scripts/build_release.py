"""Cross-platform PyInstaller release bundler for PDF TOC Cloud."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
APP_NAME = "PDF-TOC-Cloud"


def _platform_tag() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if sys_name == "windows":
        return f"Windows-{arch}"
    if sys_name == "darwin":
        return f"macOS-{arch}"
    return f"Linux-{arch}"


def _assert_no_secrets(bundle_root: Path) -> None:
    for p in bundle_root.rglob("*"):
        name = p.name.lower()
        if name == "llm.json" or name == "llm_data":
            raise RuntimeError(f"安全拦截：打包产物中意外包含敏感配置路径 {p}")


def build_release(*, onefile: bool = False, console: bool = False) -> Path:
    web_static = ROOT / "pdf_toc_cloud" / "frontend" / "web_static"
    default_cfg = ROOT / "pdf_toc_cloud" / "core" / "default_llm.jsonc"
    entry = ROOT / "pdf_toc_cloud" / "__main__.py"
    sep = os.pathsep

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        APP_NAME,
        "--onefile" if onefile else "--onedir",
        "--add-data",
        f"{web_static}{sep}pdf_toc_cloud/frontend/web_static",
        "--add-data",
        f"{default_cfg}{sep}pdf_toc_cloud/core",
    ]
    if not console:
        cmd.append("--noconsole")
    if platform.system().lower() == "darwin" and not onefile:
        cmd.append("--windowed")
    cmd.append(str(entry))

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    tag = _platform_tag()
    if onefile:
        exe_name = f"{APP_NAME}.exe" if os.name == "nt" else APP_NAME
        target = DIST_DIR / exe_name
        if not target.exists():
            raise FileNotFoundError(f"未找到打包产物: {target}")
        archive = DIST_DIR / f"{APP_NAME}-{tag}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(target, target.name)
            zf.write(default_cfg, "llm.example.jsonc")
        print("Built:", archive, flush=True)
        return archive

    bundle_dir = DIST_DIR / (f"{APP_NAME}.app" if platform.system().lower() == "darwin" else APP_NAME)
    if not bundle_dir.exists():
        bundle_dir = DIST_DIR / APP_NAME
    if not bundle_dir.exists():
        raise FileNotFoundError(f"未找到打包目录: {bundle_dir}")

    _assert_no_secrets(bundle_dir)
    if bundle_dir.is_dir() and not bundle_dir.name.endswith(".app"):
        shutil.copy2(default_cfg, bundle_dir / "llm.example.jsonc")

    if platform.system().lower() == "linux":
        archive = DIST_DIR / f"{APP_NAME}-{tag}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(bundle_dir, arcname=bundle_dir.name)
    else:
        archive = DIST_DIR / f"{APP_NAME}-{tag}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in bundle_dir.rglob("*"):
                if item.is_file():
                    zf.write(item, item.relative_to(bundle_dir.parent))
    print("Built:", archive, flush=True)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PDF TOC Cloud standalone release archive via PyInstaller")
    parser.add_argument("--onefile", action="store_true", help="Build single-file executable instead of onedir folder")
    parser.add_argument("--console", action="store_true", help="Keep console window visible (for debugging)")
    args = parser.parse_args()
    build_release(onefile=args.onefile, console=args.console)


if __name__ == "__main__":
    main()
