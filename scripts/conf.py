"""
conf.py
-------
Automated environment setup and dependency installer for AutoDock Vina validation,
physics-based rescoring, Machine Learning, and Deep Learning.
Compatible with local environments (Windows, Linux, macOS) and Google Colab.
"""

import os
import sys
import json
import stat
import shutil
import platform
import subprocess
import urllib.request
from pathlib import Path


DEPENDENCIES = {
    "docking_and_structure": [
        "meeko>=0.5.0",
        "gemmi>=0.6.5",
        "rdkit>=2023.9.1",
        "biopython>=1.83",
        "scipy>=1.11.0",
        "requests>=2.31.0",
    ],
    "data_and_visualization": [
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "matplotlib>=3.8.0",
        "pillow>=10.0.0",
        "tqdm>=4.66.0",
        "py3Dmol>=2.1.0",
        "ipywidgets>=8.1.0",
    ],
    "machine_learning": [
        "scikit-learn>=1.4.0",
        "xgboost>=2.0.0",
    ],
    "deep_learning": [
        "torch>=2.1.0",
    ],
}


def detect_environment() -> dict:
    """Detect operating system, CPU architecture, Python version, and Colab runtime."""
    in_colab = "google.colab" in sys.modules
    os_name = platform.system()
    arch = platform.machine().lower()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    return {
        "in_colab": in_colab,
        "runtime": "Google Colab" if in_colab else "Local",
        "os": os_name,
        "arch": arch,
        "python": py_ver,
        "cpu_count": os.cpu_count() or 4,
    }


def initialize_directories(project_root: Path) -> dict:
    """Create the standard repository directory tree if it does not exist."""
    paths = {
        "root": project_root,
        "scripts": project_root / "scripts",
        "figures": project_root / "figures",
        "test": project_root / "test",
        "data": project_root / "data",
        "bin_vina": project_root / "bin_vina",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    init_file = paths["scripts"] / "__init__.py"
    if not init_file.exists():
        init_file.write_text(
            '"""Automated validation library for AutoDock Vina and ML/DL rescoring."""\n',
            encoding="utf-8",
        )
    return paths


def install_packages(install_dl: bool = True, upgrade: bool = False) -> None:
    """Install required Python packages for docking, ML, and DL via pip."""
    packages = (
        DEPENDENCIES["docking_and_structure"]
        + DEPENDENCIES["data_and_visualization"]
        + DEPENDENCIES["machine_learning"]
    )
    if install_dl:
        packages += DEPENDENCIES["deep_learning"]

    cmd = [sys.executable, "-m", "pip", "install", "-q"]
    if upgrade:
        cmd.append("--upgrade")
    cmd.extend(packages)

    print("Installing/verifying Python packages (Docking, ML, and Deep Learning)...")
    subprocess.run(cmd, check=True)


def download_vina_binary(bin_dir: Path, env_info: dict, force_download: bool = False) -> Path:
    """
    Download the latest official precompiled AutoDock Vina binary from GitHub
    matching the detected OS and architecture.
    """
    os_name = env_info["os"]
    arch = env_info["arch"]
    exe_name = "vina.exe" if os_name == "Windows" else "vina"
    vina_path = (bin_dir / exe_name).resolve()

    if vina_path.exists() and not force_download:
        return vina_path

    system_vina = shutil.which(exe_name)
    if system_vina and not force_download:
        shutil.copy2(system_vina, vina_path)
        if os_name != "Windows":
            vina_path.chmod(vina_path.stat().st_mode | stat.S_IEXEC)
        return vina_path

    print("Querying latest official AutoDock Vina release on GitHub...")
    api_url = "https://api.github.com/repos/ccsb-scripps/AutoDock-Vina/releases/latest"
    req = urllib.request.Request(api_url, headers={"User-Agent": "vina-docking-validator/1.0"})

    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    version_tag = release.get("tag_name", "unknown")
    assets = release.get("assets", [])
    selected_asset = None

    for asset in assets:
        name = asset["name"].lower()
        if name.endswith((".tar.gz", ".zip", ".sha256", ".md5")):
            continue

        if os_name == "Windows" and "win" in name and name.endswith(".exe"):
            selected_asset = asset
            break
        elif os_name == "Linux" and "linux" in name:
            if ("aarch64" in arch or "arm64" in arch) and ("aarch64" in name or "arm64" in name):
                selected_asset = asset
                break
            elif ("x86_64" in arch or "amd64" in arch) and ("x86_64" in name or "64" in name):
                selected_asset = asset
                break
        elif os_name == "Darwin" and "mac" in name:
            if ("arm64" in arch or "aarch64" in arch) and ("arm64" in name or "aarch64" in name):
                selected_asset = asset
                break
            elif ("x86_64" in arch) and ("x86_64" in name):
                selected_asset = asset
                break

    if selected_asset is None:
        raise RuntimeError(
            f"No precompiled AutoDock Vina binary found for {os_name} ({arch})."
        )

    print(f"Downloading {selected_asset['name']} ({version_tag})...")
    urllib.request.urlretrieve(selected_asset["browser_download_url"], vina_path)

    if os_name != "Windows":
        vina_path.chmod(vina_path.stat().st_mode | stat.S_IEXEC)

    return vina_path


def verify_installation(vina_path: Path) -> dict:
    """Verify that the Vina binary and Chemistry, ML, and DL libraries are operational."""
    ver_proc = subprocess.run([str(vina_path), "--version"], capture_output=True, text=True, check=True)
    vina_version = ver_proc.stdout.strip()

    import rdkit
    import meeko
    import gemmi
    import Bio
    import sklearn
    import xgboost
    import torch

    dl_device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if dl_device == "cuda" else "N/A (CPU Mode)"

    return {
        "vina_bin": str(vina_path),
        "vina_version": vina_version,
        "rdkit": rdkit.__version__,
        "meeko": getattr(meeko, "__version__", "installed"),
        "gemmi": gemmi.__version__,
        "biopython": Bio.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pytorch": torch.__version__,
        "dl_device": dl_device,
        "gpu_name": gpu_name,
    }


def setup_environment(
    project_root: str | Path | None = None,
    install_dl: bool = True,
    upgrade_packages: bool = False,
    force_vina: bool = False,
) -> dict:
    """
    Configure the complete workspace idempotently.
    Returns a dictionary containing paths, binary locations, and package versions.
    """
    if project_root is None:
        current_file = Path(__file__).resolve()
        root = current_file.parent.parent if current_file.parent.name == "scripts" else Path.cwd()
    else:
        root = Path(project_root).resolve()

    env_info = detect_environment()
    paths = initialize_directories(root)
    install_packages(install_dl=install_dl, upgrade=upgrade_packages)
    vina_path = download_vina_binary(paths["bin_vina"], env_info, force_download=force_vina)
    status = verify_installation(vina_path)

    final_config = {
        "environment": env_info,
        "paths": {k: str(v) for k, v in paths.items()},
        "versions": status,
    }

    config_json_path = paths["data"] / "env_config.json"
    config_json_path.write_text(json.dumps(final_config, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("VINA DOCKING VALIDATOR (VINA + ML + DL) ENVIRONMENT READY")
    print("=" * 72)
    print(f"  Runtime / OS        : {env_info['runtime']} | {env_info['os']} ({env_info['arch']})")
    print(f"  Python / CPU Cores  : {env_info['python']} | {env_info['cpu_count']} threads")
    print(f"  AutoDock Vina       : {status['vina_version']} -> {status['vina_bin']}")
    print(f"  Structural Chem     : RDKit {status['rdkit']} | Meeko {status['meeko']} | BioPython {status['biopython']}")
    print(f"  Machine Learning    : scikit-learn {status['scikit_learn']} | XGBoost {status['xgboost']}")
    print(f"  Deep Learning       : PyTorch {status['pytorch']} | Device: {status['dl_device'].upper()} ({status['gpu_name']})")
    print(f"  Config Manifest     : {config_json_path}")
    print("=" * 72)

    return final_config


if __name__ == "__main__":
    setup_environment()