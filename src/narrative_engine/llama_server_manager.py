import platform
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path
import httpx

DEFAULT_BIN_DIR = Path.home() / ".narrative_engine" / "bin"
GITHUB_API_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
ARCHIVE_EXTS = (".zip", ".tar.gz", ".tgz")


def _detect_nvidia_cuda_version() -> tuple[int, int] | None:
    """Return ``(major, minor)`` CUDA version reported by ``nvidia-smi``, or ``None`` if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0:
            return None
        match = re.search(r"CUDA(?:\s+\w+)?\s+Version:\s*(\d+)\.(\d+)", res.stdout)
        if match:
            return int(match.group(1)), int(match.group(2))
        # GPU is present even if the header format differed.
        return (12, 0)
    except Exception:
        return None


def _has_nvidia_gpu() -> bool:
    return _detect_nvidia_cuda_version() is not None


def _parse_cuda_version_from_asset_name(name: str) -> tuple[int, int] | None:
    match = re.search(r"cuda-(\d+)\.(\d+)", name.lower())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _select_asset_keywords() -> list[str]:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    is_arm = machine in ("arm64", "aarch64")
    arch = "arm64" if is_arm else "x64"

    if sys_name == "darwin":
        return [f"macos-{arch}"]

    if sys_name == "windows":
        if _has_nvidia_gpu():
            return [f"win-cuda-", f"win-vulkan-{arch}", f"win-cpu-{arch}"]
        return [f"win-vulkan-{arch}", f"win-cpu-{arch}"]

    # Linux / WSL
    if _has_nvidia_gpu():
        return [f"ubuntu-cuda-", f"ubuntu-vulkan-{arch}", f"ubuntu-{arch}"]
    return [f"ubuntu-{arch}"]


def _find_binary(bin_dir: Path) -> Path | None:
    exe_name = "llama-server.exe" if platform.system().lower() == "windows" else "llama-server"
    if not bin_dir.exists():
        return None
    for path in bin_dir.rglob(exe_name):
        if path.is_file():
            return path
    return None


def _binary_has_cuda_backend(server_bin: Path) -> bool:
    parent = server_bin.parent
    return any(parent.glob("*ggml-cuda*"))


def _needs_cuda_binary() -> bool:
    sys_name = platform.system().lower()
    return sys_name in ("linux", "windows") and _has_nvidia_gpu()


def _select_release_assets(
    releases: list[dict],
    *,
    keywords: list[str],
    arch: str,
    driver_cuda_version: tuple[int, int] | None,
) -> tuple[dict | None, dict | None]:
    """Select ``(server_asset, cudart_asset)`` from GitHub release metadata."""
    for release in releases:
        assets = release.get("assets", [])
        server_candidates = [
            asset
            for asset in assets
            if asset["name"].lower().startswith("llama-")
            and asset["name"].lower().endswith(ARCHIVE_EXTS)
        ]

        for kw in keywords:
            if "cuda-" in kw:
                compatible_cuda: list[tuple[tuple[int, int], dict]] = []
                for asset in server_candidates:
                    name = asset["name"].lower()
                    if kw not in name or f"-{arch}." not in name:
                        continue
                    asset_cuda = _parse_cuda_version_from_asset_name(name)
                    if asset_cuda is None:
                        continue
                    if driver_cuda_version is None or asset_cuda <= driver_cuda_version:
                        compatible_cuda.append((asset_cuda, asset))

                if compatible_cuda:
                    # Pick the highest CUDA version supported by the installed driver.
                    compatible_cuda.sort(key=lambda item: item[0], reverse=True)
                    server_asset = compatible_cuda[0][1]
                    cudart_asset = _find_matching_cudart_asset(assets, server_asset["name"])
                    return server_asset, cudart_asset
                continue

            for asset in server_candidates:
                name = asset["name"].lower()
                if kw in name:
                    return asset, None

    return None, None


def _find_matching_cudart_asset(assets: list[dict], server_asset_name: str) -> dict | None:
    lower_server = server_asset_name.lower()
    bin_idx = lower_server.find("-bin-")
    if bin_idx == -1:
        return None
    bin_suffix = lower_server[bin_idx:]
    for asset in assets:
        name = asset["name"].lower()
        if name.startswith("cudart-") and name.endswith(bin_suffix):
            return asset
    return None


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)


def _extract_cudart_into_binary_dir(archive_path: Path, target_dir: Path) -> None:
    """Extract CUDA runtime libraries directly alongside ``llama-server``."""
    temp_dir = target_dir / "_cudart_extract_tmp"
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        _extract_archive(archive_path, temp_dir)
        for item in temp_dir.rglob("*"):
            if item.is_file() or item.is_symlink():
                dest = target_dir / item.name
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                if item.is_symlink():
                    dest.symlink_to(item.readlink())
                else:
                    shutil.move(str(item), str(dest))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


async def _download_asset(client: httpx.AsyncClient, asset: dict, dest_path: Path) -> None:
    async with client.stream("GET", asset["browser_download_url"]) as dl:
        dl.raise_for_status()
        with open(dest_path, "wb") as f:
            async for chunk in dl.aiter_bytes(chunk_size=1024 * 64):
                f.write(chunk)


async def ensure_llama_server(
    bin_dir: Path = DEFAULT_BIN_DIR,
    release_tag: str | None = None,
) -> Path:
    existing = _find_binary(bin_dir)
    if existing:
        if not _needs_cuda_binary() or _binary_has_cuda_backend(existing):
            return existing
        # Replace previously cached non-CUDA binary (e.g. Vulkan/CPU) when an NVIDIA GPU is present.
        shutil.rmtree(bin_dir, ignore_errors=True)

    bin_dir.mkdir(parents=True, exist_ok=True)
    driver_cuda_version = _detect_nvidia_cuda_version()
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"

    async with httpx.AsyncClient(follow_redirects=True, timeout=120.0) as client:
        # 1. 릴리스 목록 조회
        if release_tag:
            url = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{release_tag}"
            resp = await client.get(url, headers={"Accept": "application/vnd.github+json"})
            resp.raise_for_status()
            releases = [resp.json()]
        else:
            resp = await client.get(GITHUB_API_RELEASES, headers={"Accept": "application/vnd.github+json"})
            resp.raise_for_status()
            releases = resp.json()

        # 2. 환경에 맞는 압축 파일 선택 (CUDA 환경에서는 호환 CUDA + cudart 런타임 함께 선택)
        keywords = _select_asset_keywords()
        target_asset, cudart_asset = _select_release_assets(
            releases,
            keywords=keywords,
            arch=arch,
            driver_cuda_version=driver_cuda_version,
        )

        if not target_asset:
            raise RuntimeError(f"No compatible llama-server binary found for {keywords}")

        archive_path = bin_dir / target_asset["name"]
        await _download_asset(client, target_asset, archive_path)

        cudart_archive_path: Path | None = None
        if cudart_asset is not None:
            cudart_archive_path = bin_dir / cudart_asset["name"]
            await _download_asset(client, cudart_asset, cudart_archive_path)

    _extract_archive(archive_path, bin_dir)
    archive_path.unlink(missing_ok=True)

    server_bin = _find_binary(bin_dir)
    if not server_bin:
        raise RuntimeError("Downloaded archive did not contain llama-server binary.")

    if cudart_archive_path is not None:
        _extract_cudart_into_binary_dir(cudart_archive_path, server_bin.parent)
        cudart_archive_path.unlink(missing_ok=True)

    if platform.system().lower() != "windows":
        server_bin.chmod(server_bin.stat().st_mode | stat.S_IEXEC)

    return server_bin
