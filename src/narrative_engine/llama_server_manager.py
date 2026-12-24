"""Discovery, CUDA matching, and automatic download for ``llama-server`` binaries."""

import platform
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path
import httpx

from narrative_engine.config import DEFAULT_BIN_DIR, get_default_bin_dir

GITHUB_API_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
ARCHIVE_EXTS = (".zip", ".tar.gz", ".tgz")


def _detect_nvidia_cuda_version() -> tuple[int, int] | None:
    """Return the ``(major, minor)`` CUDA version reported by ``nvidia-smi``.

    Returns:
        ``(major, minor)`` CUDA version tuple, or ``None`` if no NVIDIA GPU or
        ``nvidia-smi`` is available.
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode != 0:
            return None
        match = re.search(r"CUDA(?:\s+\w+)?\s+Version:\s*(\d+)\.(\d+)", result.stdout)
        if match:
            return int(match.group(1)), int(match.group(2))
        # GPU is present even if the header format differed.
        return (12, 0)
    except Exception:
        return None


def _has_nvidia_gpu() -> bool:
    """Return whether an NVIDIA GPU is detected via ``nvidia-smi``.

    Returns:
        ``True`` if an NVIDIA GPU is detected, otherwise ``False``.
    """
    return _detect_nvidia_cuda_version() is not None


def _parse_cuda_version_from_asset_name(asset_name: str) -> tuple[int, int] | None:
    """Extract the ``(major, minor)`` CUDA version from a release asset filename.

    Args:
        asset_name: Release asset filename to parse.

    Returns:
        ``(major, minor)`` CUDA version tuple, or ``None`` if no CUDA tag is present.
    """
    match = re.search(r"cuda-(\d+)\.(\d+)", asset_name.lower())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _select_asset_keywords() -> list[str]:
    """Build ordered release-asset filename keywords for the current OS, CPU, and GPU.

    Returns:
        Priority-ordered list of platform/backend filename substrings.
    """
    system_name = platform.system().lower()
    machine = platform.machine().lower()
    is_arm = machine in ("arm64", "aarch64")
    arch = "arm64" if is_arm else "x64"

    if system_name == "darwin":
        return [f"macos-{arch}"]

    if system_name == "windows":
        if _has_nvidia_gpu():
            return ["win-cuda-", f"win-vulkan-{arch}", f"win-cpu-{arch}"]
        return [f"win-vulkan-{arch}", f"win-cpu-{arch}"]

    # Linux / WSL
    if _has_nvidia_gpu():
        return ["ubuntu-cuda-", f"ubuntu-vulkan-{arch}", f"ubuntu-{arch}"]
    return [f"ubuntu-{arch}"]


def _find_binary(bin_dir: Path) -> Path | None:
    """Search recursively for the ``llama-server`` executable under ``bin_dir``.

    Args:
        bin_dir: Directory to search for the executable.

    Returns:
        Path to the discovered ``llama-server`` executable, or ``None`` if not found.
    """
    executable_name = "llama-server.exe" if platform.system().lower() == "windows" else "llama-server"
    if not bin_dir.exists():
        return None
    for path in bin_dir.rglob(executable_name):
        if path.is_file():
            return path
    return None


def _binary_has_cuda_backend(server_binary: Path) -> bool:
    """Return whether the CUDA backend library exists alongside ``server_binary``.

    Args:
        server_binary: Path to an existing ``llama-server`` executable.

    Returns:
        ``True`` if a ``*ggml-cuda*`` library exists in ``server_binary.parent``.
    """
    parent = server_binary.parent
    return any(parent.glob("*ggml-cuda*"))


def _needs_cuda_binary() -> bool:
    """Return whether this platform should prefer a CUDA-enabled ``llama-server`` binary.

    Returns:
        ``True`` on Linux or Windows with a detected NVIDIA GPU, otherwise ``False``.
    """
    system_name = platform.system().lower()
    return system_name in ("linux", "windows") and _has_nvidia_gpu()


def _select_release_assets(
    releases: list[dict],
    *,
    keywords: list[str],
    arch: str,
    driver_cuda_version: tuple[int, int] | None,
) -> tuple[dict | None, dict | None]:
    """Select ``(server_asset, cudart_asset)`` from GitHub release metadata.

    Args:
        releases: List of GitHub release JSON payloads ordered from newest to oldest.
        keywords: Preferred platform/backend substrings in priority order.
        arch: Target CPU architecture label (e.g., ``"x64"`` or ``"arm64"``).
        driver_cuda_version: Installed NVIDIA driver ``(major, minor)`` CUDA version,
            or ``None`` when unavailable.

    Returns:
        Tuple of ``(server_asset, cudart_asset)`` metadata dicts, where either entry
        is ``None`` if not matched or not required.
    """
    for release in releases:
        assets = release.get("assets", [])
        server_candidates = [
            asset
            for asset in assets
            if asset["name"].lower().startswith("llama-")
            and asset["name"].lower().endswith(ARCHIVE_EXTS)
        ]

        for keyword in keywords:
            if "cuda-" in keyword:
                compatible_cuda: list[tuple[tuple[int, int], dict]] = []
                for asset in server_candidates:
                    asset_name = asset["name"].lower()
                    if keyword not in asset_name or f"-{arch}." not in asset_name:
                        continue
                    asset_cuda = _parse_cuda_version_from_asset_name(asset_name)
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
                asset_name = asset["name"].lower()
                if keyword in asset_name:
                    return asset, None

    return None, None


def _find_matching_cudart_asset(assets: list[dict], server_asset_name: str) -> dict | None:
    """Find the ``cudart-*`` runtime archive matching a selected CUDA server asset.

    Args:
        assets: Release asset metadata dicts from a single GitHub release.
        server_asset_name: Filename of the selected ``llama-*`` CUDA server archive.

    Returns:
        Matching ``cudart-*`` asset metadata dict, or ``None`` if unavailable.
    """
    lower_server = server_asset_name.lower()
    bin_idx = lower_server.find("-bin-")
    if bin_idx == -1:
        return None
    bin_suffix = lower_server[bin_idx:]
    for asset in assets:
        asset_name = asset["name"].lower()
        if asset_name.startswith("cudart-") and asset_name.endswith(bin_suffix):
            return asset
    return None


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract a ``.zip`` or ``.tar.gz`` archive into ``target_dir``.

    Args:
        archive_path: Path to the downloaded archive file.
        target_dir: Destination directory for extracted contents.
    """
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zip_file:
            zip_file.extractall(target_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tar_file:
            tar_file.extractall(target_dir)


def _extract_cudart_into_binary_dir(archive_path: Path, target_dir: Path) -> None:
    """Extract CUDA runtime libraries directly alongside ``llama-server``.

    Args:
        archive_path: Path to the downloaded ``cudart-*`` archive file.
        target_dir: Directory containing the extracted ``llama-server`` executable.
    """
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
    """Stream-download a GitHub release asset to ``dest_path``.

    Args:
        client: Active async HTTP client used for streaming download.
        asset: GitHub asset metadata dict containing ``browser_download_url``.
        dest_path: Local file path where the downloaded archive is written.
    """
    async with client.stream("GET", asset["browser_download_url"]) as response_stream:
        response_stream.raise_for_status()
        with open(dest_path, "wb") as output_file:
            async for chunk in response_stream.aiter_bytes(chunk_size=1024 * 64):
                output_file.write(chunk)


async def ensure_llama_server(
    bin_dir: Path | str | None = None,
    release_tag: str | None = None,
) -> Path:
    """Return a usable ``llama-server`` executable path, downloading it if needed.

    Args:
        bin_dir: Cache directory where ``llama-server`` binaries are stored.
            Defaults to :func:`narrative_engine.config.get_default_bin_dir`.
        release_tag: Optional specific ``llama.cpp`` GitHub release tag; uses the
            latest compatible release when ``None``.

    Returns:
        Path to the local ``llama-server`` executable.

    Raises:
        RuntimeError: If no compatible release binary is found or the downloaded
            archive does not contain a ``llama-server`` executable.
        httpx.HTTPStatusError: If GitHub API or asset download requests fail.
    """
    resolved_bin_dir = (
        Path(bin_dir).expanduser()
        if bin_dir is not None
        else get_default_bin_dir()
    )
    existing = _find_binary(resolved_bin_dir)
    if existing:
        if not _needs_cuda_binary() or _binary_has_cuda_backend(existing):
            return existing
        # Replace previously cached non-CUDA binary (e.g. Vulkan/CPU) when an NVIDIA GPU is present.
        shutil.rmtree(resolved_bin_dir, ignore_errors=True)

    resolved_bin_dir.mkdir(parents=True, exist_ok=True)
    driver_cuda_version = _detect_nvidia_cuda_version()
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"

    async with httpx.AsyncClient(follow_redirects=True, timeout=120.0) as client:
        # 1. Fetch release metadata.
        if release_tag:
            url = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{release_tag}"
            response = await client.get(url, headers={"Accept": "application/vnd.github+json"})
            response.raise_for_status()
            releases = [response.json()]
        else:
            response = await client.get(GITHUB_API_RELEASES, headers={"Accept": "application/vnd.github+json"})
            response.raise_for_status()
            releases = response.json()

        # 2. Select platform-compatible archive (with matching cudart runtime on CUDA).
        keywords = _select_asset_keywords()
        target_asset, cudart_asset = _select_release_assets(
            releases,
            keywords=keywords,
            arch=arch,
            driver_cuda_version=driver_cuda_version,
        )

        if not target_asset:
            raise RuntimeError(f"No compatible llama-server binary found for {keywords}")

        archive_path = resolved_bin_dir / target_asset["name"]
        await _download_asset(client, target_asset, archive_path)

        cudart_archive_path: Path | None = None
        if cudart_asset is not None:
            cudart_archive_path = resolved_bin_dir / cudart_asset["name"]
            await _download_asset(client, cudart_asset, cudart_archive_path)

    _extract_archive(archive_path, resolved_bin_dir)
    archive_path.unlink(missing_ok=True)

    server_binary = _find_binary(resolved_bin_dir)
    if not server_binary:
        raise RuntimeError("Downloaded archive did not contain llama-server binary.")

    if cudart_archive_path is not None:
        _extract_cudart_into_binary_dir(cudart_archive_path, server_binary.parent)
        cudart_archive_path.unlink(missing_ok=True)

    if platform.system().lower() != "windows":
        server_binary.chmod(server_binary.stat().st_mode | stat.S_IEXEC)

    return server_binary
