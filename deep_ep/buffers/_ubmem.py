"""Standalone Ascend 950 (DAV_3510) UnifiedBus UBMEM runtime for DeepEP Engram.

Provides CANN-native symmetric HBM allocation, CLOS / L0-mesh scale-up topology
discovery (``TopoAddrInfoGet``), HCOMM/HCCL ``UB_MEM`` peer mapping, and a
multiprocess-safe disk JIT cache. Module import performs no Torch, SDK, or
device I/O.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
from threading import Lock
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple
import uuid
import warnings

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows host unit-test environments
    fcntl = None  # type: ignore[assignment]

ALLOCATION_ALIGNMENT = 2 * 1024 * 1024
MAX_SCALEUP_RANKS = 256
_EID_HEX_LEN = 32
_EID_BYTES_LEN = 16
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_NULL_PTR = ctypes.c_void_p(0)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

_LOADED_UBMEM_LIBS: dict[str, ctypes.CDLL] = {}
_UBMEM_LOAD_LOCK = Lock()
_JIT_CACHE_LOCK = Lock()


class MissingEngramJitCacheError(RuntimeError):
    """Raised when runtime JIT compilation is disabled and no cache entry matches."""


def align_up(value: int, alignment: int) -> int:
    """Round a nonnegative integer up to the nearest multiple of ``alignment``."""
    if value < 0 or alignment <= 0:
        raise ValueError("value must be >= 0 and alignment must be > 0")
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class LocalScaleUpInfo:
    """Local Ascend 950 scale-up endpoint metadata (CLOS L1 or L0 EID mesh)."""

    instance_id: str
    plane_id: str
    eid_hex: str
    is_mesh: bool = False

    @property
    def eid_bytes(self) -> bytes:
        return bytes.fromhex(self.eid_hex) if self.eid_hex else b""


@dataclass(frozen=True)
class ScaleUpTopology:
    """Resolved scale-up / scale-out domain geometry for a ProcessGroup."""

    rank: int
    world_size: int
    num_scaleup_ranks: int
    num_scaleout_ranks: int
    domain_start: int
    local_info: Optional[LocalScaleUpInfo] = None
    use_mesh_scaleup: bool = False

    @property
    def scaleup_rank(self) -> int:
        return self.rank - self.domain_start

    @property
    def scaleout_rank(self) -> int:
        return self.rank // self.num_scaleup_ranks


@dataclass(frozen=True)
class AscendDeviceInfo:
    """Hardware attributes queried from CANN ``aclrtGetDeviceInfo``."""

    vec_cores: int
    cube_cores: int
    ub_bytes: int
    npu_arch: int


def _is_valid_eid_hex(eid_hex: str) -> bool:
    return len(eid_hex) == _EID_HEX_LEN and all(ch in _HEX_DIGITS for ch in eid_hex)


def resolve_ubmem_path_mode(path_mode: Optional[int] = None) -> Optional[int]:
    """Resolve optional UB_MEM pathMode (0=default, 1=single-path, 2=multi-path)."""
    if path_mode is None:
        raw = os.environ.get("DEEPEP_UBMEM_PATH_MODE", "").strip()
        if not raw:
            return None
        try:
            path_mode = int(raw)
        except ValueError as err:
            raise ValueError(f"DEEPEP_UBMEM_PATH_MODE must be 0, 1, or 2, got {raw!r}") from err
    if path_mode not in (0, 1, 2):
        raise ValueError(f"UB_MEM path_mode must be 0, 1, or 2 (or None), got {path_mode!r}")
    return int(path_mode)


def resolve_ubmem_backend(comm_backend: Optional[str] = None) -> str:
    """Resolve UBMEM channel setup backend: 'auto', 'hcomm', or 'hccl'."""
    val = (comm_backend if comm_backend is not None else os.environ.get("DEEPEP_UBMEM_BACKEND", "auto")).strip().lower()
    if val not in ("auto", "hcomm", "hccl"):
        raise ValueError(f"UB_MEM comm_backend must be 'auto', 'hcomm', or 'hccl', got {val!r}")
    return val


def is_engram_jit_disabled() -> bool:
    """Return True when runtime compilation of Engram artifacts is disabled."""
    raw = os.environ.get("DEEPEP_ENGRAM_JIT_DISABLE")
    if raw is None:
        raw = os.environ.get("DEEPEP_JIT_DISABLE", "")
    normalized = raw.strip().lower()
    if normalized in ("", "0", "false", "off", "no"):
        return False
    if normalized in ("1", "true", "on", "yes"):
        return True
    raise ValueError(f"DEEPEP_ENGRAM_JIT_DISABLE must be a boolean value, got {raw!r}")


def get_engram_jit_cache_dir() -> Path:
    """Return the local disk cache root for Engram runtime and kernel artifacts."""
    override = os.environ.get("DEEPEP_ENGRAM_CACHE_DIR") or os.environ.get("DEEPEP_JIT_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "deep_ep" / "engram_jit").resolve()


def canonical_fingerprint(payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for a JSON-serializable mapping."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_valid_cache_entry(
    manifest_path: Path,
    artifact_path: Path,
    *,
    fingerprint: Optional[str] = None,
    output_filename: str,
    entry_points: Tuple[str, ...],
    fallback_fingerprint: Optional[str] = None,
) -> Optional[str]:
    """Return validated artifact SHA-256 hex digest if manifest & artifact match, else None."""
    if (fingerprint is None) == (fallback_fingerprint is None):
        return None
    if not manifest_path.is_file() or not artifact_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    manifest_fp = manifest.get("fingerprint")
    if not isinstance(manifest_fp, str) or len(manifest_fp) != 64:
        return None
    if fingerprint is not None:
        if manifest_fp != fingerprint:
            return None
    else:
        manifest_fb = manifest.get("fallback_fingerprint")
        if not isinstance(manifest_fb, str) or len(manifest_fb) != 64 or manifest_fb != fallback_fingerprint:
            return None
    if manifest.get("output_filename") != output_filename or manifest.get("entry_points") != list(entry_points):
        return None
    expected_sha = manifest.get("artifact_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return None
    try:
        actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    except OSError:
        return None
    return actual_sha if actual_sha == expected_sha else None


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _JIT_CACHE_LOCK:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _find_prewarmed_fallback_entry(
    bucket: Path,
    *,
    fallback_fingerprint: str,
    output_filename: str,
    entry_points: Tuple[str, ...],
) -> Optional[Path]:
    if not bucket.is_dir():
        return None
    matches: list[tuple[Path, str]] = []
    for child in sorted(bucket.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        manifest_path = child / "manifest.json"
        artifact_path = child / output_filename
        sha = _is_valid_cache_entry(
            manifest_path,
            artifact_path,
            fingerprint=None,
            fallback_fingerprint=fallback_fingerprint,
            output_filename=output_filename,
            entry_points=entry_points,
        )
        if sha is not None:
            matches.append((artifact_path, sha))
    if not matches:
        return None
    distinct_shas = {sha for _, sha in matches}
    if len(distinct_shas) > 1:
        raise MissingEngramJitCacheError(
            f"Ambiguous pre-warmed Engram JIT cache entries under {bucket} for fallback fingerprint "
            f"{fallback_fingerprint[:16]} ({len(matches)} entries with {len(distinct_shas)} distinct binaries)"
        )
    return matches[0][0]


def build_or_load_cached_so(
    *,
    namespace: str,
    fingerprint_payload: Mapping[str, Any],
    output_filename: str,
    entry_points: Sequence[str],
    compile_fn: Callable[[Path, Path], None],
    cache_root: Optional[Path] = None,
    fallback_fingerprint_payload: Optional[Mapping[str, Any]] = None,
    allow_fallback_lookup: bool = False,
) -> Path:
    """Return a validated cached shared object, compiling atomically on cache miss."""
    fingerprint = canonical_fingerprint(fingerprint_payload)
    fallback_fp = (
        canonical_fingerprint(fallback_fingerprint_payload) if fallback_fingerprint_payload is not None else None
    )
    entries = tuple(str(name) for name in entry_points)
    root = (cache_root or get_engram_jit_cache_dir()).resolve()
    bucket = root / namespace
    entry_dir = bucket / fingerprint[:24]
    artifact_path = entry_dir / output_filename
    manifest_path = entry_dir / "manifest.json"

    if (
        _is_valid_cache_entry(
            manifest_path,
            artifact_path,
            fingerprint=fingerprint,
            output_filename=output_filename,
            entry_points=entries,
        )
        is not None
    ):
        return artifact_path

    if is_engram_jit_disabled():
        if allow_fallback_lookup and fallback_fp is not None:
            matched = _find_prewarmed_fallback_entry(
                bucket,
                fallback_fingerprint=fallback_fp,
                output_filename=output_filename,
                entry_points=entries,
            )
            if matched is not None:
                return matched
        raise MissingEngramJitCacheError(
            f"Engram JIT compilation policy=disabled for {namespace}/{output_filename} "
            f"(fingerprint={fingerprint[:16]}, cache={entry_dir})"
        )

    lock_path = bucket / f"{fingerprint[:24]}.lock"
    with _exclusive_file_lock(lock_path):
        if (
            _is_valid_cache_entry(
                manifest_path,
                artifact_path,
                fingerprint=fingerprint,
                output_filename=output_filename,
                entry_points=entries,
            )
            is not None
        ):
            return artifact_path

        if is_engram_jit_disabled():
            if allow_fallback_lookup and fallback_fp is not None:
                matched = _find_prewarmed_fallback_entry(
                    bucket,
                    fallback_fingerprint=fallback_fp,
                    output_filename=output_filename,
                    entry_points=entries,
                )
                if matched is not None:
                    return matched
            raise MissingEngramJitCacheError(
                f"Engram JIT compilation policy=disabled for {namespace}/{output_filename} "
                f"(fingerprint={fingerprint[:16]}, cache={entry_dir})"
            )

        stage_dir = bucket / f".tmp-{fingerprint[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_artifact = stage_dir / output_filename
        try:
            compile_fn(stage_dir, staged_artifact)
            if not staged_artifact.is_file():
                raise RuntimeError(f"JIT compiler did not produce expected artifact: {staged_artifact}")
            artifact_sha = hashlib.sha256(staged_artifact.read_bytes()).hexdigest()
            entry_dir.mkdir(parents=True, exist_ok=True)
            staged_log = stage_dir / "build.log"
            if staged_log.is_file():
                os.replace(staged_log, entry_dir / "build.log")
            os.replace(staged_artifact, artifact_path)
            manifest = {
                "schema_version": 1,
                "namespace": namespace,
                "fingerprint": fingerprint,
                "output_filename": output_filename,
                "entry_points": list(entries),
                "artifact_sha256": artifact_sha,
            }
            if fallback_fp is not None:
                manifest["fallback_fingerprint"] = fallback_fp
            staged_manifest = entry_dir / f".manifest-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
            staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(staged_manifest, manifest_path)
            return artifact_path
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def parse_local_topology_json(topo_json: str, phy_dev_id: int) -> LocalScaleUpInfo:
    """Extract scale-up topology from CANN JSON (prefer CLOS L1, fallback L0 EID mesh)."""
    parsed = json.loads(topo_json)
    rank_list = parsed.get("rank_list") or []
    local_rank_info = None
    if len(rank_list) == 1:
        local_rank_info = rank_list[0]
    else:
        for entry in rank_list:
            dev = entry.get("device_id", -1)
            if int(dev) == int(phy_dev_id):
                local_rank_info = entry
                break
    if local_rank_info is None:
        raise RuntimeError(f"CANN topology JSON has no entry for physical device {phy_dev_id}")

    layer0_info = None
    for level in local_rank_info.get("level_list") or []:
        net_layer = int(level.get("net_layer", -1))
        if net_layer == 1:
            net_type = str(level.get("net_type", ""))
            if net_type != "CLOS":
                raise RuntimeError(f"Automatic UBMEM scale-up discovery requires CLOS layer 1, got {net_type!r}")
            addr_list = level.get("rank_addr_list") or []
            if not addr_list:
                raise RuntimeError("Scale-up layer 1 has an empty rank_addr_list")
            addr_info = addr_list[0]
            instance_id = str(level.get("net_instance_id", ""))
            plane_id = str(addr_info.get("plane_id", ""))
            addr_type = str(addr_info.get("addr_type", ""))
            eid_hex = str(addr_info.get("addr", ""))
            if not instance_id or not plane_id:
                raise RuntimeError("Scale-up topology report has empty instance_id or plane_id")
            if addr_type != "EID" or not _is_valid_eid_hex(eid_hex):
                raise RuntimeError(
                    f"Scale-up layer 1 requires a 32-hex EID endpoint, got type={addr_type!r} len={len(eid_hex)}"
                )
            return LocalScaleUpInfo(instance_id=instance_id, plane_id=plane_id, eid_hex=eid_hex.lower(), is_mesh=False)
        if net_layer == 0 and layer0_info is None:
            layer0_info = level

    if layer0_info is not None:
        instance_id = str(layer0_info.get("net_instance_id", ""))
        if not instance_id:
            raise RuntimeError("Scale-up layer 0 topology report has empty net_instance_id")
        has_valid_eid = any(
            str(item.get("addr_type", "")) == "EID" and _is_valid_eid_hex(str(item.get("addr", "")))
            for item in (layer0_info.get("rank_addr_list") or [])
        )
        if not has_valid_eid:
            raise RuntimeError("Scale-up layer 0 has no valid 32-hex EID endpoint")
        return LocalScaleUpInfo(instance_id=instance_id, plane_id="", eid_hex="", is_mesh=True)

    raise RuntimeError(
        "CANN topology report contains no supported scale-up network layer (layer 1 CLOS or layer 0 EID mesh)"
    )


def infer_scaleup_domain(peer_infos: Sequence[LocalScaleUpInfo]) -> Tuple[int, int]:
    """Infer ``(num_scaleout_ranks, num_scaleup_ranks)`` from per-rank topology info.

    Every contiguous block of ``num_scaleup_ranks`` ranks must share one
    ``instance_id`` (and one ``plane_id`` in CLOS layer-1 mode).
    """
    world_size = len(peer_infos)
    if world_size == 0:
        raise ValueError("peer_infos must be non-empty")
    if world_size == 1:
        return 1, 1

    mesh_mode = peer_infos[0].is_mesh
    for info in peer_infos:
        if info.is_mesh != mesh_mode:
            raise RuntimeError("Group ranks do not agree on scale-up topology mode (CLOS vs mesh)")

    counts: dict[str, int] = {}
    for info in peer_infos:
        counts[info.instance_id] = counts.get(info.instance_id, 0) + 1

    num_scaleup = 0
    for count in counts.values():
        num_scaleup = math.gcd(num_scaleup, count)
    if num_scaleup <= 0 or world_size % num_scaleup != 0:
        raise RuntimeError(f"Failed to partition world_size={world_size} into uniform scale-up domains")

    for begin in range(0, world_size, num_scaleup):
        anchor = peer_infos[begin]
        for rank in range(begin, begin + num_scaleup):
            peer = peer_infos[rank]
            if peer.instance_id != anchor.instance_id or (not mesh_mode and peer.plane_id != anchor.plane_id):
                raise RuntimeError(
                    f"Group ranks [{begin}, {begin + num_scaleup}) do not share one "
                    f"scale-up instance ({anchor.instance_id!r}) and plane ({anchor.plane_id!r})"
                )

    return world_size // num_scaleup, num_scaleup


def engram_source_dir() -> Path:
    """Locate ``csrc/engram`` (checkout) or ``deep_ep/_engram_src`` (installed wheel)."""
    candidates = [
        _REPO_ROOT / "csrc" / "engram",
        _PACKAGE_ROOT / "_engram_src",
    ]
    for path in candidates:
        if (path / "engram_fetch.hpp").is_file() and (path / "ubmem_runtime.cpp").is_file():
            return path
    raise FileNotFoundError(f"Missing DeepEP Engram C++ sources under {candidates[0]} or {candidates[1]}")


def _ubmem_source_path() -> Path:
    return engram_source_dir() / "ubmem_runtime.cpp"


def find_bisheng(cann_root: Path) -> Path:
    """Locate CANN ``bisheng`` under either CANN 9.3+ or CANN 9.2 layouts."""
    for candidate in (
        cann_root / "bin" / "bisheng",
        cann_root / "tools" / "bisheng_compiler" / "bin" / "bisheng",
    ):
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"CANN bisheng compiler not found under {cann_root}")


def find_cann_root(cann_root: Optional[str] = None) -> Path:
    """Locate the installed CANN root containing headers, lib64, and bisheng."""
    candidates = []
    if cann_root:
        candidates.append(Path(cann_root))
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    ascend_base = Path("/usr/local/Ascend")
    if ascend_base.is_dir():
        for entry in sorted(ascend_base.glob("cann*"), reverse=True):
            candidates.append(entry)

    for root in candidates:
        resolved = root.resolve() if root.exists() else root
        if (resolved / "bin" / "bisheng").is_file() or (
            resolved / "tools" / "bisheng_compiler" / "bin" / "bisheng"
        ).is_file():
            return resolved
        arch_dir = resolved / f"{platform.machine()}-linux"
        if (arch_dir / "lib64" / "libhcomm.so").is_file() or (resolved / "lib64" / "libhcomm.so").is_file():
            return resolved
    raise RuntimeError("Could not locate CANN installation with HCOMM/bisheng; set ASCEND_HOME_PATH or pass cann_root")


def cann_arch_paths(cann_root: Path) -> Tuple[Path, Path]:
    """Return ``(include_dir, lib64_dir)`` for a CANN root."""
    arch_prefix = cann_root / f"{platform.machine()}-linux"
    inc = arch_prefix / "include" if (arch_prefix / "include").is_dir() else cann_root / "include"
    lib = arch_prefix / "lib64" if (arch_prefix / "lib64").is_dir() else cann_root / "lib64"
    if not (lib / "libhcomm.so").is_file():
        raise RuntimeError(f"CANN lib64 directory lacks libhcomm.so: {lib}")
    return inc, lib


def cann_asc_include_dir(cann_root: Path) -> Path:
    """Locate the CANN Ascend C include directory containing ``kernel_operator.h``."""
    arch_prefix = cann_root / f"{platform.machine()}-linux"
    for candidate in (
        arch_prefix / "asc" / "include",
        cann_root / "asc" / "include",
        arch_prefix / "tikcpp" / "tikcfw",
        cann_root / "compiler" / "tikcpp" / "tikcfw",
    ):
        if (candidate / "kernel_operator.h").is_file():
            return candidate
    raise RuntimeError(f"Could not locate CANN Ascend C kernel_operator.h under {cann_root}")


def _bind_ubmem_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_uint16 = ctypes.c_uint16
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_char_p = ctypes.c_char_p

    lib.deepep_ubmem_last_error.argtypes = []
    lib.deepep_ubmem_last_error.restype = c_char_p

    lib.deepep_ubmem_endpoint_desc_size.argtypes = []
    lib.deepep_ubmem_endpoint_desc_size.restype = c_uint32

    lib.deepep_ubmem_get_device_info.argtypes = [
        c_int32,
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_int64),
        ctypes.POINTER(c_int32),
    ]
    lib.deepep_ubmem_get_device_info.restype = c_int32

    lib.deepep_ubmem_query_local_topo.argtypes = [
        c_int32,
        ctypes.POINTER(c_int32),
        c_void_p,
        ctypes.POINTER(c_uint64),
    ]
    lib.deepep_ubmem_query_local_topo.restype = c_int32

    lib.deepep_ubmem_malloc.argtypes = [
        c_uint64,
        c_int32,
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_void_p),
    ]
    lib.deepep_ubmem_malloc.restype = c_int32

    lib.deepep_ubmem_free.argtypes = [c_void_p]
    lib.deepep_ubmem_free.restype = c_int32

    lib.deepep_ubmem_memcpy_d2d.argtypes = [c_void_p, c_void_p, c_uint64, c_void_p]
    lib.deepep_ubmem_memcpy_d2d.restype = c_int32

    lib.deepep_ubmem_flush_l2.argtypes = []
    lib.deepep_ubmem_flush_l2.restype = c_int32

    lib.deepep_ubmem_create_domain.argtypes = [
        c_int32,
        c_void_p,
        c_uint64,
        c_char_p,
        c_void_p,
        c_int32,
        c_void_p,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_uint16),
        ctypes.POINTER(c_void_p),
    ]
    lib.deepep_ubmem_create_domain.restype = c_int32

    lib.deepep_ubmem_connect_peers.argtypes = [
        c_void_p,
        c_int32,
        c_int32,
        c_void_p,
        c_uint32,
        ctypes.POINTER(c_uint16),
        c_int32,
        c_int32,
        ctypes.POINTER(c_uint64),
    ]
    lib.deepep_ubmem_connect_peers.restype = c_int32

    lib.deepep_ubmem_connect_peers_hccl.argtypes = [
        c_void_p,
        c_char_p,
        c_int32,
        c_int32,
        c_int32,
        ctypes.POINTER(c_uint64),
    ]
    lib.deepep_ubmem_connect_peers_hccl.restype = c_int32

    lib.deepep_ubmem_get_device_ptrs.argtypes = [
        c_void_p,
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_uint64),
    ]
    lib.deepep_ubmem_get_device_ptrs.restype = c_int32

    lib.deepep_ubmem_check_error.argtypes = [c_void_p, c_int32, ctypes.POINTER(c_int32)]
    lib.deepep_ubmem_check_error.restype = c_int32

    lib.deepep_ubmem_destroy_domain.argtypes = [c_void_p]
    lib.deepep_ubmem_destroy_domain.restype = c_int32
    if hasattr(lib, "deepep_ubmem_destroy_domain_ref"):
        lib.deepep_ubmem_destroy_domain_ref.argtypes = [ctypes.POINTER(c_void_p)]
        lib.deepep_ubmem_destroy_domain_ref.restype = c_int32
    if hasattr(lib, "deepep_ubmem_free_ref"):
        lib.deepep_ubmem_free_ref.argtypes = [ctypes.POINTER(c_void_p)]
        lib.deepep_ubmem_free_ref.restype = c_int32
    return lib


_COMPILER_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}


def _file_sha256_cached(path: Path, size: int, mtime_ns: int, ino: int = 0, ctime_ns: int = 0) -> Optional[str]:
    key = (str(path), size, mtime_ns, ino, ctime_ns)
    cached = _COMPILER_SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
        _COMPILER_SHA256_CACHE[key] = digest
        return digest
    except OSError:
        return None


def toolchain_identity(cann_root: Path, compiler: Optional[Path] = None) -> dict[str, Any]:
    """Build a deterministic fingerprint of the active CANN and compiler toolchain."""
    resolved_cann = cann_root.resolve()
    version_digests: dict[str, str] = {}
    for rel in (
        "version.cfg",
        "compiler/version.info",
        "opp/version.info",
        "aarch64-linux/ascend_toolkit_install.info",
        "x86_64-linux/ascend_toolkit_install.info",
    ):
        candidate = resolved_cann / rel
        if candidate.is_file():
            try:
                version_digests[rel] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except OSError:
                pass

    compiler_info: dict[str, Any] = {}
    if compiler is not None:
        resolved_cc = compiler.resolve()
        compiler_info["path"] = str(resolved_cc)
        try:
            st = resolved_cc.stat()
            size = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
            ino = int(getattr(st, "st_ino", 0))
            ctime_ns = int(getattr(st, "st_ctime_ns", 0))
            compiler_info["size"] = size
            compiler_info["mtime_ns"] = mtime_ns
            digest = _file_sha256_cached(resolved_cc, size, mtime_ns, ino, ctime_ns)
            if digest is not None:
                compiler_info["sha256"] = digest
        except OSError:
            pass

    return {
        "cann_resolved": str(resolved_cann),
        "version_digests": version_digests,
        "compiler": compiler_info,
    }


def _resolve_host_cxx() -> Optional[Path]:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None
    resolved = shutil.which(cxx) or cxx
    path = Path(resolved)
    return path if path.is_file() else None


def _ubmem_runtime_fingerprint_payload(
    cann_root: Path,
    src_path: Path,
    inc_dir: Path,
    lib_dir: Path,
    compiler: Optional[Path] = None,
) -> dict[str, Any]:
    return {
        "component": "engram_ubmem_runtime",
        "version": 2,
        "machine": platform.machine(),
        "cann_root": str(cann_root),
        "inc_dir": str(inc_dir),
        "lib_dir": str(lib_dir),
        "toolchain": toolchain_identity(cann_root, compiler),
        "source_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _npu_device_guard(user_dev_id: int):
    try:
        import torch
    except ImportError:
        return contextlib.nullcontext()
    npu_mod = getattr(torch, "npu", None)
    dev_ctx = getattr(npu_mod, "device", None)
    if not callable(dev_ctx):
        return contextlib.nullcontext()
    return dev_ctx(int(user_dev_id))


def load_ubmem_runtime(cann_root: Optional[str] = None) -> ctypes.CDLL:
    """JIT-compile (if needed) and load ``libdeepep_ubmem.so``."""
    cann = find_cann_root(cann_root)
    cxx_path = _resolve_host_cxx()
    src_path = _ubmem_source_path()
    inc_dir, lib_dir = cann_arch_paths(cann)
    payload = _ubmem_runtime_fingerprint_payload(cann, src_path, inc_dir, lib_dir, cxx_path)
    fallback_payload = _ubmem_runtime_fingerprint_payload(cann, src_path, inc_dir, lib_dir, None)
    cache_key = canonical_fingerprint(payload)
    lib = _LOADED_UBMEM_LIBS.get(cache_key)
    if lib is not None:
        return lib

    with _UBMEM_LOAD_LOCK:
        lib = _LOADED_UBMEM_LIBS.get(cache_key)
        if lib is not None:
            return lib

        def _compile(stage_dir: Path, out_path: Path) -> None:
            if cxx_path is None:
                raise RuntimeError("Building DeepEP Engram UBMEM runtime requires g++ or c++")
            cmd = [
                str(cxx_path),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                f"-I{inc_dir}",
                f"-I{inc_dir / 'hccl'}",
                f"-I{inc_dir / 'hcomm'}",
                f"-I{inc_dir / 'acl'}",
                str(src_path),
                "-o",
                str(out_path),
                f"-L{lib_dir}",
                "-lhcomm",
                "-lhccl",
                "-ltopoaddrinfo",
                "-lascendcl",
                "-lc_sec",
                f"-Wl,-rpath,{lib_dir}",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            (stage_dir / "build.log").write_text(
                f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}\n",
                encoding="utf-8",
            )
            if res.returncode != 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to compile DeepEP Engram UBMEM runtime:\n"
                    f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )

        so_path = build_or_load_cached_so(
            namespace="ubmem_runtime",
            fingerprint_payload=payload,
            fallback_fingerprint_payload=fallback_payload,
            allow_fallback_lookup=(cxx_path is None),
            output_filename="libdeepep_ubmem.so",
            entry_points=("deepep_ubmem_create_domain",),
            compile_fn=_compile,
        )
        lib = _bind_ubmem_symbols(ctypes.CDLL(str(so_path)))
        _LOADED_UBMEM_LIBS[cache_key] = lib
        return lib


def _check_rc(lib: ctypes.CDLL, rc: int, action: str) -> None:
    if rc != 0:
        err = lib.deepep_ubmem_last_error()
        detail = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
        raise RuntimeError(f"{action} failed ({rc}): {detail}")


def query_device_info(user_dev_id: Optional[int] = None, cann_root: Optional[str] = None) -> AscendDeviceInfo:
    """Query Ascend NPU vector cores, cube cores, UB bytes, and arch via CANN ACL."""
    import torch

    if user_dev_id is None:
        user_dev_id = int(torch.npu.current_device())
    lib = load_ubmem_runtime(cann_root)
    vec = ctypes.c_int32(0)
    cube = ctypes.c_int32(0)
    ub = ctypes.c_int64(0)
    arch = ctypes.c_int32(0)
    rc = lib.deepep_ubmem_get_device_info(
        int(user_dev_id), ctypes.byref(vec), ctypes.byref(cube), ctypes.byref(ub), ctypes.byref(arch)
    )
    _check_rc(lib, rc, "deepep_ubmem_get_device_info")
    return AscendDeviceInfo(
        vec_cores=int(vec.value),
        cube_cores=int(cube.value),
        ub_bytes=int(ub.value),
        npu_arch=int(arch.value),
    )


def query_local_scaleup_info(user_dev_id: Optional[int] = None, cann_root: Optional[str] = None) -> LocalScaleUpInfo:
    """Query local device CLOS layer-1 or L0-mesh topology via CANN ``TopoAddrInfoGet``."""
    import torch

    if user_dev_id is None:
        user_dev_id = int(torch.npu.current_device())
    lib = load_ubmem_runtime(cann_root)
    phy_id = ctypes.c_int32(-1)
    size = ctypes.c_uint64(0)
    rc = lib.deepep_ubmem_query_local_topo(int(user_dev_id), ctypes.byref(phy_id), None, ctypes.byref(size))
    if rc not in (0, 1):
        _check_rc(lib, rc, "deepep_ubmem_query_local_topo(size)")
    buf = ctypes.create_string_buffer(int(size.value))
    rc = lib.deepep_ubmem_query_local_topo(int(user_dev_id), ctypes.byref(phy_id), buf, ctypes.byref(size))
    _check_rc(lib, rc, "deepep_ubmem_query_local_topo(read)")
    topo_json = buf.value.decode("utf-8", errors="replace")
    return parse_local_topology_json(topo_json, int(phy_id.value))


def discover_scaleup_topology(
    group=None,
    *,
    user_dev_id: Optional[int] = None,
    cann_root: Optional[str] = None,
) -> ScaleUpTopology:
    """Discover the UB scale-up domain geometry across ``group``."""
    import torch.distributed as dist

    if group is None:
        return ScaleUpTopology(
            rank=0, world_size=1, num_scaleup_ranks=1, num_scaleout_ranks=1, domain_start=0, local_info=None
        )
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    if world_size == 1:
        return ScaleUpTopology(
            rank=0, world_size=1, num_scaleup_ranks=1, num_scaleout_ranks=1, domain_start=0, local_info=None
        )

    local_info: Optional[LocalScaleUpInfo] = None
    local_err = ""
    try:
        local_info = query_local_scaleup_info(user_dev_id=user_dev_id, cann_root=cann_root)
    except Exception as exc:
        local_err = str(exc)

    payload = (
        (local_info.instance_id, local_info.plane_id, local_info.eid_hex, local_info.is_mesh, local_err)
        if local_info is not None
        else ("", "", "", False, local_err)
    )
    gathered = [None] * world_size
    dist.all_gather_object(gathered, payload, group=group)

    errors = [f"rank {r}: {item[4]}" for r, item in enumerate(gathered) if item[4]]
    if errors:
        raise RuntimeError("Scale-up topology discovery failed: " + "; ".join(errors))

    peer_infos = [
        LocalScaleUpInfo(instance_id=item[0], plane_id=item[1], eid_hex=item[2], is_mesh=bool(item[3]))
        for item in gathered
    ]
    num_scaleout, num_scaleup = infer_scaleup_domain(peer_infos)
    domain_start = (rank // num_scaleup) * num_scaleup
    return ScaleUpTopology(
        rank=rank,
        world_size=world_size,
        num_scaleup_ranks=num_scaleup,
        num_scaleout_ranks=num_scaleout,
        domain_start=domain_start,
        local_info=peer_infos[rank],
        use_mesh_scaleup=peer_infos[rank].is_mesh,
    )


def _get_hccl_comm_name(group, rank_idx: int) -> str:
    import torch

    if group is None:
        raise RuntimeError("HCCL UBMEM fallback requires a torch.distributed ProcessGroup")
    backend = group._get_backend(torch.device("npu"))
    if not hasattr(backend, "get_hccl_comm_name"):
        raise RuntimeError("L0 mesh UBMEM fallback requires an HCCL-backed ProcessGroup")
    name = str(backend.get_hccl_comm_name(rank_idx))
    if not name:
        raise RuntimeError("HCCL backend returned an empty communicator name")
    return name


class UbMemDomain:
    """Self-contained Ascend 950 symmetric UBMEM domain over CANN HCOMM/HCCL.

    Allocates one contiguous 2 MiB-aligned device buffer per rank, registers it
    with CANN ``COMM_PROTOCOL_UB_MEM``, wires peer-to-peer UBMEM channels across
    the rank's scale-up block, and publishes device-side ``peer_ptrs`` for
    one-sided AIV MTE2 remote reads.
    """

    def __init__(
        self,
        num_bytes: int,
        group=None,
        *,
        prefer_huge1g_page: bool = True,
        timeout_secs: int = 120,
        mem_tag: Optional[str] = None,
        user_dev_id: Optional[int] = None,
        cann_root: Optional[str] = None,
        path_mode: Optional[int] = None,
        comm_backend: Optional[str] = None,
    ) -> None:
        import torch
        import torch.distributed as dist

        num_bytes_int = int(num_bytes)
        if num_bytes_int <= 0 or num_bytes_int > _UINT64_MAX or num_bytes_int % ALLOCATION_ALIGNMENT != 0:
            raise ValueError(
                f"num_bytes must be a positive multiple of {ALLOCATION_ALIGNMENT} within uint64 range, got {num_bytes}"
            )
        timeout_int = int(timeout_secs)
        if timeout_int <= 0 or timeout_int > _INT32_MAX:
            raise ValueError(f"timeout_secs must be in [1, {_INT32_MAX}], got {timeout_secs}")

        self.group = group
        self.cann_root = str(find_cann_root(cann_root))
        self.path_mode = resolve_ubmem_path_mode(path_mode)
        requested_backend = resolve_ubmem_backend(comm_backend)
        self._lib = load_ubmem_runtime(self.cann_root)
        self.user_dev_id = int(torch.npu.current_device()) if user_dev_id is None else int(user_dev_id)
        with _npu_device_guard(self.user_dev_id):
            self.device_info = query_device_info(self.user_dev_id, self.cann_root)
            self.topology = discover_scaleup_topology(group, user_dev_id=self.user_dev_id, cann_root=self.cann_root)
        self.num_bytes = int(num_bytes)
        self._destroy_lock = threading.Lock()
        self._usable = True
        self._destroyed = False
        self._ready = False
        self._peers_connected = False
        self._barrier_done = False
        self._post_sync_done = False
        self._warned_non_collective = False
        self._ctx = ctypes.c_void_p(0)
        self._base_ptr = ctypes.c_void_p(0)
        self.used_huge1g_page = False
        self.peer_ptrs: Tuple[int, ...] = ()
        self.peer_ptrs_dev: int = 0
        self.error_status_dev: int = 0

        num_su = self.topology.num_scaleup_ranks
        if num_su == 1:
            self.comm_backend = "single"
        elif requested_backend == "hccl" or (requested_backend == "auto" and self.topology.use_mesh_scaleup):
            self.comm_backend = "hccl"
        else:
            if self.topology.use_mesh_scaleup:
                raise ValueError(
                    "Direct HCOMM UBMEM backend is unsupported on L0 mesh platforms; use comm_backend='auto' or 'hccl'"
                )
            self.comm_backend = "hcomm"

        if self.comm_backend == "hccl" and os.environ.get("HCCL_OP_EXPANSION_MODE", "").upper() == "AIV":
            warnings.warn(
                "HCCL_OP_EXPANSION_MODE=AIV is set on an HCCL/L0-mesh UBMEM path; "
                "unset it if HCCL initialization or barrier triggers Local Access Error(0x02).",
                RuntimeWarning,
                stacklevel=2,
            )

        if mem_tag is None:
            if group is not None and self.topology.world_size > 1:
                tag_obj = [f"deepep_ubmem_{uuid.uuid4().hex[:12]}"] if self.topology.rank == 0 else [None]
                root_src = dist.get_global_rank(group, 0) if hasattr(dist, "get_global_rank") else 0
                with _npu_device_guard(self.user_dev_id):
                    dist.broadcast_object_list(tag_obj, src=root_src, group=group)
                mem_tag = str(tag_obj[0])
            else:
                mem_tag = f"deepep_ubmem_{uuid.uuid4().hex[:12]}"
        self.mem_tag = mem_tag

        try:
            with _npu_device_guard(self.user_dev_id):
                used_1g = ctypes.c_int32(0)
                rc = self._lib.deepep_ubmem_malloc(
                    ctypes.c_uint64(self.num_bytes),
                    ctypes.c_int32(1 if prefer_huge1g_page else 0),
                    ctypes.byref(used_1g),
                    ctypes.byref(self._base_ptr),
                )
                _check_rc(self._lib, rc, "deepep_ubmem_malloc")
                self.used_huge1g_page = bool(used_1g.value)

                desc_size = int(self._lib.deepep_ubmem_endpoint_desc_size())
                ep_buf = ctypes.create_string_buffer(desc_size)
                ep_len = ctypes.c_uint32(desc_size)
                port = ctypes.c_uint16(0)
                skip_hcomm_ep = self.comm_backend != "hcomm"
                eid_buf = None
                if not skip_hcomm_ep:
                    if self.topology.local_info is None:
                        raise RuntimeError("HCOMM backend requires discovered local Scale-Up topology info")
                    eid_buf = ctypes.create_string_buffer(self.topology.local_info.eid_bytes, _EID_BYTES_LEN)

                rc = self._lib.deepep_ubmem_create_domain(
                    ctypes.c_int32(self.user_dev_id),
                    self._base_ptr,
                    ctypes.c_uint64(self.num_bytes),
                    self.mem_tag.encode("ascii"),
                    eid_buf,
                    ctypes.c_int32(1 if skip_hcomm_ep else 0),
                    ep_buf,
                    ctypes.byref(ep_len),
                    ctypes.byref(port),
                    ctypes.byref(self._ctx),
                )
                _check_rc(self._lib, rc, "deepep_ubmem_create_domain")

                peer_ptrs_out = (ctypes.c_uint64 * num_su)()
                path_mode_arg = -1 if self.path_mode is None else int(self.path_mode)
                if self.comm_backend == "single":
                    rc = self._lib.deepep_ubmem_connect_peers(
                        self._ctx,
                        ctypes.c_int32(self.topology.rank),
                        ctypes.c_int32(1),
                        None,
                        ctypes.c_uint32(desc_size),
                        None,
                        ctypes.c_int32(timeout_secs),
                        ctypes.c_int32(path_mode_arg),
                        peer_ptrs_out,
                    )
                    _check_rc(self._lib, rc, "deepep_ubmem_connect_peers(single)")
                elif self.comm_backend == "hccl":
                    hccl_name = _get_hccl_comm_name(group, self.topology.rank)
                    rc = self._lib.deepep_ubmem_connect_peers_hccl(
                        self._ctx,
                        hccl_name.encode("utf-8"),
                        ctypes.c_int32(self.topology.rank),
                        ctypes.c_int32(num_su),
                        ctypes.c_int32(path_mode_arg),
                        peer_ptrs_out,
                    )
                    _check_rc(self._lib, rc, "deepep_ubmem_connect_peers_hccl")
                    self._peers_connected = True
                else:
                    local_pub = (bytes(ep_buf.raw), int(port.value))
                    gathered = [None] * self.topology.world_size
                    dist.all_gather_object(gathered, local_pub, group=group)

                    start = self.topology.domain_start
                    for r in range(start, start + num_su):
                        entry = gathered[r]
                        if (
                            not isinstance(entry, tuple)
                            or len(entry) != 2
                            or not isinstance(entry[0], (bytes, bytearray))
                        ):
                            raise RuntimeError(f"Malformed HCOMM endpoint payload from rank {r}: {entry!r}")
                        if len(entry[0]) != desc_size:
                            raise RuntimeError(
                                f"HCOMM EndpointDesc ABI size mismatch on rank {r}: "
                                f"expected {desc_size} bytes, got {len(entry[0])} bytes"
                            )
                        if not (0 <= int(entry[1]) <= 0xFFFF):
                            raise RuntimeError(f"Invalid HCOMM listen port from rank {r}: {entry[1]!r}")
                    block_descs = b"".join(gathered[r][0] for r in range(start, start + num_su))
                    block_ports = (ctypes.c_uint16 * num_su)(*(gathered[r][1] for r in range(start, start + num_su)))
                    descs_buf = ctypes.create_string_buffer(block_descs, len(block_descs))

                    rc = self._lib.deepep_ubmem_connect_peers(
                        self._ctx,
                        ctypes.c_int32(self.topology.rank),
                        ctypes.c_int32(num_su),
                        descs_buf,
                        ctypes.c_uint32(desc_size),
                        block_ports,
                        ctypes.c_int32(timeout_secs),
                        ctypes.c_int32(path_mode_arg),
                        peer_ptrs_out,
                    )
                    _check_rc(self._lib, rc, "deepep_ubmem_connect_peers")
                    self._peers_connected = True

                self.peer_ptrs = tuple(int(peer_ptrs_out[i]) for i in range(num_su))
                ptrs_dev = ctypes.c_uint64(0)
                err_dev = ctypes.c_uint64(0)
                rc = self._lib.deepep_ubmem_get_device_ptrs(self._ctx, ctypes.byref(ptrs_dev), ctypes.byref(err_dev))
                _check_rc(self._lib, rc, "deepep_ubmem_get_device_ptrs")
                self.peer_ptrs_dev = int(ptrs_dev.value)
                self.error_status_dev = int(err_dev.value)

                self.barrier()
                self._ready = True
        except Exception:
            with contextlib.suppress(Exception):
                self.destroy(collective=False)
            raise

    def _get_destroy_lock(self) -> threading.Lock:
        lock = getattr(self, "_destroy_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._destroy_lock = lock
        return lock

    @property
    def base_ptr(self) -> int:
        if self._destroyed or not getattr(self, "_usable", True) or not self._base_ptr.value:
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        return int(self._base_ptr.value)

    def barrier(self) -> None:
        import torch
        import torch.distributed as dist

        with _npu_device_guard(self.user_dev_id):
            torch.npu.synchronize()
            if self.group is not None and self.topology.world_size > 1:
                dist.barrier(group=self.group)
                torch.npu.synchronize()

    def memcpy_d2d(self, dst_ptr: int, src_ptr: int, num_bytes: int, stream_ptr: int = 0) -> None:
        if self._destroyed or not getattr(self, "_usable", True):
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        nbytes = int(num_bytes)
        if nbytes < 0 or nbytes > _UINT64_MAX:
            raise ValueError(f"memcpy_d2d num_bytes out of range: {num_bytes}")
        if nbytes == 0:
            return
        dst = int(dst_ptr)
        base = self.base_ptr
        if dst < base or dst + nbytes > base + self.num_bytes:
            raise ValueError(
                f"memcpy_d2d destination [{dst:#x}, {dst + nbytes:#x}) exceeds UBMEM region "
                f"[{base:#x}, {base + self.num_bytes:#x})"
            )
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_memcpy_d2d(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(int(src_ptr)),
                ctypes.c_uint64(nbytes),
                ctypes.c_void_p(int(stream_ptr)),
            )
            _check_rc(self._lib, rc, "deepep_ubmem_memcpy_d2d")

    def check_device_error(self, *, clear: bool = True) -> int:
        if self._destroyed or not getattr(self, "_usable", True):
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        code = ctypes.c_int32(0)
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_check_error(self._ctx, ctypes.c_int32(1 if clear else 0), ctypes.byref(code))
            _check_rc(self._lib, rc, "deepep_ubmem_check_error")
        return int(code.value)

    def flush_l2(self) -> None:
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_flush_l2()
            _check_rc(self._lib, rc, "deepep_ubmem_flush_l2")

    def destroy(self, *, collective: bool = True) -> None:
        with self._get_destroy_lock():
            if self._destroyed:
                return
            topo = getattr(self, "topology", None)
            is_multi_rank = topo is not None and getattr(topo, "num_scaleup_ranks", 1) > 1
            active_peers = bool(getattr(self, "_ready", False) or getattr(self, "_peers_connected", False))
            if not collective and active_peers and is_multi_rank:
                # Block local operations without setting _destroyed=True so a
                # subsequent collective destroy(collective=True) across all ranks
                # can still enter barrier() and cleanly release resources.
                self._usable = False
                if not getattr(self, "_warned_non_collective", False):
                    self._warned_non_collective = True
                    warnings.warn(
                        "Skipping non-collective release of active multi-rank UbMemDomain to prevent remote "
                        "UBMEM read hazards; call destroy(collective=True) explicitly on all ranks.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return

            self._usable = False
            needs_barrier = active_peers and not getattr(self, "_barrier_done", False)
            needs_post_sync = getattr(self, "_barrier_done", False) and not getattr(self, "_post_sync_done", True)
            if collective and (needs_barrier or needs_post_sync):
                # Record collective dist.barrier() completion separately from post-barrier
                # local npu.synchronize() so an asymmetric local sync/unregister/free
                # failure on one rank never re-enters dist.barrier() on retry and hangs.
                if needs_barrier:
                    if "barrier" in self.__dict__:
                        self.barrier()
                        self._barrier_done = True
                        self._post_sync_done = True
                        self._ready = False
                        self._peers_connected = False
                    else:
                        import torch
                        import torch.distributed as dist

                        with _npu_device_guard(self.user_dev_id):
                            torch.npu.synchronize()
                            if self.group is not None and self.topology.world_size > 1:
                                dist.barrier(group=self.group)
                            # Record immediately inside guard before device restore __exit__.
                            self._barrier_done = True
                            self._post_sync_done = False
                            self._ready = False
                            self._peers_connected = False
                if not getattr(self, "_post_sync_done", True):
                    import torch

                    with _npu_device_guard(self.user_dev_id):
                        torch.npu.synchronize()
                        self._post_sync_done = True
            elif needs_post_sync or needs_barrier:
                # Non-collective teardown of an active domain (single-rank or post-barrier
                # retry) must drain local NPU work; if synchronize() fails, warn and retain
                # handles instead of freeing UBMEM while local kernels may still be running.
                try:
                    import torch
                except ImportError:
                    torch = None
                if torch is not None:
                    npu_mod = getattr(torch, "npu", None)
                    sync_fn = getattr(npu_mod, "synchronize", None)
                    if callable(sync_fn):
                        try:
                            with _npu_device_guard(self.user_dev_id):
                                sync_fn()
                            self._post_sync_done = True
                        except Exception as exc:
                            warnings.warn(
                                f"NPU synchronize failed during non-collective destroy ({exc}); "
                                "retaining UBMEM backing.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            return

            with _npu_device_guard(self.user_dev_id):
                if bool(self._ctx):
                    destroy_ref = getattr(self._lib, "deepep_ubmem_destroy_domain_ref", None)
                    if callable(destroy_ref):
                        rc_dom = destroy_ref(ctypes.byref(self._ctx))
                    else:
                        rc_dom = self._lib.deepep_ubmem_destroy_domain(self._ctx)
                        if rc_dom is None or int(rc_dom) == 0:
                            self._ctx = _NULL_PTR
                    if rc_dom is not None and int(rc_dom) != 0:
                        # Retain _ctx and _base_ptr (and keep _destroyed=False) so a
                        # retry can re-attempt unregister and backing is never freed
                        # while still mapped.
                        if collective:
                            _check_rc(self._lib, int(rc_dom), "deepep_ubmem_destroy_domain")
                        else:
                            warnings.warn(
                                f"deepep_ubmem_destroy_domain failed (rc={rc_dom}); retaining UBMEM backing.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            return
                if bool(self._base_ptr):
                    free_ref = getattr(self._lib, "deepep_ubmem_free_ref", None)
                    if callable(free_ref):
                        rc_free = free_ref(ctypes.byref(self._base_ptr))
                    else:
                        rc_free = self._lib.deepep_ubmem_free(self._base_ptr)
                        if rc_free is None or int(rc_free) == 0:
                            self._base_ptr = _NULL_PTR
                    if rc_free is not None and int(rc_free) != 0:
                        if collective:
                            _check_rc(self._lib, int(rc_free), "deepep_ubmem_free")
                        else:
                            warnings.warn(
                                f"deepep_ubmem_free failed (rc={rc_free}); retaining base pointer.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            return

            self._ready = False
            self._peers_connected = False
            self._destroyed = True

    def __enter__(self) -> "UbMemDomain":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy(collective=(exc_type is None))

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        with contextlib.suppress(Exception):
            self.destroy(collective=False)


__all__ = [
    "ALLOCATION_ALIGNMENT",
    "AscendDeviceInfo",
    "LocalScaleUpInfo",
    "MAX_SCALEUP_RANKS",
    "MissingEngramJitCacheError",
    "ScaleUpTopology",
    "UbMemDomain",
    "align_up",
    "build_or_load_cached_so",
    "cann_arch_paths",
    "cann_asc_include_dir",
    "canonical_fingerprint",
    "discover_scaleup_topology",
    "engram_source_dir",
    "find_bisheng",
    "find_cann_root",
    "get_engram_jit_cache_dir",
    "infer_scaleup_domain",
    "is_engram_jit_disabled",
    "load_ubmem_runtime",
    "parse_local_topology_json",
    "query_device_info",
    "query_local_scaleup_info",
    "resolve_ubmem_backend",
    "resolve_ubmem_path_mode",
    "toolchain_identity",
    "_resolve_host_cxx",
]
