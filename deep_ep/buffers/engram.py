"""Ascend 950 Engram distributed UBMEM buffer aligned with upstream DeepEP API.

Compiles and launches ``csrc/engram/engram_fetch.hpp`` with CANN ``bisheng``
over :class:`deep_ep.buffers._ubmem.UbMemDomain` while preserving upstream
``EngramBuffer`` input/output signatures and per-layer hook semantics.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple
import warnings

from ._ubmem import (
    ALLOCATION_ALIGNMENT,
    MAX_SCALEUP_RANKS,
    UbMemDomain,
    _npu_device_guard,
    _resolve_host_cxx,
    align_up,
    build_or_load_cached_so,
    cann_arch_paths,
    cann_asc_include_dir,
    canonical_fingerprint,
    engram_source_dir,
    find_bisheng,
    find_cann_root,
    query_device_info,
    toolchain_identity,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

try:
    import torch as _torch_mod

    _DEFAULT_DTYPE: Any = _torch_mod.bfloat16
except ImportError:  # pragma: no cover - host environments without torch
    _DEFAULT_DTYPE = None

UB_ALIGNMENT_BYTES = 32
SF_PACK_BYTES = 2
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1
_MIN_UB_BYTES_FOR_8_STAGES = 64 * 1024
_COMPILED_FETCH_KERNELS: dict[str, ctypes.CDLL] = {}
_FETCH_COMPILE_LOCK = Lock()
_LOADED_PYBIND_EXTS: dict[str, Any] = {}
_PYBIND_COMPILE_LOCK = Lock()


def _kernel_dir() -> Path:
    return engram_source_dir()


def _accept_legacy_storage_size(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        if "num_rdma_storage_size" in kwargs:
            if "num_rdma_storage_bytes" in kwargs:
                raise TypeError("Specify only one of num_rdma_storage_bytes and num_rdma_storage_size")
            kwargs["num_rdma_storage_bytes"] = kwargs.pop("num_rdma_storage_size")
        return init(self, *args, **kwargs)

    return wrapper


def _resolve_num_vec_cores(device_vec_cores: int) -> int:
    raw = os.environ.get("DEEPEP_ENGRAM_NUM_VEC_CORES", "").strip()
    if not raw:
        return int(device_vec_cores)
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"DEEPEP_ENGRAM_NUM_VEC_CORES must be a nonnegative integer, got {raw!r}") from err
    if value < 0:
        raise ValueError(f"DEEPEP_ENGRAM_NUM_VEC_CORES must be >= 0, got {value}")
    return int(device_vec_cores) if value == 0 else value


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "on", "yes"):
        return True
    if norm in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw!r}")


def _is_pybind_disabled() -> bool:
    return _parse_bool_env("DEEPEP_ENGRAM_DISABLE_PYBIND", False)


def _is_async_launch_enabled() -> bool:
    return _parse_bool_env("DEEPEP_ENGRAM_ASYNC_LAUNCH", True)


def _detect_torch_npu_sdk() -> Optional[dict[str, Any]]:
    try:
        import torch
        import torch_npu
    except ImportError:
        return None

    py_inc_raw = sysconfig.get_path("include")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    if not py_inc_raw:
        return None
    py_inc = Path(py_inc_raw)
    torch_dir = Path(torch.__file__).resolve().parent
    npu_dir = Path(torch_npu.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    npu_inc = npu_dir / "include"
    torch_lib = torch_dir / "lib"
    npu_lib = npu_dir / "lib"
    if not (
        (py_inc / "Python.h").is_file()
        and (torch_inc / "torch" / "extension.h").is_file()
        and torch_api_inc.is_dir()
        and (npu_inc / "torch_npu" / "csrc" / "core" / "npu" / "NPUStream.h").is_file()
        and (torch_lib / "libtorch_python.so").is_file()
        and (npu_lib / "libtorch_npu.so").is_file()
    ):
        return None

    pybind11_inc: Optional[Path] = None
    if not (torch_inc / "pybind11" / "pybind11.h").is_file():
        try:
            import pybind11

            cand = Path(pybind11.get_include())
            if (cand / "pybind11" / "pybind11.h").is_file():
                pybind11_inc = cand
            else:
                return None
        except ImportError:
            return None

    cxx11_abi = int(bool(getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", True)))
    return {
        "py_inc": py_inc,
        "ext_suffix": str(ext_suffix),
        "torch_inc": torch_inc,
        "torch_api_inc": torch_api_inc,
        "torch_lib": torch_lib,
        "npu_inc": npu_inc,
        "npu_lib": npu_lib,
        "pybind11_inc": pybind11_inc,
        "torch_ver": str(getattr(torch, "__version__", "")),
        "torch_npu_ver": str(getattr(torch_npu, "__version__", "")),
        "cxx11_abi": cxx11_abi,
        "has_op_command": (npu_inc / "torch_npu" / "csrc" / "framework" / "OpCommand.h").is_file(),
        "has_npu_sync": (npu_inc / "torch_npu" / "csrc" / "core" / "npu" / "NPUFunctions.h").is_file(),
    }


def _pybind_fingerprint_payload(
    *,
    cann_root: Path,
    src_bytes: bytes,
    sdk: dict[str, Any],
    compiler: Optional[Path] = None,
) -> dict[str, Any]:
    return {
        "component": "engram_pybind_ext",
        "version": 1,
        "machine": platform.machine(),
        "py_version": sys.version.split()[0],
        "ext_suffix": sdk["ext_suffix"],
        "torch_version": sdk["torch_ver"],
        "torch_npu_version": sdk["torch_npu_ver"],
        "cxx11_abi": sdk["cxx11_abi"],
        "has_op_command": bool(sdk["has_op_command"]),
        "has_npu_sync": bool(sdk.get("has_npu_sync", False)),
        "cann_root": str(cann_root),
        "toolchain": toolchain_identity(cann_root, compiler),
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def load_engram_pybind_ext(cann_root: Optional[str] = None) -> Any:
    """JIT-compile (or load from disk cache) ``_deepep_engram_ext`` if torch_npu SDK exists."""
    if _is_pybind_disabled():
        return None
    sdk = _detect_torch_npu_sdk()
    if sdk is None:
        return None
    src_path = _kernel_dir() / "engram_pybind.cpp"
    if not src_path.is_file():
        return None

    cann = find_cann_root(cann_root)
    cxx_path = _resolve_host_cxx()
    inc_dir, lib_dir = cann_arch_paths(cann)
    src_bytes = src_path.read_bytes()
    payload = _pybind_fingerprint_payload(cann_root=cann, src_bytes=src_bytes, sdk=sdk, compiler=cxx_path)
    fallback_payload = _pybind_fingerprint_payload(cann_root=cann, src_bytes=src_bytes, sdk=sdk, compiler=None)
    cache_key = canonical_fingerprint(payload)
    mod = _LOADED_PYBIND_EXTS.get(cache_key)
    if mod is not None:
        return mod

    with _PYBIND_COMPILE_LOCK:
        mod = _LOADED_PYBIND_EXTS.get(cache_key)
        if mod is not None:
            return mod

        def _compile(stage_dir: Path, out_path: Path) -> None:
            if cxx_path is None:
                raise RuntimeError("Building DeepEP Engram pybind11 extension requires g++ or c++")
            cmd = [
                str(cxx_path),
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-fPIC",
                "-shared",
                f"-D_GLIBCXX_USE_CXX11_ABI={sdk['cxx11_abi']}",
                "-DTORCH_EXTENSION_NAME=_deepep_engram_ext",
                f"-I{sdk['py_inc']}",
                f"-I{sdk['torch_inc']}",
                f"-I{sdk['torch_api_inc']}",
                f"-I{sdk['npu_inc']}",
                f"-I{inc_dir}",
                f"-I{inc_dir / 'acl'}",
            ]
            if sdk["pybind11_inc"] is not None:
                cmd.append(f"-I{sdk['pybind11_inc']}")
            cmd.extend(
                [
                    str(src_path),
                    "-o",
                    str(out_path),
                    f"-L{sdk['torch_lib']}",
                    f"-L{sdk['npu_lib']}",
                    f"-L{lib_dir}",
                    "-ltorch",
                    "-ltorch_cpu",
                    "-ltorch_python",
                    "-lc10",
                    "-ltorch_npu",
                    "-lascendcl",
                    f"-Wl,-rpath,{sdk['torch_lib']}",
                    f"-Wl,-rpath,{sdk['npu_lib']}",
                    f"-Wl,-rpath,{lib_dir}",
                ]
            )
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            (stage_dir / "build.log").write_text(
                f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}\n",
                encoding="utf-8",
            )
            if res.returncode != 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Failed to compile DeepEP Engram pybind11 extension:\n"
                    f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )

        so_path = build_or_load_cached_so(
            namespace="engram_pybind",
            fingerprint_payload=payload,
            fallback_fingerprint_payload=fallback_payload,
            allow_fallback_lookup=(cxx_path is None),
            output_filename=f"_deepep_engram_ext{sdk['ext_suffix']}",
            entry_points=("PyInit__deepep_engram_ext",),
            compile_fn=_compile,
        )
        spec = importlib.util.spec_from_file_location("_deepep_engram_ext", str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _LOADED_PYBIND_EXTS[cache_key] = mod
        return mod


def _make_bf16_hook(tensor):
    return lambda: tensor


def _make_fp8_hook(tensor, sf_tensor):
    return lambda: (tensor, sf_tensor)


def compute_mte_stages(num_hidden_bytes: int, num_sf_packs: int, ub_bytes: int) -> int:
    """Compute the template ``kNumMTEStages`` matching the Ascend 950 UB budget."""
    if num_hidden_bytes <= 0 or num_sf_packs < 0 or ub_bytes <= 0:
        raise ValueError("num_hidden_bytes and ub_bytes must be > 0, num_sf_packs >= 0")
    stage_bytes = align_up(num_hidden_bytes, UB_ALIGNMENT_BYTES) + align_up(
        num_sf_packs * SF_PACK_BYTES, UB_ALIGNMENT_BYTES
    )
    # engram_fetch.hpp assumes >= 64 KiB UB when kNumMTEStages == 8.
    max_stages = 8 if ub_bytes >= _MIN_UB_BYTES_FOR_8_STAGES else 7
    stages = min(max_stages, ub_bytes // stage_bytes)
    if stages <= 0:
        raise ValueError(f"Single entry UB footprint ({stage_bytes} B) exceeds available UB ({ub_bytes} B)")
    return int(stages)


def _host_cxx_standard_includes() -> Tuple[str, ...]:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return ()
    env = dict(os.environ)
    for key in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CXXFLAGS"):
        env.pop(key, None)
    try:
        out = subprocess.check_output(
            [cxx, "-E", "-x", "c++", "-v", "-"],
            input="",
            text=True,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=30,
        )
    except Exception:
        return ()
    block = out.split("#include <...> search starts here:", 1)[-1].split("End of search list.", 1)[0]
    dirs = [Path(line.strip()) for line in block.splitlines() if line.strip().startswith("/")]
    std = [p for p in dirs if (p / "cstdint").is_file() or (p / "bits/c++config.h").is_file()]
    extra = [p for p in dirs if p.name == "backward" and p.parent in std]
    return tuple(str(p) for p in dict.fromkeys(std + extra))


def _render_launcher_source(
    num_scaleup_ranks: int,
    num_hidden_bytes: int,
    num_sf_packs: int,
    num_entries_per_token: int,
    num_max_tokens: int,
    num_vec_cores: int,
    num_mte_stages: int,
    num_entries_per_layer: Tuple[int, ...],
) -> str:
    entries_csv = ", ".join(str(x) for x in num_entries_per_layer)
    return (
        "#include <acl/acl_rt.h>\n"
        "#include <cstdint>\n"
        '#include "engram_fetch.hpp"\n\n'
        'extern "C" int32_t deepep_launch_engram_fetch(\n'
        "    void* storage,\n"
        "    void* fetched,\n"
        "    int32_t* indices,\n"
        "    int64_t sym_base_addr,\n"
        "    const uint64_t* scaleup_peer_ptrs,\n"
        "    int32_t* error_status,\n"
        "    int16_t* sf,\n"
        "    int16_t* fetched_sf,\n"
        "    int64_t sf_token_stride,\n"
        "    int64_t sf_hidden_stride,\n"
        "    int64_t sf_layer_stride,\n"
        "    int32_t num_tokens,\n"
        "    int32_t rank_idx,\n"
        "    void* stream) {\n"
        "    // Isolate immediate kernel launch submission errors on this thread.\n"
        "    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);\n"
        f"    deepep::engram::engram_fetch_impl<{num_scaleup_ranks}, {num_hidden_bytes}, "
        f"{num_sf_packs}, {num_entries_per_token}, {num_max_tokens}, {num_vec_cores}, "
        f"{num_mte_stages}, {entries_csv}>\n"
        f"        <<<{num_vec_cores}, nullptr, static_cast<aclrtStream>(stream)>>>(\n"
        "            storage,\n"
        "            fetched,\n"
        "            indices,\n"
        "            sym_base_addr,\n"
        "            scaleup_peer_ptrs,\n"
        "            error_status,\n"
        "            sf,\n"
        "            fetched_sf,\n"
        "            sf_token_stride,\n"
        "            sf_hidden_stride,\n"
        "            sf_layer_stride,\n"
        "            num_tokens,\n"
        "            rank_idx);\n"
        "    return static_cast<int32_t>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));\n"
        "}\n"
    )


def _bind_launcher_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.deepep_launch_engram_fetch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.deepep_launch_engram_fetch.restype = ctypes.c_int32
    return lib


def _kernel_fingerprint_payload(
    *,
    cann_root: Path,
    npu_arch: str,
    header_bytes: bytes,
    wrapper_src: str,
    compiler: Optional[Path] = None,
) -> dict[str, Any]:
    return {
        "component": "engram_fetch_kernel",
        "version": 2,
        "machine": platform.machine(),
        "cann_root": str(cann_root),
        "npu_arch": npu_arch,
        "toolchain": toolchain_identity(cann_root, compiler),
        "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
        "wrapper_sha256": hashlib.sha256(wrapper_src.encode("utf-8")).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _check_positive_int32(name: str, value: int, *, upper: int = _INT32_MAX) -> int:
    v = int(value)
    if v <= 0 or v > upper:
        raise ValueError(f"{name} must be in [1, {upper}], got {value}")
    return v


_MAX_DEFAULT_UB_BYTES = 196608  # Conservative 192 KiB hardware UB ceiling when device query is unavailable


def _resolve_ub_budget_cap(cann: Path, user_dev_id: Optional[int] = None) -> int:
    try:
        info = query_device_info(user_dev_id=user_dev_id, cann_root=str(cann))
        if info.ub_bytes > 0:
            return int(info.ub_bytes)
    except Exception:
        pass
    return _MAX_DEFAULT_UB_BYTES


def compile_engram_fetch_kernel(
    *,
    num_scaleup_ranks: int,
    num_hidden_bytes: int,
    num_sf_packs: int,
    num_entries_per_token: int,
    num_max_tokens: int,
    num_vec_cores: int,
    num_mte_stages: int,
    num_entries_per_layer: Sequence[int],
    cann_root: Optional[str] = None,
    npu_arch: str = "dav-3510",
) -> ctypes.CDLL:
    """Compile (or load from disk cache) the standalone ``engram_fetch`` shared object."""
    n_su = _check_positive_int32("num_scaleup_ranks", num_scaleup_ranks, upper=MAX_SCALEUP_RANKS)
    n_hb = _check_positive_int32("num_hidden_bytes", num_hidden_bytes)
    n_sf = int(num_sf_packs)
    if n_sf < 0 or n_sf > _INT32_MAX:
        raise ValueError(f"num_sf_packs must be in [0, {_INT32_MAX}], got {num_sf_packs}")
    n_ept = _check_positive_int32("num_entries_per_token", num_entries_per_token)
    n_mt = _check_positive_int32("num_max_tokens", num_max_tokens)
    n_vc = _check_positive_int32("num_vec_cores", num_vec_cores)
    n_ms = _check_positive_int32("num_mte_stages", num_mte_stages, upper=8)
    entries_tuple = tuple(_check_positive_int32("num_entries_per_layer", x) for x in num_entries_per_layer)
    if not entries_tuple:
        raise ValueError("num_entries_per_layer must be non-empty")
    if n_mt * n_ept + max(1, n_ms - 1) * n_vc > _INT32_MAX:
        raise ValueError("num_max_tokens * num_entries_per_token + prefetch exceeds int32 range")

    cann = find_cann_root(cann_root)
    entry_ub_bytes = align_up(n_hb, UB_ALIGNMENT_BYTES) + align_up(n_sf * SF_PACK_BYTES, UB_ALIGNMENT_BYTES)
    ub_cap = _resolve_ub_budget_cap(cann)
    if n_ms * entry_ub_bytes > ub_cap:
        raise ValueError(
            f"Requested num_mte_stages * entry_ub_bytes ({n_ms} * {entry_ub_bytes} = {n_ms * entry_ub_bytes} B) "
            f"exceeds device UB capacity ({ub_cap} B)"
        )
    if n_ms == 8 and ub_cap < 64 * 1024:
        raise ValueError(f"num_mte_stages=8 requires at least 65536 B UB capacity, got {ub_cap} B")

    try:
        bisheng_path: Optional[Path] = find_bisheng(cann)
    except (FileNotFoundError, RuntimeError):
        bisheng_path = None

    kdir = _kernel_dir()
    header_bytes = (kdir / "engram_fetch.hpp").read_bytes()
    wrapper_src = _render_launcher_source(
        num_scaleup_ranks=n_su,
        num_hidden_bytes=n_hb,
        num_sf_packs=n_sf,
        num_entries_per_token=n_ept,
        num_max_tokens=n_mt,
        num_vec_cores=n_vc,
        num_mte_stages=n_ms,
        num_entries_per_layer=entries_tuple,
    )
    payload = _kernel_fingerprint_payload(
        cann_root=cann,
        npu_arch=npu_arch,
        header_bytes=header_bytes,
        wrapper_src=wrapper_src,
        compiler=bisheng_path,
    )
    fallback_payload = _kernel_fingerprint_payload(
        cann_root=cann,
        npu_arch=npu_arch,
        header_bytes=header_bytes,
        wrapper_src=wrapper_src,
        compiler=None,
    )
    cache_key = canonical_fingerprint(payload)
    lib = _COMPILED_FETCH_KERNELS.get(cache_key)
    if lib is not None:
        return lib

    with _FETCH_COMPILE_LOCK:
        lib = _COMPILED_FETCH_KERNELS.get(cache_key)
        if lib is not None:
            return lib

        def _compile(stage_dir: Path, out_path: Path) -> None:
            bisheng = bisheng_path if bisheng_path is not None else find_bisheng(cann)
            inc_dir, lib_dir = cann_arch_paths(cann)
            asc_inc = cann_asc_include_dir(cann)
            std_includes = _host_cxx_standard_includes()

            with tempfile.TemporaryDirectory(prefix="engram_build_") as tmp_dir:
                tmp = Path(tmp_dir)
                src_file = tmp / "engram_fetch_launch.asc"
                obj_file = tmp / "engram_fetch_launch.o"
                src_file.write_text(wrapper_src, encoding="utf-8")

                compile_cmd = [
                    str(bisheng),
                    "--asc-aicore-lang",
                    f"--npu-arch={npu_arch}",
                    "-std=c++17",
                    "-O3",
                    "-DNDEBUG",
                    "-fPIC",
                    f"-I{kdir}",
                    f"-I{asc_inc}",
                    f"-I{inc_dir}",
                    f"-I{inc_dir / 'acl'}",
                    *(f"-I{p}" for p in std_includes),
                    "-c",
                    str(src_file),
                    "-o",
                    str(obj_file),
                ]
                c_res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
                log_chunks = [
                    f"compile_cmd: {' '.join(compile_cmd)}\nstdout:\n{c_res.stdout}\nstderr:\n{c_res.stderr}\n"
                ]
                if c_res.returncode != 0:
                    (stage_dir / "build.log").write_text("\n".join(log_chunks), encoding="utf-8")
                    raise RuntimeError(
                        "bisheng compile failed for engram_fetch:\n"
                        f"cmd: {' '.join(compile_cmd)}\n"
                        f"stdout:\n{c_res.stdout}\nstderr:\n{c_res.stderr}"
                    )

                link_cmd = [
                    str(bisheng),
                    f"--npu-arch={npu_arch}",
                    "-shared",
                    str(obj_file),
                    "-o",
                    str(out_path),
                    f"-L{lib_dir}",
                    "-lruntime",
                    "-lascendcl",
                    f"-Wl,-rpath,{lib_dir}",
                ]
                l_res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
                log_chunks.append(f"link_cmd: {' '.join(link_cmd)}\nstdout:\n{l_res.stdout}\nstderr:\n{l_res.stderr}\n")
                (stage_dir / "build.log").write_text("\n".join(log_chunks), encoding="utf-8")
                if l_res.returncode != 0:
                    out_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        "bisheng link failed for engram_fetch:\n"
                        f"cmd: {' '.join(link_cmd)}\n"
                        f"stdout:\n{l_res.stdout}\nstderr:\n{l_res.stderr}"
                    )

        so_path = build_or_load_cached_so(
            namespace="engram_fetch",
            fingerprint_payload=payload,
            fallback_fingerprint_payload=fallback_payload,
            allow_fallback_lookup=(bisheng_path is None),
            output_filename="libdeepep_engram_fetch.so",
            entry_points=("deepep_launch_engram_fetch",),
            compile_fn=_compile,
        )
        lib = _bind_launcher_symbols(ctypes.CDLL(str(so_path)))
        _COMPILED_FETCH_KERNELS[cache_key] = lib
        return lib


def engram_fetch_reference(
    global_storages: Sequence,
    indices,
    *,
    global_sfs: Optional[Sequence] = None,
    use_tma_aligned_col_major_sf: bool = True,
    initial_fetched: Optional[Sequence] = None,
    initial_fetched_sf: Optional[Sequence] = None,
):
    """Exact CPU/PyTorch reference for ``engram_fetch`` (0-ULP bitwise golden).

    ``global_storages[l]`` has shape ``[total_entries_l, hidden]``.
    ``indices`` has shape ``[num_layers, num_tokens, entries_per_token]`` (int32),
    where negative indices are holes that leave existing output slots untouched.
    """
    import torch

    idx_cpu = indices.detach().to(device="cpu", dtype=torch.int64)
    if idx_cpu.dim() != 3:
        raise ValueError("indices must have shape [num_layers, num_tokens, entries_per_token]")
    num_layers, num_tokens, entries_per_token = (int(d) for d in idx_cpu.shape)
    if len(global_storages) != num_layers:
        raise ValueError("global_storages length must match indices.size(0)")
    use_fp8 = global_sfs is not None
    if use_fp8 and len(global_sfs) != num_layers:
        raise ValueError("global_sfs length must match indices.size(0)")

    fetched_list = []
    sf_list = [] if use_fp8 else None

    for layer_idx in range(num_layers):
        st = global_storages[layer_idx].detach().cpu()
        hidden = int(st.size(1))
        st_u8 = st.view(torch.uint8)
        elem_bytes = st.element_size()

        if initial_fetched is not None:
            out_u8 = (
                initial_fetched[layer_idx]
                .detach()
                .cpu()
                .clone()
                .view(torch.uint8)
                .reshape(num_tokens, entries_per_token, hidden * elem_bytes)
            )
        else:
            out_u8 = torch.zeros((num_tokens, entries_per_token, hidden * elem_bytes), dtype=torch.uint8)

        idx_l = idx_cpu[layer_idx]
        valid = idx_l >= 0
        if valid.any():
            gathered = st_u8[idx_l[valid]]
            out_u8[valid] = gathered

        out_layer = out_u8.reshape(num_tokens, entries_per_token * hidden * elem_bytes).view(st.dtype)
        fetched_list.append(out_layer.reshape(num_tokens, entries_per_token * hidden))

        if use_fp8:
            raw_sf = global_sfs[layer_idx].detach().cpu().contiguous()
            if raw_sf.element_size() != SF_PACK_BYTES:
                raise ValueError(f"global_sfs[{layer_idx}] must have 2-byte elements, got {raw_sf.dtype}")
            sf_tbl = raw_sf.view(torch.int16)
            num_sf_packs = int(sf_tbl.size(1))
            sf_token_stride = 1 if use_tma_aligned_col_major_sf else entries_per_token * num_sf_packs
            sf_hidden_stride = num_tokens if use_tma_aligned_col_major_sf else 1
            backing = torch.zeros(num_tokens * entries_per_token * num_sf_packs, dtype=torch.int16)
            sf_view = backing.as_strided(
                (num_tokens, entries_per_token * num_sf_packs),
                (sf_token_stride, sf_hidden_stride),
            )
            if initial_fetched_sf is not None:
                init_sf = initial_fetched_sf[layer_idx].detach().cpu()
                if init_sf.element_size() != SF_PACK_BYTES:
                    raise ValueError(f"initial_fetched_sf[{layer_idx}] must have 2-byte elements, got {init_sf.dtype}")
                sf_view.copy_(init_sf.contiguous().view(torch.int16))
            sf_3d = sf_view.as_strided(
                (num_tokens, entries_per_token, num_sf_packs),
                (sf_token_stride, num_sf_packs * sf_hidden_stride, sf_hidden_stride),
            )
            if valid.any():
                sf_3d[valid] = sf_tbl[idx_l[valid]]
            sf_list.append(sf_view)

    return fetched_list, sf_list


def _check_tensor_on_domain_device(tensor, expected_dev_id: int, label: str) -> None:
    if tensor.device.type != "npu":
        raise ValueError(f"{label} must be an NPU tensor, got device={tensor.device}")
    dev_idx = getattr(tensor.device, "index", None)
    if dev_idx is not None and int(dev_idx) != int(expected_dev_id):
        raise ValueError(f"{label} device npu:{dev_idx} does not match EngramBuffer device npu:{expected_dev_id}")


class EngramBuffer:
    """Engram receive buffer and NPU storage shards in CANN UBMEM memory.

    Preserves the exact upstream DeepEP-Ascend ``EngramBuffer`` input/output
    parameter contract while using the standalone CANN HCOMM/HCCL UBMEM runtime
    and Ascend 950 ``engram_fetch`` kernel.

    Stream usage:
        All operations run on the current stream.
    """

    @_accept_legacy_storage_size
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_gpu_bytes: int,
        num_rdma_storage_bytes: int,
        use_cpu_rdma_storage: bool,
        num_allocated_qps: int,
        qp_depth: int,
        restrict_rd_atomic: bool = False,
        allow_hybrid_mode: bool = True,
        sl_idx: Optional[int] = None,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        use_huge1g_page: bool = True,
    ) -> None:
        """Allocate receive and storage regions using the upstream size arguments.

        ``num_rdma_storage_size`` is accepted as a legacy keyword alias for
        ``num_rdma_storage_bytes``.

        CPU storage and explicit QP configuration are unsupported on Ascend;
        use ``get_theoretical_config()`` to obtain the backend defaults.
        """
        import torch
        import torch.distributed as dist

        if use_cpu_rdma_storage:
            raise NotImplementedError("CPU Engram storage is not implemented on Ascend")
        if sl_idx is not None or num_allocated_qps != 0 or qp_depth != 0 or restrict_rd_atomic:
            raise NotImplementedError("RDMA service levels and QP configuration are not implemented on Ascend")
        alignment = ALLOCATION_ALIGNMENT
        gpu_bytes = int(num_gpu_bytes)
        rdma_bytes = int(num_rdma_storage_bytes)
        timeout_s = int(num_gpu_timeout_secs)
        if gpu_bytes <= 0 or gpu_bytes % alignment != 0:
            raise ValueError(f"num_gpu_bytes must be a positive multiple of {alignment}, got {num_gpu_bytes}")
        if rdma_bytes <= 0 or rdma_bytes % alignment != 0:
            raise ValueError(
                f"num_rdma_storage_bytes must be a positive multiple of {alignment}, got {num_rdma_storage_bytes}"
            )
        if gpu_bytes + rdma_bytes > _UINT64_MAX:
            raise ValueError("num_gpu_bytes + num_rdma_storage_bytes exceeds uint64 range")
        if timeout_s <= 0 or timeout_s > _INT32_MAX:
            raise ValueError(f"num_gpu_timeout_secs must be in [1, {_INT32_MAX}], got {num_gpu_timeout_secs}")
        if group is None:
            raise ValueError("group must be an initialized torch.distributed.ProcessGroup")

        self.group = group
        self.rank_idx = dist.get_rank(group=group)
        self.num_ranks = dist.get_world_size(group=group)
        self.num_gpu_bytes = gpu_bytes
        self.num_rdma_storage_bytes = rdma_bytes
        self.use_cpu_rdma_storage = False
        self.allow_hybrid_mode = bool(allow_hybrid_mode)
        self.num_allocated_qps = 0
        self.explicitly_destroy = bool(explicitly_destroy)
        self._destroyed = True
        self._domain: Optional[UbMemDomain] = None

        # One contiguous symmetric UBMEM region matching upstream layout:
        # [0, num_rdma_storage_bytes) -> per-rank storage shards
        # [num_rdma_storage_bytes, num_rdma_storage_bytes + num_recv_bytes) -> receive buffer
        # [num_rdma_storage_bytes + num_recv_bytes, ...) -> per-rank SF shards
        self._domain = UbMemDomain(
            self.num_rdma_storage_bytes + self.num_gpu_bytes,
            group=group,
            prefer_huge1g_page=use_huge1g_page,
            timeout_secs=timeout_s,
        )
        self._state_lock = threading.RLock()
        self._op_drained = threading.Condition(self._state_lock)
        self._destroy_lock = threading.Lock()
        self._closing = False
        self._reconfiguring = False
        self._active_ops = 0
        self._op_thread_counts: dict[int, int] = {}
        self._pending_close_fetchers: List[Any] = []
        self._config_gen = 0
        self._destroyed = False
        self.num_scaleout_ranks, self.num_scaleup_ranks = self.get_logical_domain_size()
        self.scaleout_rank_idx = self.rank_idx // self.num_scaleup_ranks
        self.scaleup_rank_idx = self.rank_idx % self.num_scaleup_ranks
        self.num_rdma_ranks, self.num_nvlink_ranks = self.get_physical_domain_size()

        self._configured = False
        self._num_entries_per_layer: Tuple[int, ...] = ()
        self._hidden = 0
        self._elem_size = 0
        self._dtype = None
        self._num_max_tokens = 0
        self._num_entries_per_token = 0
        self._num_sf_packs = 0
        self._num_recv_bytes = 0
        self._recv_ptr = 0
        self._recv_buf = None
        self._pybind_ext: Any = None
        self._fast_fetcher: Any = None
        self._cached_launcher_key: Optional[tuple] = None
        self._cached_launcher: Optional[ctypes.CDLL] = None

        with _npu_device_guard(self._domain.user_dev_id):
            torch.npu.synchronize()
            dist.barrier(group=group)
            torch.npu.synchronize()

    def _ensure_lifecycle_state(self) -> Tuple[threading.RLock, threading.Condition, threading.Lock]:
        state_lock = getattr(self, "_state_lock", None)
        if state_lock is None:
            state_lock = threading.RLock()
            self._state_lock = state_lock
        op_drained = getattr(self, "_op_drained", None)
        if op_drained is None:
            op_drained = threading.Condition(state_lock)
            self._op_drained = op_drained
        destroy_lock = getattr(self, "_destroy_lock", None)
        if destroy_lock is None:
            destroy_lock = threading.Lock()
            self._destroy_lock = destroy_lock
        if not hasattr(self, "_closing"):
            self._closing = False
        if not hasattr(self, "_reconfiguring"):
            self._reconfiguring = False
        if not hasattr(self, "_active_ops"):
            self._active_ops = 0
        if not hasattr(self, "_op_thread_counts"):
            self._op_thread_counts = {}
        if not hasattr(self, "_pending_close_fetchers"):
            self._pending_close_fetchers = []
        if not hasattr(self, "_config_gen"):
            self._config_gen = 0
        return state_lock, op_drained, destroy_lock

    @contextlib.contextmanager
    def _enter_op(self):
        state_lock, op_drained, _ = self._ensure_lifecycle_state()
        tid = threading.get_ident()
        with state_lock:
            if self._destroyed or self._domain is None or self._closing or self._reconfiguring:
                raise RuntimeError("EngramBuffer has been destroyed, is closing, or is reconfiguring")
            # Update per-thread map before _active_ops so an allocation failure
            # cannot leave _active_ops permanently incremented.
            self._op_thread_counts[tid] = self._op_thread_counts.get(tid, 0) + 1
            self._active_ops += 1
            domain = self._domain
            gen = self._config_gen
        try:
            yield domain, gen
        finally:
            with state_lock:
                self._active_ops -= 1
                rem = self._op_thread_counts.get(tid, 1) - 1
                if rem <= 0:
                    self._op_thread_counts.pop(tid, None)
                else:
                    self._op_thread_counts[tid] = rem
                if self._active_ops == 0:
                    op_drained.notify_all()

    def _require_alive(self) -> UbMemDomain:
        if self._destroyed or self._domain is None or getattr(self, "_closing", False):
            raise RuntimeError("EngramBuffer has been destroyed")
        return self._domain

    def barrier(self) -> None:
        self._require_alive().barrier()

    def get_comm_stream(self):
        import torch

        domain = self._require_alive()
        dev = torch.device(f"npu:{domain.user_dev_id}")
        try:
            return torch.npu.current_stream(dev)
        except TypeError:
            with _npu_device_guard(domain.user_dev_id):
                return torch.npu.current_stream()

    def get_physical_domain_size(self) -> Tuple[int, int]:
        topo = self._require_alive().topology
        return topo.num_scaleout_ranks, topo.num_scaleup_ranks

    def get_logical_domain_size(self) -> Tuple[int, int]:
        topo = self._require_alive().topology
        return topo.num_scaleout_ranks, topo.num_scaleup_ranks

    def get_error_status(self) -> Optional[List[int]]:
        with self._enter_op() as (domain, _gen):
            if getattr(self, "_fast_fetcher", None) is not None:
                import torch

                with _npu_device_guard(domain.user_dev_id):
                    torch.npu.synchronize()
            code = domain.check_device_error(clear=False)
            return [code] if code != 0 else None

    def clear_error_status(self) -> None:
        with self._enter_op() as (domain, _gen):
            if getattr(self, "_fast_fetcher", None) is not None:
                import torch

                with _npu_device_guard(domain.user_dev_id):
                    torch.npu.synchronize()
            domain.check_device_error(clear=True)

    @staticmethod
    def _close_fast_fetcher_obj(fast: Any, domain: Optional[UbMemDomain]) -> None:
        if fast is not None:
            close_fn = getattr(fast, "close", None)
            if callable(close_fn):
                close_fn()
            if domain is not None:
                with contextlib.suppress(Exception), _npu_device_guard(domain.user_dev_id):
                    import torch

                    torch.npu.synchronize()

    def _close_pending_fetchers(self, domain: Optional[UbMemDomain]) -> None:
        state_lock, _, _ = self._ensure_lifecycle_state()
        while True:
            with state_lock:
                if not self._pending_close_fetchers:
                    return
                # Peek without popping until close() succeeds so a KeyboardInterrupt
                # during wait/close never discards an unclosed fast fetcher.
                pending = self._pending_close_fetchers[0]
            self._close_fast_fetcher_obj(pending, domain)
            with state_lock:
                if self._pending_close_fetchers and self._pending_close_fetchers[0] is pending:
                    self._pending_close_fetchers.pop(0)

    def _is_current_thread_in_op(self, tid: int) -> bool:
        if self._op_thread_counts.get(tid, 0) > 0:
            return True
        fast = getattr(self, "_fast_fetcher", None)
        if fast is not None:
            chk = getattr(fast, "is_active_on_current_thread", None)
            if callable(chk) and chk():
                return True
        for pending in getattr(self, "_pending_close_fetchers", ()):
            chk = getattr(pending, "is_active_on_current_thread", None)
            if callable(chk) and chk():
                return True
        return False

    def destroy(self) -> None:
        if not self.explicitly_destroy:
            raise RuntimeError("EngramBuffer.destroy() requires explicitly_destroy=True")
        state_lock, op_drained, destroy_lock = self._ensure_lifecycle_state()
        tid = threading.get_ident()
        with state_lock:
            if self._is_current_thread_in_op(tid):
                raise RuntimeError("Cannot call EngramBuffer.destroy() re-entrantly from an active operation")
        with destroy_lock:
            with state_lock:
                if self._destroyed:
                    return
                if self._reconfiguring:
                    raise RuntimeError("Cannot destroy EngramBuffer while set_config() is in progress")
                if self._is_current_thread_in_op(tid):
                    raise RuntimeError("Cannot call EngramBuffer.destroy() re-entrantly from an active operation")
                # Block new fetches/writes/reconfigs and stash any active fast fetcher
                # in _pending_close_fetchers before waiting so an interrupted wait can
                # never skip closing it on a subsequent retry.
                self._closing = True
                self._config_gen += 1
                old_fast = getattr(self, "_fast_fetcher", None)
                if old_fast is not None:
                    self._pending_close_fetchers.append(old_fast)
                    self._fast_fetcher = None
                while self._active_ops > 0:
                    op_drained.wait()
                domain = self._domain

            self._close_pending_fetchers(domain)
            # Keep self._domain and self._destroyed=False until domain.destroy()
            # succeeds so failed teardown can be retried without leaking UBMEM.
            if domain is not None:
                domain.destroy(collective=True)

            with state_lock:
                self._destroyed = True
                self._configured = False
                self._pybind_ext = None
                self._cached_launcher_key = None
                self._cached_launcher = None
                self._recv_buf = None
                self._recv_ptr = 0
                self._num_recv_bytes = 0
                self._domain = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        if getattr(self, "_destroyed", True):
            return
        domain = getattr(self, "_domain", None)
        pending = list(getattr(self, "_pending_close_fetchers", ()))
        old_fast = getattr(self, "_fast_fetcher", None)
        if old_fast is not None:
            pending.append(old_fast)
        self._fast_fetcher = None
        self._closing = True
        for fast in pending:
            with contextlib.suppress(Exception):
                self._close_fast_fetcher_obj(fast, domain)
        if hasattr(self, "_pending_close_fetchers"):
            self._pending_close_fetchers.clear()
        if getattr(self, "explicitly_destroy", False):
            warnings.warn(
                "EngramBuffer constructed with explicitly_destroy=True was not destroyed; "
                "call buffer.destroy() before exit.",
                RuntimeWarning,
                stacklevel=1,
            )
            return
        with contextlib.suppress(Exception):
            if domain is not None:
                # UbMemDomain.destroy(collective=False) safely frees single-rank
                # domains and retains/warns on active multi-rank domains so remote
                # readers are never disrupted by asynchronous GC.
                domain.destroy(collective=False)
        if domain is None or getattr(domain, "_destroyed", False):
            self._destroyed = True
            self._configured = False
            self._pybind_ext = None
            self._domain = None
            self._recv_buf = None
            self._recv_ptr = 0
            self._num_recv_bytes = 0

    @staticmethod
    def get_storage_size_hint(
        group: dist.ProcessGroup,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = _DEFAULT_DTYPE,
        num_sf_packs: int = 0,
    ) -> Tuple[int, int]:
        """Return allocation-aligned receive/SF and per-rank storage sizes."""
        import torch

        del group
        if dtype is None:
            dtype = torch.bfloat16
        if not num_entries_per_layer:
            raise ValueError("num_entries_per_layer must be non-empty")
        entries = [_check_positive_int32("num_entries_per_layer", x) for x in num_entries_per_layer]
        hidden_i = _check_positive_int32("hidden", hidden)
        max_tok_i = _check_positive_int32("num_max_tokens", num_max_tokens)
        ept_i = _check_positive_int32("num_entries_per_token", num_entries_per_token)
        sf_i = int(num_sf_packs)
        if sf_i < 0 or sf_i > _INT32_MAX:
            raise ValueError(f"num_sf_packs must be in [0, {_INT32_MAX}], got {num_sf_packs}")
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(f"Unsupported Engram dtype: {dtype}; expected bfloat16 or float8_e4m3fn")
        if (dtype == torch.float8_e4m3fn) != (sf_i > 0):
            raise ValueError("FP8 requires num_sf_packs > 0, and BF16 requires num_sf_packs == 0")
        if hidden_i * dtype.itemsize > _INT32_MAX:
            raise ValueError("hidden * dtype.itemsize exceeds int32 range")
        if max_tok_i * ept_i > _INT32_MAX:
            raise ValueError("num_max_tokens * num_entries_per_token exceeds int32 range")
        alignment = ALLOCATION_ALIGNMENT
        num_recv_bytes = len(entries) * max_tok_i * ept_i * hidden_i * dtype.itemsize
        num_sf_bytes = sum(entries) * sf_i * torch.int16.itemsize
        num_storage_bytes = sum(entries) * hidden_i * dtype.itemsize
        gpu_aligned = align_up(num_recv_bytes + num_sf_bytes, alignment)
        storage_aligned = align_up(num_storage_bytes, alignment)
        if gpu_aligned + storage_aligned > _UINT64_MAX:
            raise ValueError("Total required Engram UBMEM bytes exceed uint64 range")
        return gpu_aligned, storage_aligned

    @staticmethod
    def get_theoretical_config(
        group: dist.ProcessGroup,
        num_layers: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        num_max_read_requests_per_qp: int = 16,
    ) -> Tuple[int, int, bool]:
        """Return ``(0, 0, False)`` for Ascend's automatic backend configuration."""
        del group, num_layers, num_max_tokens, num_entries_per_token, num_max_read_requests_per_qp
        return 0, 0, False

    def set_config(
        self,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = _DEFAULT_DTYPE,
        num_sf_packs: int = 0,
    ) -> None:
        """Configure local storage shards and the maximum fetch geometry."""
        import torch

        state_lock, op_drained, _ = self._ensure_lifecycle_state()
        tid = threading.get_ident()
        with state_lock:
            if self._destroyed or self._domain is None or self._closing:
                raise RuntimeError("EngramBuffer has been destroyed")
            if self._reconfiguring:
                raise RuntimeError("Concurrent EngramBuffer.set_config() is not allowed")
            if self._is_current_thread_in_op(tid):
                raise RuntimeError("Cannot call EngramBuffer.set_config() re-entrantly from an active operation")
            self._reconfiguring = True
            domain = self._domain

        try:
            if dtype is None:
                dtype = torch.bfloat16
            self.get_storage_size_hint(
                self.group,
                num_entries_per_layer,
                hidden,
                num_max_tokens,
                num_entries_per_token,
                dtype,
                num_sf_packs,
            )
            entries = tuple(int(x) for x in num_entries_per_layer)
            elem_size = int(dtype.itemsize)
            for layer_idx, n_entries in enumerate(entries):
                if self.num_ranks * n_entries > _INT32_MAX:
                    raise ValueError(
                        f"Layer {layer_idx} global entry count ({self.num_ranks} * {n_entries}) "
                        f"exceeds non-negative int32 index range ({_INT32_MAX})"
                    )
            num_vec_cores = _resolve_num_vec_cores(domain.device_info.vec_cores)
            if int(num_max_tokens) * int(num_entries_per_token) + 7 * max(1, num_vec_cores) > _INT32_MAX:
                raise ValueError("num_max_tokens * num_entries_per_token + prefetch exceeds int32 range")
            total_entries = sum(entries)
            num_storage_bytes = total_entries * int(hidden) * elem_size
            num_recv_bytes = len(entries) * int(num_max_tokens) * int(num_entries_per_token) * int(hidden) * elem_size
            num_sf_bytes = total_entries * int(num_sf_packs) * SF_PACK_BYTES
            if num_recv_bytes + num_sf_bytes > self.num_gpu_bytes:
                raise ValueError(
                    f"Configured recv+SF bytes ({num_recv_bytes + num_sf_bytes}) exceed num_gpu_bytes ({self.num_gpu_bytes})"
                )
            if num_storage_bytes > self.num_rdma_storage_bytes:
                raise ValueError(
                    f"Configured storage bytes ({num_storage_bytes}) exceed num_rdma_storage_bytes "
                    f"({self.num_rdma_storage_bytes})"
                )

            with _npu_device_guard(domain.user_dev_id):
                ext = None
                cann_dir = getattr(domain, "cann_root", None)
                npu_mod = getattr(torch, "npu", None)
                if (
                    cann_dir
                    and Path(cann_dir).is_dir()
                    and npu_mod is not None
                    and hasattr(npu_mod, "is_initialized")
                    and npu_mod.is_initialized()
                ):
                    ext = load_engram_pybind_ext(cann_dir)

                if ext is not None:
                    recv_ptr = domain.base_ptr + self.num_rdma_storage_bytes
                    new_recv_buf = ext.make_ubmem_recv_tensor(
                        recv_ptr,
                        len(entries),
                        int(num_max_tokens),
                        int(num_entries_per_token) * int(hidden),
                        int(num_sf_packs) > 0,
                        int(domain.user_dev_id),
                        domain,
                    )
                else:
                    new_recv_buf = torch.empty(
                        (len(entries), int(num_max_tokens), int(num_entries_per_token) * int(hidden)),
                        dtype=dtype,
                        device=torch.device(f"npu:{domain.user_dev_id}"),
                    )
                    recv_ptr = int(new_recv_buf.data_ptr())

            with state_lock:
                self._config_gen += 1
                old_fast = getattr(self, "_fast_fetcher", None)
                if old_fast is not None:
                    self._pending_close_fetchers.append(old_fast)
                    self._fast_fetcher = None
                while self._active_ops > 0:
                    op_drained.wait()

            self._close_pending_fetchers(domain)
            domain.barrier()

            with state_lock:
                self._num_entries_per_layer = entries
                self._hidden = int(hidden)
                self._elem_size = elem_size
                self._dtype = dtype
                self._num_max_tokens = int(num_max_tokens)
                self._num_entries_per_token = int(num_entries_per_token)
                self._num_sf_packs = int(num_sf_packs)
                self._num_recv_bytes = num_recv_bytes
                self._recv_ptr = recv_ptr
                self._recv_buf = new_recv_buf
                self._pybind_ext = ext
                self._fast_fetcher = None
                self._cached_launcher_key = None
                self._cached_launcher = None
                self._configured = True
        finally:
            with state_lock:
                self._reconfiguring = False
                op_drained.notify_all()

    def write(
        self,
        storages: List[torch.Tensor],
        sfs: Optional[List[torch.Tensor]] = None,
    ) -> None:
        """Copy local storage and each rank's shard of the replicated SF tables."""
        with self._enter_op() as (domain, _gen):
            if not self._configured:
                raise RuntimeError("Call set_config() before write()")
            num_layers = len(self._num_entries_per_layer)
            if num_layers <= 0 or len(storages) != num_layers:
                raise ValueError(f"Expected {num_layers} storage tensors, got {len(storages)}")
            use_fp8 = self._num_sf_packs > 0
            if (sfs is not None) != use_fp8:
                raise ValueError("sfs must be provided if and only if FP8 mode (num_sf_packs > 0) is configured")

            # Validate all inputs before any collective barrier or D2D copy.
            total_storage_bytes = 0
            for layer_idx, storage in enumerate(storages):
                n_entries = self._num_entries_per_layer[layer_idx]
                _check_tensor_on_domain_device(storage, domain.user_dev_id, f"storages[{layer_idx}]")
                if (
                    storage.dim() != 2
                    or int(storage.size(0)) != n_entries
                    or int(storage.size(1)) != self._hidden
                    or storage.dtype != self._dtype
                    or not storage.is_contiguous()
                ):
                    raise ValueError(
                        f"storages[{layer_idx}] must be contiguous NPU {self._dtype} with shape "
                        f"[{n_entries}, {self._hidden}]"
                    )
                total_storage_bytes += int(storage.nbytes)
            if total_storage_bytes > self.num_rdma_storage_bytes:
                raise ValueError(
                    f"Total storage write ({total_storage_bytes} B) exceeds num_rdma_storage_bytes "
                    f"({self.num_rdma_storage_bytes} B)"
                )

            sf_slices: List[Tuple[int, int]] = []
            if use_fp8:
                if sfs is None or len(sfs) != num_layers:
                    raise ValueError(f"Expected {num_layers} SF tensors, got {0 if sfs is None else len(sfs)}")
                total_sf_bytes = 0
                for layer_idx, sf in enumerate(sfs):
                    n_entries = self._num_entries_per_layer[layer_idx]
                    _check_tensor_on_domain_device(sf, domain.user_dev_id, f"sfs[{layer_idx}]")
                    if (
                        sf.dim() != 2
                        or int(sf.size(1)) != self._num_sf_packs
                        or sf.element_size() != SF_PACK_BYTES
                        or not sf.is_contiguous()
                    ):
                        raise ValueError(
                            f"sfs[{layer_idx}] must be contiguous NPU 2-byte tensor with {self._num_sf_packs} columns"
                        )
                    rows = int(sf.size(0))
                    shard_bytes = n_entries * self._num_sf_packs * SF_PACK_BYTES
                    if rows == self.num_ranks * n_entries:
                        src_ptr = int(sf.data_ptr()) + self.rank_idx * shard_bytes
                    elif rows == n_entries:
                        src_ptr = int(sf.data_ptr())
                    else:
                        raise ValueError(
                            f"sfs[{layer_idx}].size(0) must be {self.num_ranks * n_entries} (replicated) "
                            f"or {n_entries} (local), got {rows}"
                        )
                    total_sf_bytes += shard_bytes
                    sf_slices.append((src_ptr, shard_bytes))
                if self._num_recv_bytes + total_sf_bytes > self.num_gpu_bytes:
                    raise ValueError(
                        f"Total recv+SF bytes ({self._num_recv_bytes + total_sf_bytes} B) exceed "
                        f"num_gpu_bytes ({self.num_gpu_bytes} B)"
                    )

            domain.barrier()
            dst_ptr = domain.base_ptr
            for storage in storages:
                nbytes = int(storage.nbytes)
                domain.memcpy_d2d(dst_ptr, int(storage.data_ptr()), nbytes)
                dst_ptr += nbytes

            if use_fp8:
                sf_dst = domain.base_ptr + self.num_rdma_storage_bytes + self._num_recv_bytes
                for src_ptr, shard_bytes in sf_slices:
                    domain.memcpy_d2d(sf_dst, src_ptr, shard_bytes)
                    sf_dst += shard_bytes

            domain.barrier()

    def _get_or_compile_launcher(self, domain: UbMemDomain) -> ctypes.CDLL:
        num_hidden_bytes = self._hidden * self._elem_size
        num_mte_stages = compute_mte_stages(num_hidden_bytes, self._num_sf_packs, domain.device_info.ub_bytes)
        num_vec_cores = _resolve_num_vec_cores(domain.device_info.vec_cores)
        launcher_key = (
            self.num_scaleup_ranks,
            num_hidden_bytes,
            self._num_sf_packs,
            self._num_entries_per_token,
            self._num_max_tokens,
            num_vec_cores,
            num_mte_stages,
            self._num_entries_per_layer,
            domain.cann_root,
        )
        if self._cached_launcher is not None and self._cached_launcher_key == launcher_key:
            return self._cached_launcher
        with _npu_device_guard(domain.user_dev_id):
            launcher = compile_engram_fetch_kernel(
                num_scaleup_ranks=self.num_scaleup_ranks,
                num_hidden_bytes=num_hidden_bytes,
                num_sf_packs=self._num_sf_packs,
                num_entries_per_token=self._num_entries_per_token,
                num_max_tokens=self._num_max_tokens,
                num_vec_cores=num_vec_cores,
                num_mte_stages=num_mte_stages,
                num_entries_per_layer=self._num_entries_per_layer,
                cann_root=domain.cann_root,
            )
        self._cached_launcher_key = launcher_key
        self._cached_launcher = launcher
        return launcher

    def fetch(
        self,
        indices: torch.Tensor,
        num_qps: int = 0,
        use_tma_aligned_col_major_sf: bool = True,
    ) -> List[Callable]:
        """Fetch all layers and return one result hook per layer.

        ``indices`` is int32 with shape ``[num_layers, num_tokens, num_entries_per_token]``.
        SF output can be column-major; Ascend does not add CUDA TMA padding.
        """
        if num_qps != 0:
            raise NotImplementedError("Explicit QP counts are not implemented on Ascend")
        fast = getattr(self, "_fast_fetcher", None)
        if (
            fast is not None
            and not getattr(self, "_closing", False)
            and not getattr(self, "_reconfiguring", False)
            and not getattr(self, "_destroyed", False)
        ):
            return fast.fetch(indices, bool(use_tma_aligned_col_major_sf))

        import torch

        state_lock, _, _ = self._ensure_lifecycle_state()
        with self._enter_op() as (domain, gen):
            fast = getattr(self, "_fast_fetcher", None)
            if fast is not None:
                return fast.fetch(indices, bool(use_tma_aligned_col_major_sf))

            if not self._configured or self._recv_buf is None:
                raise RuntimeError("Call set_config() before fetch()")
            if indices.dim() != 3 or indices.dtype != torch.int32:
                raise ValueError(f"indices must be a 3D int32 tensor, got dim={indices.dim()} dtype={indices.dtype}")
            if not indices.is_contiguous():
                raise ValueError("indices must be a contiguous NPU tensor")
            _check_tensor_on_domain_device(indices, domain.user_dev_id, "indices")

            num_layers, num_tokens, entries_per_token = (int(d) for d in indices.shape)
            if num_layers != len(self._num_entries_per_layer):
                raise ValueError(f"indices.size(0)={num_layers} does not match configured layers")
            if not (0 <= num_tokens <= self._num_max_tokens):
                raise ValueError(f"indices.size(1)={num_tokens} exceeds num_max_tokens={self._num_max_tokens}")
            if entries_per_token != self._num_entries_per_token:
                raise ValueError(
                    f"indices.size(2)={entries_per_token} does not match configured entries_per_token="
                    f"{self._num_entries_per_token}"
                )

            ext = getattr(self, "_pybind_ext", None)
            if ext is not None and num_tokens > 0:
                launcher = self._get_or_compile_launcher(domain)
                fn_ptr = ctypes.cast(launcher.deepep_launch_engram_fetch, ctypes.c_void_p).value
                if not fn_ptr:
                    raise RuntimeError("Failed to resolve deepep_launch_engram_fetch symbol address")
                sf_ptr = (
                    domain.base_ptr + self.num_rdma_storage_bytes + self._num_recv_bytes if self._num_sf_packs else 0
                )
                candidate = ext.EngramFastFetcher(
                    int(fn_ptr),
                    int(domain.base_ptr),
                    int(self._recv_ptr),
                    int(domain.base_ptr),
                    int(domain.peer_ptrs_dev),
                    int(domain.error_status_dev),
                    int(sf_ptr),
                    num_layers,
                    self._num_max_tokens,
                    self._num_entries_per_token,
                    self._hidden,
                    self._elem_size,
                    self._num_sf_packs,
                    int(self.rank_idx),
                    int(domain.user_dev_id),
                    _is_async_launch_enabled(),
                    (domain, launcher),
                )
                discard_candidate = False
                with state_lock:
                    if self._destroyed or self._closing or self._reconfiguring or self._config_gen != gen:
                        discard_candidate = True
                        published = None
                    elif self._fast_fetcher is not None:
                        discard_candidate = True
                        published = self._fast_fetcher
                    else:
                        self._fast_fetcher = candidate
                        published = candidate
                if discard_candidate:
                    self._close_fast_fetcher_obj(candidate, domain)
                if published is None:
                    raise RuntimeError("EngramBuffer was closed or reconfigured during fetch()")
                return published.fetch(indices, bool(use_tma_aligned_col_major_sf))

            device = indices.device
            use_fp8 = self._num_sf_packs > 0
            recv_buf = self._recv_buf
            fetched_views = [recv_buf[layer_idx, :num_tokens] for layer_idx in range(num_layers)]

            sf_views = None
            sf_ptr = 0
            fetched_sf_ptr = 0
            sf_token_stride = 0
            sf_hidden_stride = 0
            sf_layer_stride = 0
            with _npu_device_guard(domain.user_dev_id):
                if use_fp8:
                    sf_token_stride = 1 if use_tma_aligned_col_major_sf else entries_per_token * self._num_sf_packs
                    sf_hidden_stride = num_tokens if use_tma_aligned_col_major_sf else 1
                    sf_layer_stride = num_tokens * entries_per_token * self._num_sf_packs
                    sf_backing = torch.empty((num_layers, sf_layer_stride), dtype=torch.int16, device=device)
                    sf_views = [
                        sf_backing[layer_idx].as_strided(
                            (num_tokens, entries_per_token * self._num_sf_packs),
                            (sf_token_stride, sf_hidden_stride),
                        )
                        for layer_idx in range(num_layers)
                    ]
                    sf_ptr = domain.base_ptr + self.num_rdma_storage_bytes + self._num_recv_bytes
                    fetched_sf_ptr = int(sf_backing.data_ptr())

                if num_tokens > 0:
                    launcher = self._get_or_compile_launcher(domain)
                    stream_ptr = int(torch.npu.current_stream(device).npu_stream)
                    rc = launcher.deepep_launch_engram_fetch(
                        ctypes.c_void_p(domain.base_ptr),
                        ctypes.c_void_p(self._recv_ptr),
                        ctypes.c_void_p(int(indices.data_ptr())),
                        ctypes.c_int64(domain.base_ptr),
                        ctypes.c_void_p(domain.peer_ptrs_dev),
                        ctypes.c_void_p(domain.error_status_dev),
                        ctypes.c_void_p(sf_ptr),
                        ctypes.c_void_p(fetched_sf_ptr),
                        ctypes.c_int64(sf_token_stride),
                        ctypes.c_int64(sf_hidden_stride),
                        ctypes.c_int64(sf_layer_stride),
                        ctypes.c_int32(num_tokens),
                        ctypes.c_int32(self.rank_idx),
                        ctypes.c_void_p(stream_ptr),
                    )
                    if rc != 0:
                        raise RuntimeError(f"deepep_launch_engram_fetch returned error code {rc}")

            if use_fp8:
                if sf_views is None:
                    raise RuntimeError("Internal error: missing FP8 SF output views")
                return [_make_fp8_hook(fetched_views[i], sf_views[i]) for i in range(num_layers)]
            return [_make_bf16_hook(fetched_views[i]) for i in range(num_layers)]


__all__ = [
    "EngramBuffer",
    "SF_PACK_BYTES",
    "UB_ALIGNMENT_BYTES",
    "compile_engram_fetch_kernel",
    "compute_mte_stages",
    "engram_fetch_reference",
    "load_engram_pybind_ext",
]
