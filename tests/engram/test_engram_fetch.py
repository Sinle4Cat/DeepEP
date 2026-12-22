"""Host unit tests for DeepEP's Ascend950 UBMEM EngramBuffer implementation."""

from __future__ import annotations

import ctypes
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from deep_ep.buffers import _ubmem as ubmem_mod
from deep_ep.buffers import engram as engram_mod
from deep_ep.buffers._ubmem import (
    ALLOCATION_ALIGNMENT,
    LocalScaleUpInfo,
    MissingEngramJitCacheError,
    UbMemDomain,
    align_up,
    build_or_load_cached_so,
    find_bisheng,
    infer_scaleup_domain,
    parse_local_topology_json,
    resolve_ubmem_backend,
    resolve_ubmem_path_mode,
)
from deep_ep.buffers.engram import (
    EngramBuffer,
    compute_mte_stages,
    engram_fetch_reference,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_topo_json(phy_id: int, instance_id: str, plane_id: str, eid_hex: str) -> str:
    return json.dumps(
        {
            "rank_list": [
                {
                    "device_id": str(phy_id),
                    "level_list": [
                        {"net_layer": 0, "net_type": "MESH", "net_instance_id": "local"},
                        {
                            "net_layer": 1,
                            "net_type": "CLOS",
                            "net_instance_id": instance_id,
                            "rank_addr_list": [{"plane_id": plane_id, "addr_type": "EID", "addr": eid_hex}],
                        },
                    ],
                }
            ]
        }
    )


def test_engram_sources_use_deepep_namespace_and_cmake_install():
    kernel = (ROOT / "csrc/engram/engram_fetch.hpp").read_text(encoding="utf-8")
    runtime = (ROOT / "csrc/engram/ubmem_runtime.cpp").read_text(encoding="utf-8")
    pybind_src = (ROOT / "csrc/engram/engram_pybind.cpp").read_text(encoding="utf-8")
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

    assert "namespace deepep::engram" in kernel
    assert "flashinfer" not in kernel.lower()
    assert "deepep_ubmem_create_domain" in runtime
    assert "fi_ubmem_" not in runtime
    assert "flashinfer" not in runtime.lower()
    assert "namespace deepep::engram" in pybind_src
    assert "PYBIND11_MODULE(_deepep_engram_ext" in pybind_src
    assert "flashinfer" not in pybind_src.lower()
    assert "csrc/engram/engram_fetch.hpp" in cmake
    assert "csrc/engram/ubmem_runtime.cpp" in cmake
    assert "csrc/engram/engram_pybind.cpp" in cmake
    assert "DESTINATION _engram_src" in cmake


def test_upstream_engram_buffer_signatures_match_verbatim():
    init_sig = inspect.signature(EngramBuffer.__init__)
    assert list(init_sig.parameters) == [
        "self",
        "group",
        "num_gpu_bytes",
        "num_rdma_storage_bytes",
        "use_cpu_rdma_storage",
        "num_allocated_qps",
        "qp_depth",
        "restrict_rd_atomic",
        "allow_hybrid_mode",
        "sl_idx",
        "num_gpu_timeout_secs",
        "explicitly_destroy",
        "use_huge1g_page",
    ]
    assert init_sig.parameters["restrict_rd_atomic"].default is False
    assert init_sig.parameters["allow_hybrid_mode"].default is True
    assert init_sig.parameters["sl_idx"].default is None
    assert init_sig.parameters["num_gpu_timeout_secs"].default == 100
    assert init_sig.parameters["explicitly_destroy"].default is False
    assert init_sig.parameters["use_huge1g_page"].kind == inspect.Parameter.KEYWORD_ONLY
    assert init_sig.parameters["use_huge1g_page"].default is True

    hint_sig = inspect.signature(EngramBuffer.get_storage_size_hint)
    assert list(hint_sig.parameters) == [
        "group",
        "num_entries_per_layer",
        "hidden",
        "num_max_tokens",
        "num_entries_per_token",
        "dtype",
        "num_sf_packs",
    ]
    assert hint_sig.parameters["num_sf_packs"].default == 0

    cfg_sig = inspect.signature(EngramBuffer.get_theoretical_config)
    assert list(cfg_sig.parameters) == [
        "group",
        "num_layers",
        "num_max_tokens",
        "num_entries_per_token",
        "num_max_read_requests_per_qp",
    ]
    assert cfg_sig.parameters["num_max_read_requests_per_qp"].default == 16
    assert EngramBuffer.get_theoretical_config(None, 2, 384, 24) == (0, 0, False)

    set_sig = inspect.signature(EngramBuffer.set_config)
    assert list(set_sig.parameters) == [
        "self",
        "num_entries_per_layer",
        "hidden",
        "num_max_tokens",
        "num_entries_per_token",
        "dtype",
        "num_sf_packs",
    ]
    assert set_sig.parameters["num_sf_packs"].default == 0

    write_sig = inspect.signature(EngramBuffer.write)
    assert list(write_sig.parameters) == ["self", "storages", "sfs"]
    assert write_sig.parameters["sfs"].default is None

    fetch_sig = inspect.signature(EngramBuffer.fetch)
    assert list(fetch_sig.parameters) == ["self", "indices", "num_qps", "use_tma_aligned_col_major_sf"]
    assert fetch_sig.parameters["num_qps"].default == 0
    assert fetch_sig.parameters["use_tma_aligned_col_major_sf"].default is True

    destroy_sig = inspect.signature(EngramBuffer.destroy)
    assert list(destroy_sig.parameters) == ["self"]


def test_upstream_constructor_guards_and_legacy_alias():
    with pytest.raises(TypeError, match="num_rdma_storage_bytes"):
        EngramBuffer(
            None,
            ALLOCATION_ALIGNMENT,
            num_rdma_storage_bytes=ALLOCATION_ALIGNMENT,
            num_rdma_storage_size=ALLOCATION_ALIGNMENT,
            use_cpu_rdma_storage=False,
            num_allocated_qps=0,
            qp_depth=0,
        )

    pytest.importorskip("torch")
    with pytest.raises(NotImplementedError, match="CPU Engram storage"):
        EngramBuffer(None, ALLOCATION_ALIGNMENT, ALLOCATION_ALIGNMENT, True, 0, 0)
    with pytest.raises(NotImplementedError, match="RDMA service levels"):
        EngramBuffer(None, ALLOCATION_ALIGNMENT, ALLOCATION_ALIGNMENT, False, 1, 0)
    with pytest.raises(NotImplementedError, match="RDMA service levels"):
        EngramBuffer(None, ALLOCATION_ALIGNMENT, ALLOCATION_ALIGNMENT, False, 0, 16)
    with pytest.raises(NotImplementedError, match="RDMA service levels"):
        EngramBuffer(None, ALLOCATION_ALIGNMENT, ALLOCATION_ALIGNMENT, False, 0, 0, restrict_rd_atomic=True)
    with pytest.raises(NotImplementedError, match="RDMA service levels"):
        EngramBuffer(None, ALLOCATION_ALIGNMENT, ALLOCATION_ALIGNMENT, False, 0, 0, sl_idx=3)
    with pytest.raises(NotImplementedError, match="Explicit QP counts"):
        EngramBuffer.fetch(object(), None, num_qps=2)


def test_import_deep_ep_remains_untouched_and_metadata_only():
    code = """
import importlib.abc, sys
class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torch_npu', 'numpy', 'mpi4py'} or fullname == 'deep_ep._C':
            raise AssertionError('Unexpected import: ' + fullname)
sys.meta_path.insert(0, BlockFramework())
import deep_ep
assert 'deep_ep.buffers.engram' not in sys.modules
assert 'torch' not in sys.modules and 'deep_ep._C' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    result = subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_wheel_engram_src_fallback_and_bisheng_discovery(monkeypatch, tmp_path):
    fake_pkg = tmp_path / "site-packages" / "deep_ep"
    bundled = fake_pkg / "_engram_src"
    bundled.mkdir(parents=True)
    (bundled / "ubmem_runtime.cpp").write_text("// stub\n", encoding="utf-8")
    (bundled / "engram_fetch.hpp").write_text("// stub\n", encoding="utf-8")

    monkeypatch.setattr(ubmem_mod, "_REPO_ROOT", tmp_path / "no-checkout")
    monkeypatch.setattr(ubmem_mod, "_PACKAGE_ROOT", fake_pkg)
    assert ubmem_mod.engram_source_dir() == bundled
    assert ubmem_mod._ubmem_source_path() == bundled / "ubmem_runtime.cpp"
    assert engram_mod._kernel_dir() == bundled

    cann93 = tmp_path / "cann93"
    (cann93 / "bin").mkdir(parents=True)
    (cann93 / "bin/bisheng").write_bytes(b"")
    assert find_bisheng(cann93) == cann93 / "bin/bisheng"

    cann92 = tmp_path / "cann92"
    (cann92 / "tools/bisheng_compiler/bin").mkdir(parents=True)
    (cann92 / "tools/bisheng_compiler/bin/bisheng").write_bytes(b"")
    assert find_bisheng(cann92) == cann92 / "tools/bisheng_compiler/bin/bisheng"


def test_disk_jit_cache_atomic_build_hit_corruption_and_disable(monkeypatch, tmp_path):
    cache_root = tmp_path / "jit-cache"
    monkeypatch.setenv("DEEPEP_ENGRAM_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("DEEPEP_ENGRAM_JIT_DISABLE", raising=False)
    monkeypatch.delenv("DEEPEP_JIT_DISABLE", raising=False)
    assert ubmem_mod.get_engram_jit_cache_dir() == cache_root.resolve()

    builds = []

    def fake_compile(stage_dir: Path, out_path: Path) -> None:
        builds.append(len(builds) + 1)
        (stage_dir / "build.log").write_text("ok\n", encoding="utf-8")
        out_path.write_bytes(f"artifact-{len(builds)}".encode("utf-8"))

    payload = {"component": "test", "version": 1}
    first = build_or_load_cached_so(
        namespace="unit",
        fingerprint_payload=payload,
        output_filename="libtest.so",
        entry_points=("sym_a",),
        compile_fn=fake_compile,
    )
    assert first.is_file() and first.read_bytes() == b"artifact-1"
    assert (first.parent / "manifest.json").is_file()
    assert builds == [1]

    second = build_or_load_cached_so(
        namespace="unit",
        fingerprint_payload=payload,
        output_filename="libtest.so",
        entry_points=("sym_a",),
        compile_fn=fake_compile,
    )
    assert second == first and builds == [1]

    first.write_bytes(b"corrupted")
    rebuilt = build_or_load_cached_so(
        namespace="unit",
        fingerprint_payload=payload,
        output_filename="libtest.so",
        entry_points=("sym_a",),
        compile_fn=fake_compile,
    )
    assert rebuilt == first and rebuilt.read_bytes() == b"artifact-2"
    assert builds == [1, 2]

    monkeypatch.setenv("DEEPEP_ENGRAM_JIT_DISABLE", "1")
    assert (
        build_or_load_cached_so(
            namespace="unit",
            fingerprint_payload=payload,
            output_filename="libtest.so",
            entry_points=("sym_a",),
            compile_fn=fake_compile,
        )
        == first
    )
    with pytest.raises(MissingEngramJitCacheError, match="policy=disabled"):
        build_or_load_cached_so(
            namespace="unit",
            fingerprint_payload={"component": "test", "version": 2},
            output_filename="libtest.so",
            entry_points=("sym_a",),
            compile_fn=fake_compile,
        )


def test_jit_disable_blocks_ubmem_runtime_and_kernel_compile(monkeypatch, tmp_path):
    fake_cann = tmp_path / "cann"
    (fake_cann / "include").mkdir(parents=True)
    (fake_cann / "lib64").mkdir(parents=True)
    (fake_cann / "lib64/libhcomm.so").write_bytes(b"")
    (fake_cann / "bin").mkdir(parents=True)
    (fake_cann / "bin/bisheng").write_bytes(b"")

    monkeypatch.setattr(ubmem_mod, "_LOADED_UBMEM_LIBS", {})
    monkeypatch.setattr(engram_mod, "_COMPILED_FETCH_KERNELS", {})
    monkeypatch.setenv("DEEPEP_ENGRAM_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("DEEPEP_ENGRAM_JIT_DISABLE", "1")

    with pytest.raises(MissingEngramJitCacheError, match="policy=disabled"):
        ubmem_mod.load_ubmem_runtime(cann_root=str(fake_cann))
    with pytest.raises(MissingEngramJitCacheError, match="policy=disabled"):
        engram_mod.compile_engram_fetch_kernel(
            num_scaleup_ranks=8,
            num_hidden_bytes=256,
            num_sf_packs=4,
            num_entries_per_token=24,
            num_max_tokens=384,
            num_vec_cores=56,
            num_mte_stages=8,
            num_entries_per_layer=(1024, 1536),
            cann_root=str(fake_cann),
        )


def test_parse_local_topology_json_extracts_clos_layer1():
    eid = "0123456789ABCDEF0123456789abcdef"
    raw = _make_topo_json(phy_id=5, instance_id="ubl128-pod0", plane_id="plane0", eid_hex=eid)
    info = parse_local_topology_json(raw, phy_dev_id=5)
    assert info == LocalScaleUpInfo(instance_id="ubl128-pod0", plane_id="plane0", eid_hex=eid.lower())
    assert len(info.eid_bytes) == 16

    for bad_eid in (
        " 0123456789abcdef0123456789abcd ",
        "01234567 9abcdef0123456789abcdef",
        "0123456789abcdef0123456789abcdeg",
        "0123456789abcdef",
    ):
        bad_raw = _make_topo_json(phy_id=5, instance_id="ubl128-pod0", plane_id="plane0", eid_hex=bad_eid)
        with pytest.raises(RuntimeError, match="32-hex EID"):
            parse_local_topology_json(bad_raw, phy_dev_id=5)


def _make_stub_domain(calls):
    class _StubLib:
        def deepep_ubmem_destroy_domain(self, ctx):
            calls.append(("destroy_domain", int(ctx.value)))
            return 0

        def deepep_ubmem_free(self, ptr):
            calls.append(("free", int(ptr.value)))
            return 0

    dom = object.__new__(UbMemDomain)
    dom._lib = _StubLib()
    dom._ctx = ctypes.c_void_p(0x1000)
    dom._base_ptr = ctypes.c_void_p(0x2000)
    dom._destroyed = False
    dom._ready = True
    dom.num_bytes = 64 * 1024 * 1024
    dom.user_dev_id = 0
    dom.device_info = ubmem_mod.AscendDeviceInfo(vec_cores=56, cube_cores=28, ub_bytes=221184, npu_arch=3510)
    dom.barrier = lambda: calls.append(("barrier", 0))
    return dom


def test_ubmem_domain_and_buffer_destroy_semantics():
    calls = []
    dom1 = _make_stub_domain(calls)
    dom1.destroy(collective=True)
    assert calls == [("barrier", 0), ("destroy_domain", 0x1000), ("free", 0x2000)]

    calls.clear()
    dom2 = _make_stub_domain(calls)
    with pytest.raises(ValueError, match="boom"):
        with dom2:
            raise ValueError("boom")
    assert calls == [("destroy_domain", 0x1000), ("free", 0x2000)]

    calls.clear()
    buf = object.__new__(EngramBuffer)
    buf._domain = _make_stub_domain(calls)
    buf._destroyed = False
    buf._configured = True
    buf._recv_buf = None
    buf.explicitly_destroy = False
    with pytest.raises(RuntimeError, match="explicitly_destroy=True"):
        buf.destroy()
    buf.explicitly_destroy = True
    buf.destroy()
    buf.destroy()  # idempotent
    assert calls == [("barrier", 0), ("destroy_domain", 0x1000), ("free", 0x2000)]

    # Explicit collective destroy must NOT swallow barrier failure and free UBMEM prematurely
    fail_calls = []
    failing_domain = _make_stub_domain(fail_calls)

    def _boom_barrier():
        fail_calls.append(("barrier_fail", 0))
        raise RuntimeError("peer barrier lost")

    failing_domain.barrier = _boom_barrier
    with pytest.raises(RuntimeError, match="peer barrier lost"):
        failing_domain.destroy(collective=True)
    assert fail_calls == [("barrier_fail", 0)]
    assert failing_domain._destroyed is False
    assert bool(failing_domain._ctx) and bool(failing_domain._base_ptr)


def test_set_config_is_atomic_on_recv_alloc_failure(monkeypatch):
    torch = pytest.importorskip("torch")

    calls = []
    buf = object.__new__(EngramBuffer)
    buf.group = None
    buf.num_ranks = 1
    buf._domain = _make_stub_domain(calls)
    buf._destroyed = False
    buf.num_gpu_bytes = 32 * 1024 * 1024
    buf.num_rdma_storage_bytes = 32 * 1024 * 1024
    sentinel_recv = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    buf._configured = True
    buf._num_entries_per_layer = (16,)
    buf._hidden = 32
    buf._elem_size = 2
    buf._dtype = torch.bfloat16
    buf._num_max_tokens = 2
    buf._num_entries_per_token = 4
    buf._num_sf_packs = 0
    buf._recv_buf = sentinel_recv

    def _fail_empty(*args, **kwargs):
        raise RuntimeError("simulated NPU OOM")

    monkeypatch.setattr(torch, "device", lambda spec: spec)
    monkeypatch.setattr(torch, "empty", _fail_empty)
    with pytest.raises(RuntimeError, match="simulated NPU OOM"):
        buf.set_config([64, 64], hidden=256, num_max_tokens=16, num_entries_per_token=8, dtype=torch.bfloat16)
    assert buf._configured is True
    assert buf._hidden == 32
    assert buf._num_entries_per_layer == (16,)
    assert buf._recv_buf is sentinel_recv


def test_infer_scaleup_domain_single_and_multinode_pods():
    pod128 = [LocalScaleUpInfo("pod0", "p0", f"{r:032x}") for r in range(128)]
    assert infer_scaleup_domain(pod128) == (1, 128)

    two_pods = [LocalScaleUpInfo(f"pod{r // 128}", "p0", f"{r:032x}") for r in range(256)]
    assert infer_scaleup_domain(two_pods) == (2, 128)

    bad = [
        LocalScaleUpInfo("pod0", "p0", f"{0:032x}"),
        LocalScaleUpInfo("pod0", "p1", f"{1:032x}"),
    ]
    with pytest.raises(RuntimeError, match="scale-up instance"):
        infer_scaleup_domain(bad)


def test_l0_eid_mesh_topology_fallback_and_validation():
    eid = "fedcba9876543210fedcba9876543210"
    raw_l0 = json.dumps(
        {
            "rank_list": [
                {
                    "device_id": 2,
                    "level_list": [
                        {
                            "net_layer": 0,
                            "net_type": "MESH",
                            "net_instance_id": "mesh-pod0",
                            "rank_addr_list": [
                                {"plane_id": "p0", "addr_type": "EID", "addr": eid},
                                {"plane_id": "p1", "addr_type": "EID", "addr": eid},
                            ],
                        }
                    ],
                }
            ]
        }
    )
    info = parse_local_topology_json(raw_l0, phy_dev_id=2)
    assert info == LocalScaleUpInfo(instance_id="mesh-pod0", plane_id="", eid_hex="", is_mesh=True)
    assert info.eid_bytes == b""

    mesh_16p = [LocalScaleUpInfo("mesh-pod0", "", "", is_mesh=True) for _ in range(16)]
    assert infer_scaleup_domain(mesh_16p) == (1, 16)

    mixed = [
        LocalScaleUpInfo("pod0", "p0", f"{0:032x}", is_mesh=False),
        LocalScaleUpInfo("pod0", "", "", is_mesh=True),
    ]
    with pytest.raises(RuntimeError, match="CLOS vs mesh"):
        infer_scaleup_domain(mixed)


def test_path_mode_backend_and_vec_cores_resolution(monkeypatch):
    monkeypatch.delenv("DEEPEP_UBMEM_PATH_MODE", raising=False)
    monkeypatch.delenv("DEEPEP_UBMEM_BACKEND", raising=False)
    monkeypatch.delenv("DEEPEP_ENGRAM_NUM_VEC_CORES", raising=False)
    assert resolve_ubmem_path_mode() is None
    assert resolve_ubmem_path_mode(0) == 0
    assert resolve_ubmem_path_mode(2) == 2
    monkeypatch.setenv("DEEPEP_UBMEM_PATH_MODE", "2")
    assert resolve_ubmem_path_mode() == 2
    with pytest.raises(ValueError, match="path_mode"):
        resolve_ubmem_path_mode(3)

    assert resolve_ubmem_backend() == "auto"
    monkeypatch.setenv("DEEPEP_UBMEM_BACKEND", "hccl")
    assert resolve_ubmem_backend() == "hccl"
    with pytest.raises(ValueError, match="comm_backend"):
        resolve_ubmem_backend("roce")

    assert engram_mod._resolve_num_vec_cores(64) == 64
    monkeypatch.setenv("DEEPEP_ENGRAM_NUM_VEC_CORES", "56")
    assert engram_mod._resolve_num_vec_cores(64) == 56
    monkeypatch.setenv("DEEPEP_ENGRAM_NUM_VEC_CORES", "-1")
    with pytest.raises(ValueError, match="DEEPEP_ENGRAM_NUM_VEC_CORES"):
        engram_mod._resolve_num_vec_cores(64)


def test_storage_size_hint_and_mte_stages():
    torch = pytest.importorskip("torch")

    gpu_bytes, rdma_storage_bytes = EngramBuffer.get_storage_size_hint(
        None,
        [1024, 1536],
        hidden=256,
        num_max_tokens=384,
        num_entries_per_token=24,
        dtype=torch.float8_e4m3fn,
        num_sf_packs=4,
    )
    expected_recv = 2 * 384 * 24 * 256 * 1
    expected_sf = 2560 * 4 * 2
    expected_storage = 2560 * 256 * 1
    assert gpu_bytes == align_up(expected_recv + expected_sf, ALLOCATION_ALIGNMENT)
    assert rdma_storage_bytes == align_up(expected_storage, ALLOCATION_ALIGNMENT)

    assert compute_mte_stages(256, 4, 221184) == 8
    assert compute_mte_stages(221184, 0, 221184) == 1
    assert compute_mte_stages(221152, 4, 221184) == 1
    with pytest.raises(ValueError, match="exceeds available UB"):
        compute_mte_stages(221216, 0, 221184)


@pytest.mark.parametrize("use_tma_aligned_col_major_sf", [True, False])
def test_engram_fetch_reference_fp8_with_holes(use_tma_aligned_col_major_sf):
    torch = pytest.importorskip("torch")

    torch.manual_seed(7)
    num_layers, num_tokens, entries_per_token, hidden, num_sf_packs = 2, 12, 8, 64, 4
    entries = [32, 48]
    storages = [torch.randn((n, hidden), dtype=torch.bfloat16).to(torch.float8_e4m3fn) for n in entries]
    sfs = [torch.randint(-30000, 30000, (n, num_sf_packs), dtype=torch.int16) for n in entries]
    indices = torch.stack(
        [torch.randint(0, n, (num_tokens, entries_per_token), dtype=torch.int32) for n in entries], dim=0
    )
    indices[0, 3, 2] = -1
    indices[1, 7, 5] = -1

    init_out = [
        torch.full((num_tokens, entries_per_token * hidden), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
        for _ in range(num_layers)
    ]
    init_sf = [
        torch.full((num_tokens, entries_per_token * num_sf_packs), 7777, dtype=torch.int16) for _ in range(num_layers)
    ]

    fetched, fetched_sf = engram_fetch_reference(
        storages,
        indices,
        global_sfs=sfs,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        initial_fetched=init_out,
        initial_fetched_sf=init_sf,
    )
    assert len(fetched) == num_layers and fetched_sf is not None and len(fetched_sf) == num_layers
    for layer_idx in range(num_layers):
        assert tuple(fetched[layer_idx].shape) == (num_tokens, entries_per_token * hidden)
        assert tuple(fetched_sf[layer_idx].shape) == (num_tokens, entries_per_token * num_sf_packs)
        expected_stride = (1, num_tokens) if use_tma_aligned_col_major_sf else (entries_per_token * num_sf_packs, 1)
        assert tuple(fetched_sf[layer_idx].stride()) == expected_stride

    hole_u8 = fetched[0].view(torch.uint8).reshape(num_tokens, entries_per_token, hidden)[3, 2]
    assert torch.all(hole_u8 == 0x5A)
    assert torch.all(fetched_sf[0][3, 2 * num_sf_packs : 3 * num_sf_packs] == 7777)

    gidx = int(indices[0, 0, 0].item())
    got_u8 = fetched[0].view(torch.uint8).reshape(num_tokens, entries_per_token, hidden)[0, 0]
    assert torch.equal(got_u8, storages[0][gidx].view(torch.uint8))
    assert torch.equal(fetched_sf[0][0, 0:num_sf_packs], sfs[0][gidx])


@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("col_major_sf", [True, False])
def test_engram_buffer_fetch_hooks_and_write_contract(monkeypatch, use_fp8, col_major_sf):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    copied = []
    launched = []

    class _MockDomain:
        user_dev_id = 0
        base_ptr = 0x10000000
        peer_ptrs_dev = 0x20000000
        error_status_dev = 0x30000000
        cann_root = "/fake/cann"
        device_info = SimpleNamespace(vec_cores=56, cube_cores=28, ub_bytes=221184, npu_arch=3510)
        topology = SimpleNamespace(rank=1, world_size=2, num_scaleup_ranks=2, num_scaleout_ranks=1, domain_start=0)

        def barrier(self):
            pass

        def memcpy_d2d(self, dst_ptr, src_ptr, num_bytes, stream_ptr=0):
            copied.append((dst_ptr, src_ptr, num_bytes))

        def check_device_error(self, *, clear=True):
            return 0

        def destroy(self, *, collective=True):
            pass

    class _MockLauncher:
        def deepep_launch_engram_fetch(self, *args):
            launched.append(args)
            return 0

    class _FakeDevice:
        type = "npu"

    class _FakeTensor:
        def __init__(self, inner):
            self._t = inner
            self.device = _FakeDevice()

        @property
        def dtype(self):
            return self._t.dtype

        @property
        def shape(self):
            return self._t.shape

        @property
        def nbytes(self):
            return self._t.nbytes

        def dim(self):
            return self._t.dim()

        def size(self, idx):
            return self._t.size(idx)

        def element_size(self):
            return self._t.element_size()

        def is_contiguous(self):
            return self._t.is_contiguous()

        def data_ptr(self):
            return self._t.data_ptr()

        def __getitem__(self, item):
            return self._t[item]

    buf = object.__new__(EngramBuffer)
    buf.group = None
    buf.rank_idx = 1
    buf.num_ranks = 2
    buf.num_scaleup_ranks = 2
    buf.num_scaleout_ranks = 1
    buf.num_gpu_bytes = 32 * 1024 * 1024
    buf.num_rdma_storage_bytes = 32 * 1024 * 1024
    buf.explicitly_destroy = True
    buf._destroyed = False
    buf._domain = _MockDomain()
    buf._configured = False

    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        if "device" in kwargs and isinstance(kwargs["device"], _FakeDevice):
            kwargs["device"] = "cpu"
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "device", lambda spec: "cpu")
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda dev=None: SimpleNamespace(npu_stream=7)), raising=False
    )
    monkeypatch.setattr(engram_mod, "compile_engram_fetch_kernel", lambda **kw: _MockLauncher())

    dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16
    num_sf_packs = 4 if use_fp8 else 0
    buf.set_config([8, 12], 64, 16, 4, dtype=dtype, num_sf_packs=num_sf_packs)

    st_raw = [torch.zeros((n, 64 * dtype.itemsize), dtype=torch.uint8).view(dtype).reshape(n, 64) for n in (8, 12)]
    storages = [_FakeTensor(t) for t in st_raw]
    sfs = None
    if use_fp8:
        # Upstream passes replicated global SF [world * N_l, num_sf_packs]
        sfs = [_FakeTensor(torch.zeros((2 * n, num_sf_packs), dtype=torch.int16)) for n in (8, 12)]
    buf.write(storages, sfs)
    assert len(copied) == (4 if use_fp8 else 2)
    if use_fp8:
        # Verify SF shard for rank_idx=1 sliced from global SF and placed at
        # base_ptr + num_rdma_storage_bytes + num_recv_bytes (matching upstream layout)
        expected_recv_bytes = 2 * 16 * 4 * 64 * dtype.itemsize
        sf_copy0 = copied[2]
        assert sf_copy0[0] == buf._domain.base_ptr + buf.num_rdma_storage_bytes + expected_recv_bytes
        assert sf_copy0[2] == 8 * num_sf_packs * 2
        assert sf_copy0[1] == sfs[0].data_ptr() + 1 * sf_copy0[2]

    idx_fake = _FakeTensor(torch.zeros((2, 6, 4), dtype=torch.int32))
    hooks = buf.fetch(idx_fake, 0, col_major_sf)
    assert len(hooks) == 2 and len(launched) == 1
    assert launched[0][11].value == 6 and launched[0][12].value == 1
    if use_fp8:
        assert launched[0][6].value == buf._domain.base_ptr + buf.num_rdma_storage_bytes + expected_recv_bytes
    for layer_idx, hook in enumerate(hooks):
        res = hook()
        if use_fp8:
            assert isinstance(res, tuple) and len(res) == 2
            x_out, sf_out = res
            assert tuple(x_out.shape) == (6, 4 * 64) and x_out.dtype == torch.float8_e4m3fn
            assert tuple(sf_out.shape) == (6, 4 * num_sf_packs) and sf_out.dtype == torch.int16
            expected_stride = (1, 6) if col_major_sf else (4 * num_sf_packs, 1)
            assert tuple(sf_out.stride()) == expected_stride
        else:
            assert isinstance(res, torch.Tensor)
            assert tuple(res.shape) == (6, 4 * 64) and res.dtype == torch.bfloat16

    # Empty batch T=0 must return valid hooks without launching kernel
    empty_hooks = buf.fetch(_FakeTensor(torch.zeros((2, 0, 4), dtype=torch.int32)), 0, col_major_sf)
    assert len(empty_hooks) == 2 and len(launched) == 1
    assert buf.get_error_status() is None
    buf.clear_error_status()
    buf.destroy()


def test_top_level_lazy_engram_export():
    script = (
        "import sys; "
        "before = set(sys.modules); "
        "import deep_ep; "
        "added = set(sys.modules) - before; "
        "assert 'EngramBuffer' not in deep_ep.__all__, 'EngramBuffer must not mutate __all__'; "
        "assert 'deep_ep.buffers.engram' not in added, 'engram eagerly imported'; "
        "assert 'deep_ep.buffers._ubmem' not in added, '_ubmem eagerly imported'; "
        "assert 'torch' not in added, 'torch eagerly imported by import deep_ep'; "
        "assert 'torch_npu' not in added, 'torch_npu eagerly imported by import deep_ep'; "
        "assert 'deep_ep._C' not in added, '_C eagerly imported by import deep_ep'; "
        "cls = deep_ep.EngramBuffer; "
        "from deep_ep.buffers.engram import EngramBuffer; "
        "assert cls is EngramBuffer, 'identity mismatch'; "
        "assert 'deep_ep._C' not in sys.modules, '_C loaded by EngramBuffer import'; "
        "torch_mod = sys.modules.get('torch'); "
        "npu_mod = getattr(torch_mod, 'npu', None); "
        "assert npu_mod is None or not npu_mod.is_initialized(), 'EngramBuffer import initialized NPU'"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    for flags in (["-S", "-c"], ["-c"]):
        proc = subprocess.run(
            [sys.executable, *flags, script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


def test_jit_disable_cache_miss_never_writes_lock_or_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPEP_ENGRAM_JIT_DISABLE", "1")
    readonly_missing = tmp_path / "ro_cache_never_created"
    with pytest.raises(MissingEngramJitCacheError, match="policy=disabled"):
        build_or_load_cached_so(
            namespace="engram_readonly_test",
            fingerprint_payload={"k": "miss"},
            output_filename="libmiss.so",
            entry_points=("sym",),
            compile_fn=lambda stage, out: out.write_bytes(b"unused"),
            cache_root=readonly_missing,
        )
    assert not readonly_missing.exists()


def test_toolchain_identity_detects_in_place_cann_and_compiler_upgrade(tmp_path):
    cann = tmp_path / "cann"
    cann.mkdir()
    ver_cfg = cann / "version.cfg"
    ver_cfg.write_text("CANN=9.2.0\n", encoding="utf-8")
    cc = cann / "bisheng"
    cc.write_bytes(b"v1-binary")

    id1 = ubmem_mod.toolchain_identity(cann, cc)
    ver_cfg.write_text("CANN=9.3.0\n", encoding="utf-8")
    id2 = ubmem_mod.toolchain_identity(cann, cc)
    assert id1 != id2

    cc.write_bytes(b"v2-upgraded-binary")
    id3 = ubmem_mod.toolchain_identity(cann, cc)
    assert id2 != id3


def test_compute_mte_stages_caps_below_64k_ub():
    # Below 64 KiB UB, kNumMTEStages must cap at 7 so kernel never assumes 64 KiB floor
    assert compute_mte_stages(256, 4, 16 * 1024) == 7
    assert compute_mte_stages(256, 4, 64 * 1024 - 1) == 7
    assert compute_mte_stages(256, 4, 64 * 1024) == 8
    assert compute_mte_stages(256, 4, 221184) == 8


def test_integer_range_and_non_assert_bounds_validation():
    torch = pytest.importorskip("torch")

    # Int32 / uint64 bounds in get_storage_size_hint & compile_engram_fetch_kernel
    with pytest.raises(ValueError, match="num_entries_per_layer"):
        EngramBuffer.get_storage_size_hint(None, [(1 << 31)], 256, 8, 4, dtype=torch.bfloat16, num_sf_packs=0)
    with pytest.raises(ValueError, match="int32"):
        EngramBuffer.get_storage_size_hint(None, [16], 256, (1 << 28), 16, dtype=torch.bfloat16, num_sf_packs=0)
    with pytest.raises(ValueError, match="num_sf_packs"):
        engram_mod.compile_engram_fetch_kernel(
            num_scaleup_ranks=2,
            num_hidden_bytes=256,
            num_sf_packs=(1 << 31),
            num_entries_per_token=24,
            num_max_tokens=16,
            num_vec_cores=56,
            num_mte_stages=8,
            num_entries_per_layer=[16],
        )

    # set_config global index overflow (world * n > INT32_MAX) and capacity exceeded
    calls = []
    buf = object.__new__(EngramBuffer)
    buf.group = None
    buf.rank_idx = 0
    buf.num_ranks = 4
    buf.num_scaleup_ranks = 4
    buf.num_gpu_bytes = ALLOCATION_ALIGNMENT
    buf.num_rdma_storage_bytes = ALLOCATION_ALIGNMENT
    buf.explicitly_destroy = True
    buf._destroyed = False
    buf._domain = _make_stub_domain(calls)
    buf._domain.device_info = ubmem_mod.AscendDeviceInfo(vec_cores=56, cube_cores=28, ub_bytes=221184, npu_arch=3510)
    buf._configured = False
    with pytest.raises(ValueError, match="int32"):
        buf.set_config([(1 << 30)], 256, 8, 4, dtype=torch.bfloat16, num_sf_packs=0)
    with pytest.raises(ValueError, match="exceed num_rdma_storage_bytes"):
        buf.set_config([1024 * 1024], 256, 8, 4, dtype=torch.bfloat16, num_sf_packs=0)
    buf.destroy()

    # UbMemDomain.memcpy_d2d bounds check
    d = _make_stub_domain(calls)
    d.num_bytes = 4096
    with pytest.raises(ValueError, match="exceeds UBMEM region"):
        d.memcpy_d2d(0x2000 + 3000, 0x9000, 2000)


def test_engram_fetch_reference_bitwise_sf_reinterpretation():
    torch = pytest.importorskip("torch")

    st = [torch.zeros((4, 8), dtype=torch.uint8).view(torch.float8_e4m3fn)]
    # float16(1.0) has raw 16-bit pattern 0x3C00 == 15360, NOT numeric 1
    sf_fp16 = [torch.ones((4, 2), dtype=torch.float16)]
    idx = torch.tensor([[[0, 1]]], dtype=torch.int32)
    _, out_sf = engram_fetch_reference(st, idx, global_sfs=sf_fp16, use_tma_aligned_col_major_sf=False)
    assert out_sf is not None
    assert out_sf[0].dtype == torch.int16
    assert torch.equal(out_sf[0], torch.full((1, 4), 15360, dtype=torch.int16))


def test_large_sf_chunk_step_is_32b_aligned():
    src = (ROOT / "csrc" / "engram" / "engram_fetch.hpp").read_text(encoding="utf-8")
    assert "kMaxAlignedSfChunk = 65520" in src
    assert (65520 * 2) % 32 == 0


def test_python_dash_o_still_enforces_bounds():
    script = (
        "import ctypes, deep_ep\n"
        "from deep_ep.buffers import _ubmem as u\n"
        "buf = object.__new__(deep_ep.EngramBuffer)\n"
        "buf.explicitly_destroy = False\n"
        "buf._destroyed = False\n"
        "buf._domain = None\n"
        "try:\n"
        "    buf.destroy()\n"
        "except RuntimeError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('destroy did not raise under -O')\n"
        "dom = object.__new__(u.UbMemDomain)\n"
        "dom._destroyed = False\n"
        "dom._base_ptr = ctypes.c_void_p(0x2000)\n"
        "dom.num_bytes = 4096\n"
        "try:\n"
        "    dom.memcpy_d2d(0x2000 + 3000, 0x9000, 2000)\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('memcpy_d2d did not raise under -O')\n"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pybind_ext_env_flags_fingerprint_and_fast_path(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPEP_ENGRAM_DISABLE_PYBIND", raising=False)
    monkeypatch.delenv("DEEPEP_ENGRAM_ASYNC_LAUNCH", raising=False)
    assert engram_mod._is_pybind_disabled() is False
    assert engram_mod._is_async_launch_enabled() is True

    monkeypatch.setenv("DEEPEP_ENGRAM_DISABLE_PYBIND", "1")
    assert engram_mod._is_pybind_disabled() is True
    assert engram_mod.load_engram_pybind_ext() is None

    monkeypatch.setenv("DEEPEP_ENGRAM_ASYNC_LAUNCH", "0")
    assert engram_mod._is_async_launch_enabled() is False

    monkeypatch.setenv("DEEPEP_ENGRAM_DISABLE_PYBIND", "maybe")
    with pytest.raises(ValueError, match="DEEPEP_ENGRAM_DISABLE_PYBIND"):
        engram_mod._is_pybind_disabled()

    cann = tmp_path / "cann"
    cann.mkdir()
    sdk_base = {
        "ext_suffix": ".cpython-312-aarch64-linux-gnu.so",
        "torch_ver": "2.13.0",
        "torch_npu_ver": "2.13.0",
        "cxx11_abi": 1,
        "has_op_command": True,
    }
    p1 = engram_mod._pybind_fingerprint_payload(cann_root=cann, src_bytes=b"v1", sdk=sdk_base)
    p2 = engram_mod._pybind_fingerprint_payload(
        cann_root=cann, src_bytes=b"v1", sdk={**sdk_base, "torch_npu_ver": "2.14.0"}
    )
    p3 = engram_mod._pybind_fingerprint_payload(cann_root=cann, src_bytes=b"v1", sdk={**sdk_base, "cxx11_abi": 0})
    p4 = engram_mod._pybind_fingerprint_payload(cann_root=cann, src_bytes=b"v2", sdk=sdk_base)
    p5 = engram_mod._pybind_fingerprint_payload(cann_root=cann, src_bytes=b"v1", sdk={**sdk_base, "has_npu_sync": True})
    assert len({ubmem_mod.canonical_fingerprint(p) for p in (p1, p2, p3, p4, p5)}) == 5

    # Verify fast-path delegation and lifecycle reset on destroy()
    fast_calls = []
    closed_order = []

    class _FakeFastFetcher:
        def fetch(self, indices, col_major):
            fast_calls.append((indices, col_major))
            return ["hook0"]

        def close(self):
            closed_order.append("fast.close")

    domain_calls = []
    buf = object.__new__(EngramBuffer)
    buf._destroyed = False
    buf._domain = _make_stub_domain(domain_calls)
    orig_destroy = buf._domain.destroy

    def _tracked_destroy(*, collective=True):
        closed_order.append("domain.destroy")
        return orig_destroy(collective=collective)

    buf._domain.destroy = _tracked_destroy
    buf.explicitly_destroy = True
    buf._fast_fetcher = _FakeFastFetcher()
    assert buf.fetch("dummy_idx", 0, False) == ["hook0"]
    assert fast_calls == [("dummy_idx", False)]
    with pytest.raises(NotImplementedError, match="Explicit QP counts"):
        buf.fetch("dummy_idx", num_qps=1)
    buf.destroy()
    assert buf._fast_fetcher is None
    assert closed_order == ["fast.close", "domain.destroy"]


def test_codex_hardening_ub_cap_jit_disable_fallback_cleanup_and_device_guard(monkeypatch, tmp_path):
    # 1) Standalone compile_engram_fetch_kernel enforces real & conservative UB capacity caps
    cann = tmp_path / "cann"
    (cann / "lib64").mkdir(parents=True)
    (cann / "lib64" / "libhcomm.so").write_bytes(b"")
    # 8 * 30720 = 245760 B must be rejected under both 221184 B device cap AND conservative 196608 B fallback
    monkeypatch.setattr(
        engram_mod,
        "query_device_info",
        lambda **kwargs: ubmem_mod.AscendDeviceInfo(vec_cores=64, cube_cores=32, ub_bytes=221184, npu_arch=3510),
    )
    with pytest.raises(ValueError, match="221184 B"):
        engram_mod.compile_engram_fetch_kernel(
            num_scaleup_ranks=2,
            num_hidden_bytes=30720,
            num_sf_packs=0,
            num_entries_per_token=24,
            num_max_tokens=16,
            num_vec_cores=64,
            num_mte_stages=8,
            num_entries_per_layer=[16],
            cann_root=str(cann),
        )
    monkeypatch.setattr(engram_mod, "query_device_info", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("no npu")))
    with pytest.raises(ValueError, match="196608 B"):
        engram_mod.compile_engram_fetch_kernel(
            num_scaleup_ranks=2,
            num_hidden_bytes=30720,
            num_sf_packs=0,
            num_entries_per_token=24,
            num_max_tokens=16,
            num_vec_cores=64,
            num_mte_stages=8,
            num_entries_per_layer=[16],
            cann_root=str(cann),
        )

    # 2) Pre-warmed cache hit works under DEEPEP_ENGRAM_JIT_DISABLE=1 ONLY when compiler is absent,
    #    and rejects compiler-present mismatch, malformed empty fingerprints, and ambiguous multi-binary matches.
    cache_root = tmp_path / "prewarm_cache"
    monkeypatch.setenv("DEEPEP_ENGRAM_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("DEEPEP_ENGRAM_JIT_DISABLE", raising=False)
    monkeypatch.delenv("DEEPEP_JIT_DISABLE", raising=False)
    fp_with_cc = {"component": "k", "toolchain": {"compiler": {"path": "/usr/bin/bisheng", "sha256": "aaa"}}}
    fp_with_cc2 = {"component": "k", "toolchain": {"compiler": {"path": "/usr/bin/bisheng", "sha256": "bbb"}}}
    fp_no_cc = {"component": "k", "toolchain": {"compiler": {}}}
    built = build_or_load_cached_so(
        namespace="fallback_test",
        fingerprint_payload=fp_with_cc,
        fallback_fingerprint_payload=fp_no_cc,
        allow_fallback_lookup=False,
        output_filename="libk.so",
        entry_points=("sym",),
        compile_fn=lambda stage, out: out.write_bytes(b"prewarmed-binary"),
        cache_root=cache_root,
    )
    monkeypatch.setenv("DEEPEP_ENGRAM_JIT_DISABLE", "1")
    # Compiler present with DIFFERENT sha256 -> allow_fallback_lookup=False MUST miss (no stale load)
    with pytest.raises(MissingEngramJitCacheError, match="policy=disabled"):
        build_or_load_cached_so(
            namespace="fallback_test",
            fingerprint_payload=fp_with_cc2,
            fallback_fingerprint_payload=fp_no_cc,
            allow_fallback_lookup=False,
            output_filename="libk.so",
            entry_points=("sym",),
            compile_fn=lambda stage, out: (_ for _ in ()).throw(AssertionError("must not compile")),
            cache_root=cache_root,
        )
    # Compiler absent -> allow_fallback_lookup=True hits the unambiguous pre-warmed entry
    loaded = build_or_load_cached_so(
        namespace="fallback_test",
        fingerprint_payload=fp_no_cc,
        fallback_fingerprint_payload=fp_no_cc,
        allow_fallback_lookup=True,
        output_filename="libk.so",
        entry_points=("sym",),
        compile_fn=lambda stage, out: (_ for _ in ()).throw(AssertionError("must not compile")),
        cache_root=cache_root,
    )
    assert loaded == built
    # Malformed manifest with empty fingerprint must NEVER match fallback
    bad_dir = cache_root / "fallback_test" / "0000_malformed"
    bad_dir.mkdir(parents=True)
    bad_so = bad_dir / "libk.so"
    bad_so.write_bytes(b"wrong-template")
    import hashlib as _hl

    (bad_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "namespace": "fallback_test",
                "fingerprint": "",
                "fallback_fingerprint": "0" * 64,
                "output_filename": "libk.so",
                "entry_points": ["sym"],
                "artifact_sha256": _hl.sha256(b"wrong-template").hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    assert (
        build_or_load_cached_so(
            namespace="fallback_test",
            fingerprint_payload=fp_no_cc,
            fallback_fingerprint_payload=fp_no_cc,
            allow_fallback_lookup=True,
            output_filename="libk.so",
            entry_points=("sym",),
            compile_fn=lambda stage, out: (_ for _ in ()).throw(AssertionError("must not compile")),
            cache_root=cache_root,
        )
        == built
    )
    # Two distinct valid binaries sharing fallback_fingerprint -> ambiguous -> MUST fail
    monkeypatch.delenv("DEEPEP_ENGRAM_JIT_DISABLE", raising=False)
    build_or_load_cached_so(
        namespace="fallback_test",
        fingerprint_payload=fp_with_cc2,
        fallback_fingerprint_payload=fp_no_cc,
        allow_fallback_lookup=False,
        output_filename="libk.so",
        entry_points=("sym",),
        compile_fn=lambda stage, out: out.write_bytes(b"different-compiler-binary"),
        cache_root=cache_root,
    )
    monkeypatch.setenv("DEEPEP_ENGRAM_JIT_DISABLE", "1")
    with pytest.raises(MissingEngramJitCacheError, match="Ambiguous"):
        build_or_load_cached_so(
            namespace="fallback_test",
            fingerprint_payload=fp_no_cc,
            fallback_fingerprint_payload=fp_no_cc,
            allow_fallback_lookup=True,
            output_filename="libk.so",
            entry_points=("sym",),
            compile_fn=lambda stage, out: (_ for _ in ()).throw(AssertionError("must not compile")),
            cache_root=cache_root,
        )

    # 3) toolchain_identity tracks compiler/version.info and compiler content SHA-256
    (cann / "compiler").mkdir()
    comp_ver = cann / "compiler" / "version.info"
    comp_ver.write_text("Version=9.3.0.1\n", encoding="utf-8")
    cc = cann / "compiler" / "bisheng"
    cc.write_bytes(b"ABCD1234")
    t1 = ubmem_mod.toolchain_identity(cann, cc)
    comp_ver.write_text("Version=9.3.0.2\n", encoding="utf-8")
    t2 = ubmem_mod.toolchain_identity(cann, cc)
    assert t1 != t2 and "compiler/version.info" in t2["version_digests"]
    assert "sha256" in t2["compiler"]

    # 4) UbMemDomain.destroy retains handles on failure AND supports successful retry
    from types import SimpleNamespace

    freed = []
    destroy_rc = [-52]
    dom = object.__new__(UbMemDomain)
    dom._destroyed = False
    dom._ready = False
    dom._usable = True
    dom.user_dev_id = 0
    dom.topology = SimpleNamespace(world_size=1, num_scaleup_ranks=1)
    dom._ctx = ctypes.c_void_p(0x1234)
    dom._base_ptr = ctypes.c_void_p(0x5678)
    dom._lib = SimpleNamespace(
        deepep_ubmem_destroy_domain=lambda ctx: destroy_rc[0],
        deepep_ubmem_free=lambda ptr: (freed.append(ptr), 0)[1],
        deepep_ubmem_last_error=lambda: b"HcommMemUnreg failed",
    )
    with pytest.raises(RuntimeError, match="deepep_ubmem_destroy_domain"):
        dom.destroy(collective=True)
    assert freed == [] and dom._base_ptr.value == 0x5678 and dom._destroyed is False
    with pytest.raises(RuntimeError, match="destroyed or closed"):
        _ = dom.base_ptr
    # Retry succeeds once unregister succeeds
    destroy_rc[0] = 0
    dom.destroy(collective=True)
    assert len(freed) == 1 and dom._destroyed is True and dom._base_ptr.value is None

    # 5) Non-collective destroy on active multi-rank (or post-connect before final barrier) warns,
    #    blocks local use, retains handles, and STILL allows subsequent collective destroy without hanging
    barrier_calls = []
    freed2 = []
    dom2 = object.__new__(UbMemDomain)
    dom2._destroyed = False
    dom2._ready = False
    dom2._peers_connected = True  # simulates failure in final barrier() right after connect_peers_hccl
    dom2._usable = True
    dom2.user_dev_id = 0
    dom2.topology = SimpleNamespace(world_size=4, num_scaleup_ranks=4)
    dom2._ctx = ctypes.c_void_p(0x1111)
    dom2._base_ptr = ctypes.c_void_p(0x2222)
    dom2.barrier = lambda: barrier_calls.append("barrier")
    dom2._lib = SimpleNamespace(
        deepep_ubmem_destroy_domain=lambda ctx: 0,
        deepep_ubmem_free=lambda ptr: (freed2.append(ptr), 0)[1],
        deepep_ubmem_last_error=lambda: b"",
    )
    with pytest.warns(RuntimeWarning, match="non-collective"):
        dom2.destroy(collective=False)
    assert freed2 == [] and dom2._base_ptr.value == 0x2222 and dom2._destroyed is False
    with pytest.raises(RuntimeError, match="destroyed or closed"):
        _ = dom2.base_ptr
    # Subsequent collective destroy still executes barrier() and releases resources cleanly
    dom2.destroy(collective=True)
    assert barrier_calls == ["barrier"] and len(freed2) == 1 and dom2._destroyed is True

    # 6) EngramBuffer.destroy() retains _domain on failure (retryable) and blocks concurrent fetch rebuild
    import threading as _th

    dom3_fail = [True]
    dom3_destroyed = [False]
    dom3 = _make_stub_domain([])

    def _flaky_dom_destroy(*, collective=True):
        if dom3_fail[0]:
            raise RuntimeError("transient barrier failure")
        dom3_destroyed[0] = True
        dom3._destroyed = True

    dom3.destroy = _flaky_dom_destroy
    buf3 = object.__new__(EngramBuffer)
    buf3._domain = dom3
    buf3._destroyed = False
    buf3._configured = True
    buf3._recv_buf = object()
    buf3.explicitly_destroy = True
    with pytest.raises(RuntimeError, match="transient barrier failure"):
        buf3.destroy()
    assert buf3._destroyed is False and buf3._domain is dom3
    with pytest.raises(RuntimeError, match="destroyed"):
        buf3._require_alive()
    dom3_fail[0] = False
    buf3.destroy()
    assert buf3._destroyed is True and buf3._domain is None and dom3_destroyed[0] is True

    # Concurrent destroy() waits for active slow-path op and blocks subsequent fetch()
    entered = _th.Event()
    release = _th.Event()
    destroy_done = _th.Event()
    buf4 = object.__new__(EngramBuffer)
    buf4._domain = _make_stub_domain([])
    buf4._destroyed = False
    buf4._configured = True
    buf4._recv_buf = object()
    buf4.explicitly_destroy = True

    def _hold_op():
        with buf4._enter_op():
            entered.set()
            release.wait(timeout=5.0)

    def _run_destroy():
        buf4.destroy()
        destroy_done.set()

    t_op = _th.Thread(target=_hold_op)
    t_op.start()
    assert entered.wait(timeout=5.0)
    t_des = _th.Thread(target=_run_destroy)
    t_des.start()
    assert not destroy_done.wait(timeout=0.05)  # destroy MUST wait until in-flight op exits
    release.set()
    t_op.join(timeout=5.0)
    t_des.join(timeout=5.0)
    assert destroy_done.is_set() and buf4._destroyed is True

    # 7) Asymmetric multi-rank destroy retry: barrier runs once, local unregister fails on rank 0,
    #    retry skips dist.barrier() (so other ranks that already finished don't hang) and frees cleanly.
    asym_barrier = []
    asym_freed = []
    asym_rc = [-52]
    dom_asym = object.__new__(UbMemDomain)
    dom_asym._destroyed = False
    dom_asym._ready = True
    dom_asym._peers_connected = True
    dom_asym._barrier_done = False
    dom_asym._usable = True
    dom_asym.user_dev_id = 0
    dom_asym.topology = SimpleNamespace(world_size=4, num_scaleup_ranks=4)
    dom_asym._ctx = ctypes.c_void_p(0x3333)
    dom_asym._base_ptr = ctypes.c_void_p(0x4444)
    dom_asym.barrier = lambda: asym_barrier.append("barrier")

    def _asym_destroy_ref(ctx_ptr_ref):
        if asym_rc[0] == 0:
            ctx_ptr_ref._obj.value = None
        return asym_rc[0]

    def _asym_free_ref(ptr_ref):
        asym_freed.append(int(ptr_ref._obj.value))
        ptr_ref._obj.value = None
        return 0

    dom_asym._lib = SimpleNamespace(
        deepep_ubmem_destroy_domain_ref=_asym_destroy_ref,
        deepep_ubmem_free_ref=_asym_free_ref,
        deepep_ubmem_last_error=lambda: b"HcommMemUnreg transient failure",
    )
    with pytest.raises(RuntimeError, match="deepep_ubmem_destroy_domain"):
        dom_asym.destroy(collective=True)
    assert asym_barrier == ["barrier"] and asym_freed == [] and dom_asym._barrier_done is True
    # Retry on rank 0: MUST NOT call barrier again, and clears pointers via *_ref C slot zeroing
    asym_rc[0] = 0
    dom_asym.destroy(collective=True)
    assert asym_barrier == ["barrier"] and asym_freed == [0x4444] and dom_asym._destroyed is True
    assert dom_asym._ctx.value is None and dom_asym._base_ptr.value is None

    # 8) Interrupted destroy wait retains pending old_fast so retry still closes it before domain.destroy;
    #    same-thread re-entrant destroy() raises RuntimeError instead of self-deadlocking.
    close_trace = []

    class _TrackedFast:
        def close(self):
            close_trace.append("fast.close")

    dom_intr = _make_stub_domain([])
    orig_intr_destroy = dom_intr.destroy

    def _intr_destroy(*, collective=True):
        close_trace.append("domain.destroy")
        return orig_intr_destroy(collective=collective)

    dom_intr.destroy = _intr_destroy
    buf_intr = object.__new__(EngramBuffer)
    buf_intr._domain = dom_intr
    buf_intr._destroyed = False
    buf_intr._configured = True
    buf_intr._recv_buf = object()
    buf_intr.explicitly_destroy = True
    buf_intr._fast_fetcher = _TrackedFast()
    state_lock, op_drained, _ = buf_intr._ensure_lifecycle_state()
    buf_intr._active_ops = 1  # simulate another thread in slow path

    def _interrupt_wait():
        buf_intr._active_ops = 0
        raise KeyboardInterrupt("simulated interrupt during drain wait")

    monkeypatch.setattr(op_drained, "wait", _interrupt_wait)
    with pytest.raises(KeyboardInterrupt):
        buf_intr.destroy()
    assert close_trace == [] and len(buf_intr._pending_close_fetchers) == 1
    buf_intr.destroy()
    assert close_trace == ["fast.close", "domain.destroy"] and buf_intr._destroyed is True

    # Same-thread re-entrant destroy() raises RuntimeError for BOTH slow path AND fast path
    # (even before acquiring destroy_lock, avoiding cross-thread circular wait)
    buf_re = object.__new__(EngramBuffer)
    buf_re._domain = _make_stub_domain([])
    buf_re._destroyed = False
    buf_re._configured = True
    buf_re._recv_buf = object()
    buf_re.explicitly_destroy = True
    with buf_re._enter_op():
        with pytest.raises(RuntimeError, match="re-entrantly"):
            buf_re.destroy()
    buf_re._fast_fetcher = SimpleNamespace(is_active_on_current_thread=lambda: True, close=lambda: None)
    with pytest.raises(RuntimeError, match="re-entrantly"):
        buf_re.destroy()
    buf_re._fast_fetcher = SimpleNamespace(is_active_on_current_thread=lambda: False, close=lambda: None)
    buf_re.destroy()

    # Deleted CXX env path resolves to None so pre-warmed JIT fallback still works
    monkeypatch.setenv("CXX", str(tmp_path / "nonexistent_cxx_binary"))
    assert ubmem_mod._resolve_host_cxx() is None

    # 9) Device guard rejects cross-device tensors, post-barrier sync retry skips dist.barrier(),
    #    C++ fast path guards against same-thread close() re-entrancy, & launcher checks ACL error
    pybind_src = (Path(__file__).resolve().parents[2] / "csrc/engram/engram_pybind.cpp").read_text(encoding="utf-8")
    assert "g_active_fetchers_on_thread" in pybind_src
    assert "Cannot close EngramFastFetcher re-entrantly" in pybind_src

    fake_bad_t = SimpleNamespace(device=SimpleNamespace(type="npu", index=1))
    with pytest.raises(ValueError, match="npu:1"):
        engram_mod._check_tensor_on_domain_device(fake_bad_t, 0, "indices")
    wrapper_src = engram_mod._render_launcher_source(
        num_scaleup_ranks=4,
        num_hidden_bytes=256,
        num_sf_packs=4,
        num_entries_per_token=24,
        num_max_tokens=384,
        num_vec_cores=64,
        num_mte_stages=8,
        num_entries_per_layer=(1024, 1024),
    )
    assert "aclrtGetLastError(ACL_RT_THREAD_LEVEL)" in wrapper_src


def test_ubmem_domain_create_double_fault_retains_backing(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    cann = tmp_path / "cann"
    (cann / "lib64").mkdir(parents=True)
    (cann / "lib64" / "libhcomm.so").write_bytes(b"")

    dom_df_freed = []
    dom_df_destroy_calls = []

    class _DoubleFaultLib:
        def deepep_ubmem_malloc(self, nbytes, prefer1g, out_used, out_ptr):
            out_used._obj.value = 0
            out_ptr._obj.value = 0xCAFE0000
            return 0

        def deepep_ubmem_endpoint_desc_size(self):
            return 64

        def deepep_ubmem_create_domain(
            self, dev_id, base_ptr, nbytes, tag, eid, skip_ep, ep_buf, ep_len, port, out_ctx
        ):
            # Simulate HcommMemReg succeeded -> GetListenPort failed -> CtxGuard unregister failed -> ctx retained
            out_ctx._obj.value = 0xBEEF0000
            return -25

        def deepep_ubmem_destroy_domain(self, ctx):
            dom_df_destroy_calls.append(int(ctx.value))
            return -52

        def deepep_ubmem_free(self, ptr):
            dom_df_freed.append(int(ptr.value))
            return 0

        def deepep_ubmem_last_error(self):
            return b"HcommEndpointGetListenPort failed"

    monkeypatch.setattr(ubmem_mod, "find_cann_root", lambda root=None: cann)
    monkeypatch.setattr(ubmem_mod, "load_ubmem_runtime", lambda root=None: _DoubleFaultLib())
    monkeypatch.setattr(
        ubmem_mod,
        "query_device_info",
        lambda user_dev_id=None, cann_root=None: ubmem_mod.AscendDeviceInfo(64, 32, 221184, 3510),
    )
    monkeypatch.setattr(
        ubmem_mod,
        "discover_scaleup_topology",
        lambda group, user_dev_id=None, cann_root=None: ubmem_mod.ScaleUpTopology(
            world_size=2,
            rank=0,
            num_scaleout_ranks=1,
            num_scaleup_ranks=2,
            domain_start=0,
            local_info=LocalScaleUpInfo("inst0", "plane0", "01" * 16, is_mesh=False),
            use_mesh_scaleup=False,
        ),
    )
    with pytest.warns(RuntimeWarning, match="retaining UBMEM backing"):
        with pytest.raises(RuntimeError, match="deepep_ubmem_create_domain"):
            UbMemDomain(
                2 * 1024 * 1024,
                None,
                user_dev_id=0,
                mem_tag="double_fault_tag",
                comm_backend="hcomm",
            )
    assert dom_df_destroy_calls and set(dom_df_destroy_calls) == {0xBEEF0000} and dom_df_freed == []

    # Post-barrier local sync failure: dist.barrier() succeeded once, post-sync fails on rank 0 ->
    # retry MUST NOT re-enter dist.barrier(), and completes local sync + destroy + free.
    import contextlib
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist

    sync_calls = []
    barrier_calls = []
    post_sync_fail = [True]

    def _fake_sync():
        sync_calls.append("sync")
        # 1st sync is pre-barrier (ok), 2nd sync is post-barrier (fail once), 3rd sync is retry (ok)
        if len(sync_calls) == 2 and post_sync_fail[0]:
            post_sync_fail[0] = False
            raise RuntimeError("transient post-barrier sync error")

    fake_npu = SimpleNamespace(
        synchronize=_fake_sync,
        device=lambda idx: contextlib.nullcontext(),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(dist, "barrier", lambda group=None: barrier_calls.append("dist.barrier"))

    dom_ps_freed = []
    dom_ps = object.__new__(UbMemDomain)
    dom_ps.group = object()
    dom_ps.topology = SimpleNamespace(world_size=4, num_scaleup_ranks=4)
    dom_ps.user_dev_id = 0
    dom_ps._destroyed = False
    dom_ps._ready = True
    dom_ps._peers_connected = True
    dom_ps._barrier_done = False
    dom_ps._post_sync_done = False
    dom_ps._usable = True
    dom_ps._ctx = ctypes.c_void_p(0x5555)
    dom_ps._base_ptr = ctypes.c_void_p(0x6666)
    dom_ps._lib = SimpleNamespace(
        deepep_ubmem_destroy_domain_ref=lambda r: (setattr(r._obj, "value", None), 0)[1],
        deepep_ubmem_free_ref=lambda r: (dom_ps_freed.append(int(r._obj.value)), setattr(r._obj, "value", None), 0)[2],
        deepep_ubmem_last_error=lambda: b"",
    )
    with pytest.raises(RuntimeError, match="transient post-barrier sync error"):
        dom_ps.destroy(collective=True)
    assert barrier_calls == ["dist.barrier"] and dom_ps._barrier_done is True and dom_ps._post_sync_done is False
    assert dom_ps._destroyed is False and dom_ps_freed == []
    # Non-collective destroy after failed post-sync must NOT bypass sync when sync fails again
    post_sync_fail[0] = True
    sync_calls[:] = ["sync"]  # next sync call is len==2 -> fails
    with pytest.warns(RuntimeWarning, match="NPU synchronize failed during non-collective destroy"):
        dom_ps.destroy(collective=False)
    assert dom_ps._destroyed is False and dom_ps_freed == [] and barrier_calls == ["dist.barrier"]
    # Explicit retry skips dist.barrier() completely, syncs locally, and succeeds
    dom_ps.destroy(collective=True)
    assert barrier_calls == ["dist.barrier"] and dom_ps._post_sync_done is True and dom_ps._destroyed is True
    assert dom_ps_freed == [0x6666]

    # Single-rank non-collective destroy where local synchronize() fails must retain backing & retry cleanly
    sr_freed = []
    sr_sync_fail = [True]

    def _sr_sync():
        if sr_sync_fail[0]:
            sr_sync_fail[0] = False
            raise RuntimeError("single-rank sync error")

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(synchronize=_sr_sync, device=lambda idx: contextlib.nullcontext()),
        raising=False,
    )
    dom_sr = object.__new__(UbMemDomain)
    dom_sr.group = None
    dom_sr.topology = SimpleNamespace(world_size=1, num_scaleup_ranks=1)
    dom_sr.user_dev_id = 0
    dom_sr._destroyed = False
    dom_sr._ready = True
    dom_sr._peers_connected = False
    dom_sr._barrier_done = False
    dom_sr._post_sync_done = False
    dom_sr._usable = True
    dom_sr._ctx = ctypes.c_void_p(0x7777)
    dom_sr._base_ptr = ctypes.c_void_p(0x8888)
    dom_sr._lib = SimpleNamespace(
        deepep_ubmem_destroy_domain_ref=lambda r: (setattr(r._obj, "value", None), 0)[1],
        deepep_ubmem_free_ref=lambda r: (sr_freed.append(int(r._obj.value)), setattr(r._obj, "value", None), 0)[2],
        deepep_ubmem_last_error=lambda: b"",
    )
    with pytest.warns(RuntimeWarning, match="NPU synchronize failed during non-collective destroy"):
        dom_sr.destroy(collective=False)
    assert dom_sr._destroyed is False and sr_freed == [] and dom_sr._base_ptr.value == 0x8888
    dom_sr.destroy(collective=False)
    assert dom_sr._destroyed is True and sr_freed == [0x8888] and dom_sr._ctx.value is None
