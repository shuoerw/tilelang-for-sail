import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import PassConfigKey, tvm
from tilelang.jit.kernel import JITKernel

pytestmark = pytest.mark.skipif(
    tvm.ffi.get_global_func("target.build.tilelang_ppu", allow_missing=True) is None, reason="PPU codegen required"
)


@T.prim_func
def _add_one(a: T.Tensor((256,), "float32"), b: T.Tensor((256,), "float32")):
    with T.Kernel(2, threads=128) as bx:
        i = bx * 128 + T.get_thread_binding()
        b[i] = a[i] + 1


def _compile(config, arch="ppu_15"):
    return tilelang.compile(_add_one, target={"kind": "ppu", "arch": arch}, execution_backend="tvm_ffi", pass_configs=config)


@pytest.mark.parametrize(
    "arch, key, value",
    [
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 0),
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 9),
        ("ppu_10", PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, True),
    ],
)
def test_invalid_dispatch_config(arch, key, value):
    with pytest.raises(ValueError, match=key.value):
        _compile({key: value}, arch)


@pytest.mark.parametrize(
    "key, value",
    [
        (PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, 2),
        (PassConfigKey.TL_PPU_ONE_BATCH_PER_CE, "false"),
        (PassConfigKey.TL_PPU_TB_PER_CU, True),
    ],
)
def test_dispatch_config_types(key, value):
    with pytest.raises(TypeError, match=key.value):
        _compile({key: value})


def test_dispatch_requires_tvm_ffi():
    with pytest.raises(ValueError, match="execution_backend='tvm_ffi'"):
        JITKernel(
            _add_one,
            target={"kind": "ppu", "arch": "ppu_15"},
            execution_backend="cython",
            pass_configs={PassConfigKey.TL_PPU_TB_PER_CU: 1},
        )


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"tl.ppu.d2d_dispatch_pingpong": False}, (0, 1, 1)),
        ({"tl.ppu.tb_per_cu": 8}, (0, 1, 8)),
        ({"tl.ppu.d2d_dispatch_pingpong": True, "tl.ppu.one_batch_per_ce": False, "tl.ppu.tb_per_cu": 2}, (1, 0, 2)),
    ],
)
def test_dispatch_serialization(options, expected):
    # Compile directly so the device module is available even with a warm disk cache.
    kernel = JITKernel(_add_one, target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi", pass_configs=options)
    pack = tvm.ffi.get_global_func("runtime.ModulePackImportsToTensor")
    (device_module,) = kernel.adapter.rt_mod.imports
    assert device_module.kind == "ppu"
    assert pack(device_module).numpy().tobytes().endswith(bytes((1, *expected)))


def test_concurrent_first_launch_shares_host_module():
    kernel = JITKernel(
        _add_one, target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi", pass_configs={"tl.ppu.tb_per_cu": 2}
    )
    start = threading.Barrier(4, timeout=15)

    def load():
        start.wait()
        return kernel.adapter._get_executable().jit()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(load) for _ in range(4)]
        modules = [future.result() for future in futures]
    assert all(module.same_as(modules[0]) for module in modules)


@tilelang.testing.requires_ppu_compute_version(1, 5)
def test_dispatch_config_is_per_compilation():
    default = _compile({})
    off = _compile({PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: False})
    on = _compile(
        {
            PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True,
            PassConfigKey.TL_PPU_ONE_BATCH_PER_CE: False,
            PassConfigKey.TL_PPU_TB_PER_CU: 2,
        }
    )
    assert default is not off and off is not on and default is not on
    a = torch.arange(256, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    for kernel in (default, off, on):
        b.zero_()
        try:
            kernel(a, b)
        except RuntimeError as exc:
            if kernel is off and "requires rebuilding TileLang with PCCL_HOME" in str(exc):
                pytest.skip(str(exc))
            raise
        torch.testing.assert_close(b, a + 1)
