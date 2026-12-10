# Standalone MegaMHC and MegaMoE wheels

Build from `develop/main` with the same Linux/aarch64, Python, PyTorch,
torch_npu and CANN toolchain used for the complete DeepGEMM-Ascend package:

```bash
git submodule update --init third-party/deep-jit third-party/magic_enum
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python scripts/build_operator_wheels.py
# Or build just one component:
python scripts/build_operator_wheels.py --component mega_mhc
python scripts/build_operator_wheels.py --component mega_moe
```

The host compiler must provide C++20 `<format>`. For a CANN installation that
bundles the HCC GCC toolchain, an example is:

```bash
export CXX="$ASCEND_HOME_PATH/tools/hcc/bin/$(uname -m)-target-linux-gnu-g++"
export CC="$ASCEND_HOME_PATH/tools/hcc/bin/$(uname -m)-target-linux-gnu-gcc"
# Expose system elfutils development headers to the toolchain sysroot.
export CPATH="${CPATH:+$CPATH:}/usr/include"
```

The two platform wheels are written to `dist/operators/`. Override this with
`--dist-dir PATH`. Each build uses a fresh temporary staging tree; it does not
clean or reuse the complete package's build directory. No changes to the
existing `setup.py`, `build.sh`, or complete package exports are required.

| Distribution | Python import | Operator API |
| --- | --- | --- |
| `deep-gemm-mega-mhc` | `deep_gemm_mega_mhc` | `mega_mhc` |
| `deep-gemm-mega-moe` | `deep_gemm_mega_moe` | `SymmBuffer`, `transform_weights_for_mega_moe`, `fp8_fp4_mega_moe` |

```bash
python -m pip install --no-deps dist/operators/*.whl
```

`--no-deps` assumes the matching torch/torch_npu environment already exists.
Neither wheel requires the complete `deep_gemm` package or TileLang.
The original native operator implementation and MoE Python wrappers are reused,
so parameter names, defaults, tensor layouts and return behavior are retained
from this checkout. MoE timer/clock-align helpers are available under
`deep_gemm_mega_moe.mega`. Necessary runtime controls are exposed in both packages.

```python
import deep_gemm                         # existing full installation
from deep_gemm_mega_mhc import mega_mhc
from deep_gemm_mega_moe import (
    SymmBuffer, transform_weights_for_mega_moe, fp8_fp4_mega_moe,
)
# Existing deep_gemm GEMM/attention/layout APIs remain unchanged.
# Pass the same tensor/scalar arguments to the standalone operator functions.
```

Both existing mega kernels require a 32-AI-core launch configuration. On a
device reporting a different default, call `deep_gemm_mega_mhc.set_num_sms(32)`
and `deep_gemm_mega_moe.set_num_sms(32)` before using them (after selecting the
NPU). Setting `deep_gemm.set_num_sms` does not configure the standalone packages.

## Coexistence boundaries

The standalone wheels own no files in `deep_gemm/`; they do not monkey-patch it,
and installation/uninstallation cannot replace its Python modules or extension.
Each extension registers just its operator plus shared runtime controls. Kernel
headers are bundled under each package for JIT compilation; the header bundle
is deliberately complete rather than a fragile manually maintained include list.

Host C++ namespaces, RTTI and allocation pools are distinct per standalone
package. MoE also uses a separate HCCL memory-tag prefix so its registration
counter cannot collide with the full package on a shared communicator.
Hidden symbols, non-GNU-unique symbols and local linker binding prevent
extension-global state from being interposed by the full package. DeepJIT uses
its module-local Python type and a package-specific initialization signature.
JIT source and device namespaces are unchanged. The `DG_*` environment settings
remain process-wide defaults; runtime setters apply to the package you call.

Tensors may be passed between operators. `SymmBuffer` handles are owned by the
MoE implementation that created them: use the matching standalone `SymmBuffer`
with standalone MoE, not a native handle created by another package/version.
This is coexistence, not an automatic replacement of `deep_gemm`'s operators.
The fork's extra MoE options remain available; arbitrary future upstream API or
binary ABI changes are not covered. Rebuild wheels for the target toolchain.

## Validation

CPU packaging tests (no torch required; initialized submodules required):

```bash
python tests/test_operator_packaging_cpu.py
```

Install an official `deepseek-ai/DeepGEMM-Ascend` wheel and both standalone wheels
in an isolated test environment, then run from outside either source directory:

```bash
python /path/to/repo/scripts/check_operator_coexistence.py \
  --wheels /path/to/full.whl /path/to/mhc.whl /path/to/moe.whl
```

This checks wheel file collisions, all six import orders, exported APIs,
upstream parameter compatibility, native type independence, lazy NPU import,
and runtime-state isolation. It does not replace device correctness testing.

For a small device test against the installed full package and the existing
MHC PyTorch reference, run from outside the checkout:

```bash
python /path/to/repo/tests/test_operator_wheels_npu.py
# Optionally exercise shared-communicator registration across multiple devices:
DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV \
  torchrun --standalone --nproc-per-node=2 /path/to/repo/tests/test_operator_wheels_npu.py --moe-only
```

Use the deployment's HCCL network interface and port settings. The AIV channel
mode is required for the full-package UBMEM backend on the tested CANN setup.

The test covers MHC row/column scale layouts, a full-package BF16 GEMM, and
standalone/full MoE with LL enabled and disabled at 1 and 33 tokens per rank.
It keeps both MoE buffer implementations alive on the same HCCL communicator.
