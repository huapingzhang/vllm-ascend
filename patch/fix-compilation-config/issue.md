# [Bug]: Platform init overwrites `--compilation-config custom_ops` with `["all"]` on Ascend A2/A3/A5

## Your current environment

<details>
<summary>The output of `python collect_env.py`</summary>

```text
vllm-ascend: v0.30.0rc2 (8fde6d4e3); origin/main has the same code
Task snapshot: 34253261a4504c281969b2f66991dec460ab0cb3
vLLM: 0.30.0 (ced6857afa0ea7b2e3f0846a62e1394e90f15607)
Task vLLM snapshot: 65ada0c40e18d1100deee9c3deb351326a309e82
Device: Ascend A2 / A3 / A5 (standard path); 310P is unaffected
CANN: 9.2.0
torch: 2.10.0
torch_npu: 2.10.0.post7
```

</details>

## 🐛 Describe the bug

On Ascend A2/A3/A5, the per-op selection list passed through
`--compilation-config '{"custom_ops": [...]}'` is silently replaced wholesale
with `["all"]` during platform initialization.

For example, `["all", "-SiluAndMul"]` should disable the Ascend OOT
`SiluAndMul` implementation so a Qwen3 MLP uses `forward_native()`. Instead the
effective list becomes `["all"]`, and `AscendSiluAndMul.forward_oot()`
(`torch_npu.npu_swiglu`) still runs, making accuracy/latency A/B tests on the
fused SwiGLU impossible. An explicit `"none"` base mode is silently changed
back to `"all"` as well.

The override happens during config normalization, produces no error, and is not
visible as a startup failure.

### Reproduction 1: Python config check

No weights or inference requests are needed; the script only checks the
effective config after initialization.

```bash
python - /path/to/Qwen3-0.6B <<'PY'
import sys

from vllm.config import CompilationConfig
from vllm.engine.arg_utils import EngineArgs

config = EngineArgs(
    model=sys.argv[1],
    enforce_eager=True,
    compilation_config=CompilationConfig(custom_ops=["all", "-SiluAndMul"]),
).create_engine_config().compilation_config

print(config.custom_ops)
assert not config.is_custom_op_enabled("SiluAndMul")
PY
```

Observed:

```text
['all']
Traceback (most recent call last):
  ...
AssertionError: SiluAndMul was not disabled
```

### Reproduction 2: `vllm serve` and DEBUG logs

Start a service with the same `custom_ops` setting:

```bash
ASCEND_RT_VISIBLE_DEVICES=1 VLLM_LOGGING_LEVEL=DEBUG \
  vllm serve /path/to/Qwen3-0.6B \
  --served-model-name qwen3 --host 127.0.0.1 --port 8123 \
  --dtype bfloat16 --max-model-len 128 --max-num-seqs 1 \
  --max-num-batched-tokens 64 --gpu-memory-utilization 0.08 \
  --enforce-eager \
  --compilation-config '{"custom_ops":["all","-SiluAndMul"]}'
```

Observed in the startup logs:

```text
DEBUG ... enabled custom ops: Counter({'RMSNorm': 113, 'SiluAndMul': 28,
                                        'RotaryEmbedding': 1, 'ApplyRotaryEmb': 1})
DEBUG ... disabled custom ops: Counter()
```

`SiluAndMul` is recorded under `enabled custom ops`, although the user asked to
disable it with `-SiluAndMul`.

Expected behavior: the user-provided list is preserved.
`is_custom_op_enabled("SiluAndMul")` should return `False`, and the DEBUG logs
should put `SiluAndMul` under `disabled custom ops`. The platform should append
`"all"` only when the user has not selected a base mode (`all`/`none`) and the
device needs the Ascend default; an explicit `none`, explicit disables, and
explicit enables must all be preserved.
