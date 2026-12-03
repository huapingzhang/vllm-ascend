# vLLM Ascend A2/A3 的 `custom_ops` 配置被覆盖

## 待审查的问题

在 Ascend A2 和 A3 上，用户通过 `--compilation-config` 传入 `custom_ops` 后，平台初始化会把整个列表重置为 `["all"]`。例如，`["all", "-SiluAndMul"]` 本应关闭 `SiluAndMul` 的 Ascend 自定义实现，但最终生效的配置只剩 `["all"]`。

本文对照的 vLLM Ascend 上游快照为 `34253261a4504c281969b2f66991dec460ab0cb3`，该快照配套的 vLLM main 提交为 `65ada0c40e18d1100deee9c3deb351326a309e82`。本地工作树包含待审查的修复。 [Ascend 上游快照](https://github.com/vllm-project/vllm-ascend/tree/34253261a4504c281969b2f66991dec460ab0cb3) · [vLLM 版本锁定文件](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/.github/vllm-main-verified.commit)

## 根因和调用路径

1. vLLM 将 `--compilation-config '{"custom_ops":["all","-SiluAndMul"]}'` 保存到 `CompilationConfig.custom_ops`。`all` 和 `none` 是基础模式，带 `+` 或 `-` 前缀的条目控制单个算子。上游支持 `all` 加禁用项，以及 `none` 加启用项。 [字段定义](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/config/compilation.py#L552)
2. `VllmConfig` 先调用 `current_platform.apply_config_platform_defaults(self)`。如果列表里没有 `all` 或 `none`，上游随后补上通用基础模式。在配置初始化的后段，vLLM 调用 `current_platform.check_and_update_config(self)`，Ascend 平台在这里调用 `_setup_worker_and_scheduler()`。 [默认值处理](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/config/vllm.py#L1802) · [平台配置入口](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/config/vllm.py#L2022) · [Ascend 调用点](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/vllm_ascend/platform.py#L889)
3. 上游快照中的 `_setup_worker_and_scheduler()` 执行下面的赋值。A2 的 `capabilities` 包含 `_STANDARD_CAPABILITIES`，A3 通过 `_A3_CAPABILITIES` 继承同一组能力。由于其中包含 `AUTO_ENABLE_CUSTOM_OPS`，两种设备都会覆盖列表。 [问题代码](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/vllm_ascend/platform.py#L1823) · [设备能力配置](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/vllm_ascend/device/hardware_profile.py#L381)

```python
if get_current_hardware_profile().supports(HardwareCapability.AUTO_ENABLE_CUSTOM_OPS):
    vllm_config.compilation_config.custom_ops = ["all"]
```

## 如何影响 Qwen3-0.6B

Qwen3 的 MLP 在 `gate_up_proj` 之后调用 `SiluAndMul`。Ascend worker 初始化时注册 `AscendSiluAndMul`，注册名为 `SiluAndMul`。上游 `CustomOp.register_oot()` 会把这个名字赋给注册类，因此 `-SiluAndMul` 能精确匹配 `CustomOp.enabled()` 的检查。 [Qwen3 MLP](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/model_executor/models/qwen3.py#L99) · [Ascend 注册表](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/vllm_ascend/utils.py#L970) · [上游注册逻辑](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/model_executor/custom_op.py#L302)

| `CustomOp` 读取到的配置 | `SiluAndMul` 的前向实现 |
| --- | --- |
| `["all", "-SiluAndMul"]` | `forward_native()`，在输入张量所在设备执行 PyTorch SiLU 和逐元素乘法。 |
| `["all"]` | `AscendSiluAndMul.forward_oot()`，调用 `torch_npu.npu_swiglu(x)`。 |

当用户想通过开关融合 SwiGLU 来定位精度或延迟问题时，覆盖会让两组实验都执行 `npu_swiglu`。`["all"]` 是合法配置，所以这个症状不依赖服务报错，也不需要构造错误输入。已有用户在 Qwen3-0.6B 的启动命令里用 `custom_ops` 选择算子。该记录报告的是模型启动问题，可作为参数实际使用的例子。 [算子分发](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/model_executor/custom_op.py#L154) · [原生实现](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/model_executor/layers/activation.py#L127) · [Ascend 实现](https://github.com/vllm-project/vllm-ascend/blob/34253261a4504c281969b2f66991dec460ab0cb3/vllm_ascend/ops/activation.py#L37) · [参数用例 #7264](https://github.com/vllm-project/vllm-ascend/issues/7264)

## A2 和 A3 最小复现

在 A2、A3 各一台已安装对应 vLLM 和 vLLM Ascend 的机器上，用同一段脚本分别跑上游基线和本地修复。把模型路径换成实际的 Qwen3-0.6B 目录。脚本初始化引擎配置，读取模型配置即可，无需加载权重或发推理请求。`enforce_eager=True` 让复现走 eager 配置，算子选择仍由 `custom_ops` 控制。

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

- **修复前预期**打印 `['all']`，断言失败。
- **修复后预期**打印 `['all', '-SiluAndMul']`，断言通过。

脚本验证的是初始化后的有效配置。若需要验证真实模型的算子分发，可在两版启动同一个模型并检查 DEBUG 日志中的 `enabled custom ops` 和 `disabled custom ops` 是否把 `SiluAndMul` 记录在预期一侧。 [算子状态日志](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/config/compilation.py#L1382)

## 本地修复与验证状态

本地修复把 `all` 的默认值移到 `NPUPlatform.apply_config_platform_defaults()`，仅当设备支持相应默认行为、列表又缺少 `all` 和 `none` 时追加 `all`，并移除 worker 配置阶段的整个列表赋值。先于 vLLM 的通用默认值处理执行，可以保留用户明确选择的模式，也能给只有单算子指令的列表补上 Ascend 默认模式。改动见 `vllm_ascend/platform.py`，回归测试见 `tests/ut/test_platform.py` 中的 `test_custom_op_defaults_preserve_user_settings`。

| 输入 | 本地修复后平台配置 |
| --- | --- |
| `[]` | `["all"]` |
| `["-SiluAndMul"]` | `["-SiluAndMul", "all"]` |
| `["all", "-SiluAndMul"]` | `["all", "-SiluAndMul"]` |
| `["none", "+SiluAndMul"]` | `["none", "+SiluAndMul"]` |

CPU 隔离脚本加载了仓库中的实际硬件配置和平台函数，对其余依赖使用替身。脚本在修改前观察到 A2 和 A3 都把显式禁用配置覆盖为 `["all"]`，修改后两种设备各四组用例均通过。正式仓库 pytest 因本地缺少 `vllm` 依赖未能启动，A2/A3 实机和端到端推理仍待验证。

此前在 `vllm-project/vllm-ascend` 检索了 `custom_ops` 与 `override`、`disable`、`ignored`、`SiluAndMul` 等关键词的组合，以及 `AUTO_ENABLE_CUSTOM_OPS`。当时未找到专门跟踪这一覆盖问题的 issue 或正在修复它的 PR，提交前应重新查重。 [Issue 检索](https://github.com/vllm-project/vllm-ascend/issues?q=is%3Aissue+%22custom_ops%22) · [开放 PR 检索](https://github.com/vllm-project/vllm-ascend/pulls?q=is%3Apr+is%3Aopen+%22custom_ops%22)

## 请独立审查

- 核对上游两个平台钩子的调用顺序、A2/A3 的能力继承和 `SiluAndMul` 的实际注册名，确认复现走到了被覆盖的配置。
- 核对默认值前移后，vLLM 在两个钩子之间处理的优化级别、图模式和量化配置是否产生额外行为变化，尤其是未显式传入 `custom_ops` 时。
- 判断 `EngineArgs.create_engine_config()` 断言是否足以作为最小复现，以及 PR 是否还应补上 A2 和 A3 的真实算子分发日志。
- 对照最新上游和开放 PR 查重。若发现同类修复，请列出链接并说明它覆盖了哪些输入或设备。
