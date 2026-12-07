# ASCEND-004：RoPE 对 rank-1 input 推导错误的 token 数

- 仓库：`vllm-project/vllm-ascend`
- 公开基线：`8fde6d4e335fe300e2b949aab0e31659cce0811d`
- 分类：通用上游算子缺陷
- 证据等级：`MINIMAL_REPRO`；修复后算子的回归为 `REGRESSION`

## 场景

`rope_forward_oot()` 接受单 token 的 query/key。调用方可以把一个 token
表示为 rank-1 `[num_heads * head_size]`，例如两个宽度为 1024 的 head
表示为 `[2048]`。

基线从 `query.shape[0]` 推导 token 数。对于 rank-1 输入，这个值是扁平化
的 head 宽度，而不是 token 数。随后代码执行：

```python
query.view(num_tokens, -1, head_size)
```

并失败。任何传入合法 rank-1 单 token query/key 的调用方都会进入同一个错误
reshape；某个模型的具体调用方只是问题暴露背景。

## 操作与复现

```bash
ROOT=$(mktemp -d)

git clone https://github.com/vllm-project/vllm.git "$ROOT/vllm"
git -C "$ROOT/vllm" checkout \
  ced6857afa0ea7b2e3f0846a62e1394e90f15607

git clone https://github.com/vllm-project/vllm-ascend.git \
  "$ROOT/vllm-ascend"
git -C "$ROOT/vllm-ascend" checkout \
  8fde6d4e335fe300e2b949aab0e31659cce0811d

PYTHONPATH="$ROOT/vllm:$ROOT/vllm-ascend" \
/usr/local/python3.12.13/bin/python - <<'PY'
from unittest.mock import patch

import torch
import vllm_ascend.ops.rotary_embedding as rope_module
from vllm_ascend.ops.rotary_embedding import rope_forward_oot

positions = torch.tensor([0], dtype=torch.long)

# 1 个 token、2 个 head、head_size=1024，合法的扁平宽度是 2048。
query = torch.empty(2048, dtype=torch.bfloat16)
key = torch.empty(2048, dtype=torch.bfloat16)
cos_sin_cache = torch.empty(1, 1024, dtype=torch.bfloat16)

print("module", rope_module.__file__)
print("query_shape", tuple(query.shape))

with (
    patch.object(rope_module, "HAS_TRITON", True),
    patch.object(
        rope_module,
        "rope_forward_triton",
        return_value=(query, key),
    ),
):
    rope_forward_oot(
        positions=positions,
        query=query,
        key=key,
        cos_sin_cache=cos_sin_cache,
        head_size=1024,
        rotary_dim=1024,
        is_neox_style=True,
    )
PY
```

复现直接进入公开函数
`vllm_ascend.ops.rotary_embedding.rope_forward_oot`。将
`HAS_TRITON` patch 为 `True` 是为了选择报告中的 Triton 分支，测试进程本身
不需要 NPU 硬件。patch `rope_forward_triton` 也是为了隔离执行点：异常发生在
构造该函数参数时，位于 mock function 真正执行之前。

对应基线源码位置：

```bash
grep -n -A40 '^def rope_forward_oot' \
  "$ROOT/vllm-ascend/vllm_ascend/ops/rotary_embedding.py"
```

## 实际输出

```text
module .../vllm_ascend/ops/rotary_embedding.py
query_shape (2048,)
Traceback (most recent call last):
  File "<stdin>", line 23, in <module>
    rope_forward_oot(
  File ".../vllm_ascend/ops/rotary_embedding.py", line 229, in rope_forward_oot
    query.view(num_tokens, -1, head_size),
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: shape '[2048, -1, 1024]' is invalid for input of size 2048
```

这是函数级 `OBSERVED_REPRO`：traceback 指向公开 `rope_forward_oot()` 源码，
不是另写的一段等价 reshape。复现不需要模型权重、推理服务或执行 NPU kernel。

## 为什么发生

实现假设 query 至少是二维，并且第一维等于 `num_tokens`。rank-1 单 token
输入是合法的扁平表示，但它的第一维表示 head 宽度。

普通 target 流量使用的输入布局恰好包含足够的第二维/head 结构，所以 head
宽度和 token 维度的混淆不会在每条路径上暴露。

## 影响

- 合法的 rank-1 query/key 在到达 RoPE kernel 前失败。
- 故障是确定的异常，不是静默数值损坏。
- 调用方无法使用算子声明的 rank-1 输入契约。

## 修复

从最后一维推导一个 token 的宽度；对更高 rank 输入，还要考虑 head 轴：

```python
heads_per_token = query.shape[-2] if query.ndim >= 3 else 1
token_width = query.shape[-1] * heads_per_token
num_tokens = query.numel() // token_width
```

用正确 shape 调用 Triton，计算结束后恢复原始 query/key shape。

## 验证

修复后执行：

```bash
git checkout 8fde6d4e335fe300e2b949aab0e31659cce0811d
python -m pytest -q tests/ut/ops/test_rotary_embedding.py
```

回归用例传入 rank-1 单 token、多 head query/key，检查
`rope_forward_triton` 收到 `[1, heads, head_size]`。该测试属于修复验证，
不能替代上面的原始复现。

## 上游状态

2026-12-07 未发现完全匹配的公开 issue 或 PR。提交前应重新检查当前 main。
