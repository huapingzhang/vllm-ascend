# [BugFix][Platform] Preserve user `compilation_config.custom_ops`

### What this PR does / why we need it?

On Ascend A2/A3/A5, `_setup_worker_and_scheduler()` unconditionally executes
`vllm_config.compilation_config.custom_ops = ["all"]`. This runs after vLLM has
normalized the user configuration and discards both the base mode and per-op
directives from `--compilation-config custom_ops`. For example,
`["all", "-SiluAndMul"]` becomes `["all"]`, and an explicit `"none"` becomes
`"all"`, so Ascend OOT ops cannot be toggled.

This PR moves the Ascend default into
`NPUPlatform.apply_config_platform_defaults()`: append `"all"` only when the
device has `HardwareCapability.AUTO_ENABLE_CUSTOM_OPS` and the list contains
neither `"all"` nor `"none"`. The whole-list assignment during
worker/scheduler setup is removed. This keeps the device default while no
longer overriding an explicit user choice.

Fixes #<issue-number>

### Does this PR introduce _any_ user-facing change?

Yes, as a bug fix:

- With no `custom_ops`, A2/A3/A5 still end up with `["all"]`, as before.
- A list with an explicit base mode (e.g. `["all", "-SiluAndMul"]`,
  `["none", "+SiluAndMul"]`) is now preserved instead of being silently reset.
- A list with only per-op directives (e.g. `["-SiluAndMul"]`) gets the Ascend
  base mode appended, producing `["-SiluAndMul", "all"]`.
- 310P lacks `AUTO_ENABLE_CUSTOM_OPS` and is unchanged.
- Narrow side effect: with an explicit `backend=inductor` and no user
  `custom_ops`, the final list is still `["all"]`, but the optimization-level
  defaults `fuse_norm_quant` / `fuse_act_quant` change from `False` to `True`,
  because those defaults are evaluated between the two platform hooks and read
  `custom_ops`.

### How was this patch tested?

**Unit tests** (`tests/ut/test_platform.py`):

- `test_custom_op_defaults_preserve_user_settings`: A2/A3/A5 × seven inputs,
  including empty, `all`/`none` only, disable-only, `all`+disable,
  `none`+enable, and multiple per-op directives.
- `test_custom_op_defaults_idempotent`: applying the platform defaults twice
  does not duplicate `"all"`.
- `test_custom_op_defaults_skip_310p`: verifies 310P gets no injected default.
- `test_setup_worker_and_scheduler_preserves_custom_ops`: verifies the
  worker/scheduler stage no longer replaces the list for empty, `all`,
  `all`+disable, and `none`+enable inputs.

```bash
pytest -q tests/ut/test_platform.py -k custom_op
pytest -q tests/ut/test_platform.py
```

Results on an Ascend910 host:

```text
targeted: 5 passed, 146 deselected
full file: 150 passed, 1 skipped
```

**Real-NPU verification** (Ascend910 / A2, Qwen3-0.6B):

- Config check: `EngineArgs(... custom_ops=["all", "-SiluAndMul"])` now
  yields `['all', '-SiluAndMul']`, and `is_custom_op_enabled("SiluAndMul")`
  is `False`.
- Dispatch check: the same `SiluAndMul` module dispatches to
  `forward_native`, with `torch_npu.npu_swiglu` called 0 times.
- Serving check: `vllm serve` with the same flag logs
  `disabled custom ops: Counter({'SiluAndMul': 28})`, starts successfully,
  and `/v1/chat/completions` returns normally.

**CPU-isolated verification** (`repro/check_custom_ops_override.py`): loads the
real `hardware_profile.py` capability sets and executes the extracted real
platform function bodies. A2/A3/A5 preserve user settings after the fix; 310P
is unchanged before and after.

Full Qwen3-0.6B `LLM.generate()` end-to-end inference was not run locally; a
real generation CI case is recommended, asserting that `SiluAndMul` appears
under `disabled custom ops` in DEBUG logs.

- vLLM version: 0.30.0
- vLLM main: ced6857afa0ea7b2e3f0846a62e1394e90f15607
