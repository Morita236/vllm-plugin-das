# Qwen vision inference on HCU

The three switches below default to off. Set them before the worker starts. The changes apply to models using the Qwen3 vision classes in vLLM. Validation used the BF16 vision encoder in Qwen3.6-35B-A3B-W4A8 on gfx936 with the DTK build of PyTorch 2.11 and vLLM 0.28.1.

| Environment variable | Effect |
| --- | --- |
| `VLLM_HCU_VISION_POS_EMBED_REUSE` | Interpolate positional embeddings once per unique positive integer grid within one inference call. Restore the original order and multiplicity. |
| `VLLM_HCU_VISION_COMPILE_BLOCK` | Compile the existing vision block forward with dynamic shapes and explicit precision casts in Inductor. |
| `VLLM_HCU_VISION_AUTOTUNE_NORM` | Enable Inductor multi-kernel selection within the compiled block. Requires block compilation. |

## How to compare

Use one fixed serving command and client workload. Run with all three flags off to establish a baseline. To isolate reduction selection, compare the two settings below, restarting the service between runs.

```bash
export VLLM_HCU_VISION_POS_EMBED_REUSE=1
export VLLM_HCU_VISION_COMPILE_BLOCK=1
export VLLM_HCU_VISION_AUTOTUNE_NORM=0
bash "$SERVE_SCRIPT"
```

After stopping the first server, launch the second in the same shell.

```bash
export VLLM_HCU_VISION_AUTOTUNE_NORM=1
bash "$SERVE_SCRIPT"
```

Use identical model, image frames, resolution, prompts, decoding parameters, client concurrency and review policy. Compare completed business rows and output tokens alongside requests per minute when requests can trigger additional reviews. Keep startup and warmup outside the timed workload. Repeat with the same cache directory to exercise a warm restart.

## Scope and numerical behavior

Position reuse is local to a call and does not persist image features or weights. Both optimizations use the original implementation during training or with autograd enabled. Block compilation also bypasses CPU and non-BF16 inputs, active CUDA graph capture, and compilation already managed by vLLM or an outer compiler. Compiler failures propagate to the caller.

The tested vision width is 1152. With multi-kernel selection, Inductor benchmarks persistent and non-persistent reductions. On the tested DTK stack, deserializing a cached FX graph could access a Triton function before its hash lock was restored. Only the tuned block disables local and remote FX graph caching. Kernel caching remains enabled. Cold startup time may increase.

Position reuse produced identical embeddings in the tested cases. Compiled BF16 outputs can differ from eager execution. Reduction selection can also change rounding. Check application accuracy and positive-class recall before deploying. To roll back, unset all three flags and restart the workers.

## Tests

```bash
python3 -m pytest -q tests/runtime_patch/test_vision_framework.py tests/runtime_patch/test_flash_attention_and_pp.py
```

The portable tests cover opt-in behavior, repeated and reordered grids, weight updates, compilation guards and cache options. Use a real checkpoint to verify output stability across processes and compare against the original inference path.
