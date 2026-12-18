# Inference recipes

Each recipe is a standalone Python script that can run through `colab-ultra exec -f`. The launcher sends the script's contents to the VM. Shared helpers belong in `colab_ultra/remote/`. Run `colab-ultra sync-remote` after changing them.

With `-p tiles`, the VM starts in `/content/drive/MyDrive/ColabUltra/tiles/code`. It reads `prompts.json` there and publishes images under `../runs/<run_name>/`. The scripts add `/content/drive/MyDrive/ColabUltra/scripts` to `sys.path` and import `cu_remote`. Locally, they can import the same sources from a checkout.

```json
{
  "run_name": "first_batch",
  "width": 1024,
  "height": 1024,
  "prompts": [{"slug": "tile_01", "prompt": "A fishing boat in morning fog"}]
}
```

Run from the checkout to validate the JSON and see the download and inference plan. The MiniMax-H3 recipe and template accept `--dry-run` or `CU_DRY_RUN=1`. A dry run needs only Python and leaves the output directory untouched.

```bash
H3_PROMPTS_JSON=~/ColabUltra/tiles/code/prompts.json python3 recipes/minimax_h3_infer.py --dry-run
H3_PROMPTS_JSON=~/ColabUltra/tiles/code/prompts.json CU_DRY_RUN=1 python3 recipes/minimax_h3_infer.py
```

- **Heterogeneous H3 pipeline** (`h3_pipeline_worker.py`) runs `embed`, `dit`, `vae`, or dual-GPU concurrent `embed_vae` workers using Drive tar shards (`code/pipeline_worker.json`, `--dry-run` supported). On 2×T4 it offloads the tail 14 TE layers to pinned CPU RAM so `embed` and `float32` `vae` run concurrently, while `dit` runs `int8_convrot` or `bf16` on L4/A100 with versioned Triton/Inductor compile cache persistence.
- **Qwen-Image-2.1-Turbo pipeline** (`qwen21_pipeline_worker.py`) runs text-to-image and RGBA edits across `embed`, `dit`, and `vae` stages using Drive tar shards. The `dit` worker supports `int8_convrot` with Comfy-Org's pre-quantized checkpoint (~6.8 GiB) or `bf16`, with versioned compile cache persistence. With `regional` compilation and SageAttention 1.0.6 (`sm >= 80`), INT8-ConvRot runs at ~1.0 s/step at 1024×1024 and handles 2048×2048 T2I/I2I on L4 without OOM. The `vae` worker decodes in `fp16` with `channels_last`, automatically tiles above 1024 px (1152 px tiles, 1024 px stride), and falls back to `fp32` on non-finite output. Its CPU save pool handles encoding and Drive uploads. An explicit `save_workers` takes precedence over `vae_upload_workers`. On Kaggle 2×T4, `embed_vae` caps the encoder at 12 GiB on GPU 0 while GPU 1 decodes. Preview the shard settings and model scope with `python3 recipes/qwen21_pipeline_worker.py --dry-run --role embed_vae`.
- **Standalone Qwen-Image-2.1-Turbo** (`qwen21_turbo_infer.py`) uses the `qwen21_infer` package published by `colab-ultra sync-remote` and a pre-staged `bf16` checkpoint from the shared Drive model library. It benchmarks eight-step text-to-image and RGBA edits on Colab L4, including a comparison with and without Prefix KV Cache. Preview the run locally with `python3 recipes/qwen21_turbo_infer.py --dry-run`.
- **SeedVR2 7B upscaler pipeline** (`seedvr2_pipeline_worker.py`) runs spatial-tiled image restoration/upscaling across `embed`, `dit`, `vae`, `embed_vae` (dual-GPU `T4x2`), or `all` roles using `cu_remote.tiling` and `seedvr2_infer`. It merges LoRA weights offline before packing (`--quant-mode {none,int8_convrot,fp8_e4m3}`), preserves `blocks.35` in `bf16` (keep default `--quant-txt` enabled; `--no-quant-txt` costs `+3.69 GB` VRAM and is slower), uses zero-sync `BucketedVarlenAttention` + `sageattention==1.0.6`, Priority 2 fused ops (`FusedRMSNorm`, `FastAdaSingle`, `FastNaRotaryEmbedding3d`, Triton H4-ConvRot), and `patch_vae_t1_conv2d` with automatic `fp32` fallback on T4 `fp16` non-finite outputs. On L4, `int8_convrot` with `--dit-batch-size 4` runs at `1.25 s/tile` (`9.64 GB` VRAM vs `15.75 GB` `bf16`), and decoupling `embed_vae` to free Kaggle `T4x2` cuts 4,211-tile L4 cost by ~55%. Preview locally with `python3 recipes/seedvr2_pipeline_worker.py --dry-run --role embed_vae`.
  See the [SeedVR2 inference benchmarks](../references/seedvr2-infer-benchmarks.md) for measured L4 and T4 performance.
- **Standalone H3** (`minimax_h3_infer.py`) uses the `h3_infer` package published by `colab-ultra sync-remote`. Sync publishes the bundled `engines/h3_infer` package or uses `H3_INFER_SOURCE` pointing to a custom `h3_infer` directory. The recipe caches Stage 1 Qwen3-VL embeddings under `data/h3_embeds_cache/`, supports `edit_image` with one or more references, keeps the DiT resident across the batch, and batches up to 64 tiles per 2K VAE decode. It defaults to PNG, `skip_existing: true`, and `attention_backend: "auto"`. On GPUs with `sm >= 80`, auto installs `sageattention==1.0.6` if missing and prefers SageAttention, then FlashAttention, then SDPA. Older GPUs use SDPA.
  See the [H3 inference benchmarks](../references/h3-infer-benchmarks.md) for measured performance.
- **Custom inference** starts with `_template.py`, which calls `models.ensure` to fetch missing weights into the shared Drive library and copy them to local storage before inference. Keep config validation and dry-run handling before package installation, downloads, GPU imports or output writes:
  1. Edit `MODELS` and implement `infer(item, out_path)` in `_template.py`.
  2. Dry-run locally (`python3 recipes/_template.py --dry-run`), then run remotely (`colab-ultra exec -s NAME -p PROJECT -f recipes/_template.py`).

```bash
colab-ultra exec -s l4 -p tiles -f recipes/minimax_h3_infer.py --timeout 7200
```

Set the same `run_name` in `code/pipeline_worker.json` on all workers. Plan with `colab-ultra shard plan -p tiles --run-name first_batch`. The run manifest fixes task order and shard membership. Embed and DiT publish complete archives under `runs/first_batch/embeds/` and `latents/`. VAE writes images and timing JSON in the run directory.

For two DiT workers, pass `--worker-count 2 --worker-index 0` and `--worker-count 2 --worker-index 1` respectively. Use `--shard-range 5-10` for an inclusive subset or `--order reverse` to start at the other end. The corresponding environment variables are `COLAB_ULTRA_WORKER_COUNT`, `COLAB_ULTRA_WORKER_INDEX`, `COLAB_ULTRA_SHARD_RANGE` and `COLAB_ULTRA_SHARD_ORDER`. Workers wait for upstream shards by default. Use `--no-wait-for-upstream` to process only available inputs. Resume by running the same stage again.

## Writing a shard stage

Copy `recipes/shard_pipeline_template.py` and preview it with `python3 recipes/shard_pipeline_template.py --dry-run` or `CU_DRY_RUN=1`. The example normalizes prompt text and packs the resulting bytes in the embed archive. Replace its `StageHandler.load`, `compute` and `save` methods for your workload. Keep model calls and device-to-host copies in `compute`. Intermediate saves return a local member path and metadata. For batches, implement `compute_batch(items, progress)` and return one host result per input, in order.

`cu_remote.pipeline.ShardPipeline` reads the run manifest, preloads the next ready input archive, and publishes one completed archive at a time. Pass a `PipelineConfig` to bound memory and scratch space. The H3 and Qwen workers expose `--prefetch-workers`, `--prefetch-buffer`, `--save-workers`, `--save-buffer`, `--shard-prefetch`, and `--shard-publish-workers`. Zero workers select synchronous execution for that stage. Zero shard prefetch disables archive lookahead.

Shard logs report item counts, compute seconds, item read/write waits and shard input/output waits. The GPU duty-cycle estimate (`gpu`) divides main-thread compute time by the sum of those five durations. For an in-memory task iterable, `run_item_pipeline` reports the same timings and accepts a handler or legacy `process(task, progress)` function.
