# SeedVR2 7B Inference Service: Architecture, Benchmarks & Runbook

## 1. Architecture & Components

The SeedVR2 foundational inference service lives inside `colab-ultra` and syncs automatically to VMs via `colab-ultra sync-remote`:

- **Shared Spatial Tiling (`colab_ultra/remote/tiling.py` -> `cu_remote.tiling`)**:
  - `GridSpec`, `TileSpec`, `SpatialNoise` (overlap-consistent deterministic noise), `extract_tiles`, `blend_tiles` (cosine/linear feathering), and `color_stats` / `apply_global_grading`.
- **Fused Shared Ops (`engines/shared_ops/convrot.py`)**:
  - Triton `_fused_h4_convrot_quantize_kernel` for `group_size ∈ {4, 16, 64, 256}`: computes the 4-point regular Hadamard butterfly in registers and fuses rowwise `max_abs` + IEEE round-to-even `int8` quantization, eliminating intermediate BF16 activation HBM writes/reads.
- **SeedVR2 Engine (`engines/seedvr2_infer/`)**:
  - `ops/quant.py`: Offline LoRA merge (`lora_A/B`) into weights prior to quantization; supports `int8_convrot` (`Int8ConvRotLinear` + `torch._int_mm`) and `fp8_e4m3` (`FP8Linear` + `torch._scaled_mm`, auto-probing rowwise vs per-tensor on `sm >= 89`), while preserving `blocks.35` in `bf16` and casting remaining FP8 metadata/Ada/norms to `compute_dtype`.
  - `ops/attention.py`: Zero-sync `BucketedVarlenAttention` grouping equal-length windows per `shape_key`, auto-dispatching to `sageattn_2_varlen` (`sageattention==1.0.6`), `sageattn_1`, or batched PyTorch SDPA.
  - `ops/fusion.py`: Runtime op fusion (`FusedRMSNorm` via `F.rms_norm`, zero-materialization broadcast `FastAdaSingle`, cached `(cos, sin)` `FastNaRotaryEmbedding3d`, and split `ada_in`/`ada_out` calls to eliminate `MMModule` `kwargs['mode']` dynamo recompiles).
  - `vae.py`: `SeedVR2VAE` with `patch_vae_t1_conv2d` (`kt=1` Conv3d folded to Conv2d) and automatic `fp32` fallback on `fp16` non-finite outputs (for T4 `sm_75`).
  - `runtime/upstream.py` & `runtime/compile.py`: Pinned upstream `ComfyUI-SeedVR2_VideoUpscaler` (`f7362118`) without `download_weight()`, plus Drive Inductor/Triton compile cache (`cache_size_limit >= 64`).
- **Decoupled Shard Worker (`recipes/seedvr2_pipeline_worker.py`)**:
  - Supports `--role {embed, dit, vae, embed_vae, all}`, `--dit-batch-size`, `--quant-mode {none, int8_convrot, fp8_e4m3}`, `--quant-txt / --no-quant-txt`, and `cu_remote.models.ensure("seedvr2-7b-sharp", "fp8-mixed")`.

---

## 2. Verified Cloud Benchmarks (9 × `1024×1024` Tiles, `scale=1`, `v3_s2` LoRA)

Measured on `hk-seedvr2-service-bench` (`r49_c69`–`r51_c71`, `seed=42`, `t=1000.0`) with `seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors`, `ema_vae_fp16.safetensors`, and `seedvr2_7b_lora_v3_s2.safetensors` (`lora_scale=1.0`). Accuracy is measured on `r50_c70` against `r50_c70_l4_fp8_lora.png`.

### Phase 1: Single-VM Engine (NVIDIA L4, `torch 2.14.1+cu130`, SDPA)

| Config | Load (s) | Warmup (s) | Steady (`s/tile`) | Peak VRAM (GB) | `mean_drgb` vs Ref | PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_sdpa_eager` (`quant_mode="none"`) | 14.71 | 2.660 | 1.282 | 15.754 | 6.135 | 29.45 |
| `int8_convrot_eager` (`compile_mode="none"`) | 5.63 | 5.598 | 1.253 | **8.398** | **6.128** | **29.45** |
| `int8_convrot_regional` (pre-Priority 2) | 8.83 | 180.805 | 1.234 | 8.457 | 6.143 | 29.43 |

- **L4 VAE (`patch_vae_t1_conv2d`, `fp16`)**: Encode `0.479 s/tile` (`3.231 GB` VRAM); Decode `1.039 s/tile` (`5.369 GB` VRAM).
- **VRAM reduction**: `int8_convrot` cuts DiT peak VRAM by **46.7%** (`15.75 GB -> 8.40 GB`) and load time by **61.7%** (`14.71 s -> 5.63 s`) with zero accuracy loss.

### Priority 1 Ablation (L4, `int8_convrot`, `compile_mode="none"`, `sageattention==1.0.6` installed)

| Variant | Active Backend | `b=1` (`s/tile`) | `b=2` (`s/tile`) | `b=4` (`s/tile`) | `b=4` VRAM (GB) | `r50_c70` `mean_drgb` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bucketed_sdpa` (zero-sync) | `sdpa` | 1.277 | 1.277 | **1.250** | 9.874 | 6.176 |
| `bucketed_sageattn` | `sageattn_2_varlen` | 1.278 | 1.282 | 1.258 | **9.643** | 6.153 |
| `bucketed_sageattn` + `--no-quant-txt` | `sageattn_2_varlen` | 1.301 | 1.301 | 1.263 | 13.330 | 6.163 |

- **Why Priority 1 plateaued at `~1.25 s/tile`**: At `1024×1024` (`64×64 = 4096` tokens) across 36 MMDiT blocks, SeedVR2 7B is `~33.4 TFLOP` (L4 INT8/FP8 raw compute floor `~0.20–0.35 s/tile`); Priority 1's `1.250 s/tile` ceiling was dominated by non-GEMM eager/HBM overhead (unfused `CustomRMSNorm`, `AdaSingle` `repeat_interleave`, RoPE FP32/trig recomputation, and two-pass ConvRot), not raw attention FLOPs.
- **Keep `quant_txt=True` (default)**: `--no-quant-txt` is slower (`1.301` vs `1.278 s/tile`) and uses `+3.69 GB` more VRAM (`12.10 GB` vs `8.41 GB` at `b=1`) due to the large `3072×12288` text MLP.
- **Batching sweet spot**: `--dit-batch-size 4` (or `8`, `<12.5 GB` VRAM on L4) amortizes warmup (`1.254 s/tile` vs `3.03–6.66 s/tile` at `b=1`) and trims steady latency slightly; `b > 8` yields `<0.5%` marginal gain.

### Phase 2: Decoupled Heterogeneous Pipeline (Colab T4 `sm_75` + Colab L4 `sm_89`)

Kaggle `T4x2` timed out twice on `CreateKernelSession`, so `embed` and `vae` were verified on Colab `T4` (`sm_75`, identical silicon to Kaggle T4) and `dit` on Colab `L4` (`int8_convrot_eager`, `tile_size=1024`, `overlap=0`). All 9/9 tiles succeeded cleanly in `fp16` without triggering `fp32` fallback.

| Stage | VM / GPU | Items | Compute (s) | Rate (`s/tile`) | GPU Duty Cycle |
| --- | --- | ---: | ---: | ---: | ---: |
| `embed` (`vae.encode`) | Colab T4 (`fp16`) | 9 / 9 | 10.033 | 1.115 | 85.4% |
| `dit` (`int8_convrot_eager`) | Colab L4 | 9 / 9 | 13.280 | 1.476 (incl. warmup) | 86.3% |
| `vae` (`vae.decode`) | Colab T4 (`fp16`) | 9 / 9 | 20.838 | 2.315 | 94.9% |

- End-to-end `r50_c70` accuracy vs reference: **`mean_drgb = 6.167`**, **`PSNR = 29.38 dB`**.

---

## 3. Priority 2 Optimizations (Implemented & Locally Verified, Pending L4 Run)

Implemented and verified locally (`308 passed, 94 skipped` in `pytest`), pending a live Colab L4 run (L4/G4/A100 returned `503 Service Unavailable` during the Priority 2 cloud window):

1. Fused Triton H4-ConvRot-Quantize kernel (`_fused_h4_convrot_quantize_kernel`)
2. `FusedRMSNorm` (`F.rms_norm`) replacing 288 `CustomRMSNorm` calls/tile
3. Zero-materialization broadcast `FastAdaSingle` + `uniform_shapes`
4. Cached `(cos, sin)` `FastNaRotaryEmbedding3d` (0 `.tolist()` syncs)
5. Split `ada_in`/`ada_out` block forward + raised Dynamo limits (`cache_size_limit >= 64`) + `fp8_e4m3` (`torch._scaled_mm`)

- **Projected (unmeasured) L4 targets**: `~0.65–0.85 s/tile` (`int8_convrot` + `regional`, `b=4`) and `~0.45–0.70 s/tile` (`fp8_e4m3` + `regional`, `b=4`, subject to `r50_c70` accuracy gate).
- **Ready-to-run cloud verification script**: `~/ColabUltra/hk-seedvr2-service-bench/code/bench_priority2.py` (when L4 is available, run via `colab-ultra up -s l4-opt2 --gpu L4` -> `colab-ultra exec -s l4-opt2 -p hk-seedvr2-service-bench -f ...`).

---

## 4. Production Runbook & 4,211-Tile Cost Projection

### Recommended Production Commands (Heterogeneous L4 + Free Kaggle `T4x2`)

```bash
# 1. Plan shards locally
colab-ultra shard plan -p <project> --run-name prod_v1 --shard-size 100

# 2. Free Kaggle T4x2 (0 CU/h): concurrent embed (GPU 0) + vae decode (GPU 1)
colab-ultra up -s kt4 --kaggle
colab-ultra exec -s kt4 -p <project> -f recipes/seedvr2_pipeline_worker.py -- --role embed_vae

# 3. Colab L4 (1.71 CU/h): DiT only (verified stable default; shut down immediately when dit finishes)
colab-ultra up -s l4 --gpu L4
colab-ultra exec -s l4 -p <project> -f recipes/seedvr2_pipeline_worker.py -- \
  --role dit --quant-mode int8_convrot --compile-mode none --dit-batch-size 4
colab-ultra down -s l4
```

*(For multi-L4 wall-clock scaling, launch `N` L4 workers with `--worker-count N --worker-index i`. Once L4 `bench_priority2.py` confirms accuracy, switch large batches to `--quant-mode fp8_e4m3 --compile-mode regional --dit-batch-size 4`.)*

### 4,211-Tile Hong Kong Production Projection

| Deployment | L4 Time | L4 Cost | Kaggle `T4x2` Time | Status |
| --- | ---: | ---: | ---: | --- |
| Single-L4 `--role all` (`1.71 CU/h`) | ~3.24 h | **~5.54 CU** | — | Verified rates |
| Decoupled L4 `dit` + Kaggle `embed_vae` (Verified Priority 1) | ~1.47 h | **~2.51 CU** (-55%) | ~2.71 h (`0 CU/h`) | Verified rates |
| Decoupled L4 `dit` + Priority 2 (`fp8_e4m3` + `regional`) | ~0.55–0.82 h | **~0.94–1.40 CU** | ~2.71 h (`0 CU/h`) | Unmeasured target |
