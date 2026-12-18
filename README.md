# Colab Ultra

在本机用一套命令统一调度 **Google Colab（CPU / GPU / TPU）** 与 **Kaggle 免费双卡 T4×2**：把代码送到云端前台执行、实时落盘日志、自动回传产物，并用硬件功耗、磁盘 I/O 与任务心跳守住算力防空烧。

![Colab Ultra 工作区与算力监控](assets/colab-ultra-overview.jpg)

---

## 核心能力

- **算力防空烧与真关机**：持续监控 GPU 功耗、CPU、磁盘 I/O 与任务心跳，低负载自动告警并拉闸，支持独立 VPS 哨兵防本机休眠失联；关机时向云端核验真实释放（含孤儿实例），避免假关机持续扣费。
- **免费双卡优先与智能路由**：请求普通 T4 时默认优先路由免费 Kaggle 双卡 T4×2，失败自动回退 Colab，并在有免费额度仍手动选付费渠道时给出费率提示。
- **Drive 分片流水线**：Kaggle 双卡可同时运行 embed 和 VAE，Colab L4 负责 DiT。各阶段通过 Drive 中的 tar 分片交接；本地看板显示分片进度、worker 心跳和 GPU 遥测。
- **前台长连接与断连可恢复**：通过 Jupyter WebSocket 前台执行脚本，保持内核持续活跃以规避平台空闲回收；支持网络抖动自动重试，以及断连或内核繁忙时随时回看实时日志。
- **全局共享模型库、64 路高速暂存与编译缓存**：多项目共用 `ColabUltra/models/` 与清单校验，避免重复下载；Colab 端通过短效 Drive Token 走 64 路并发 Drive HTTP API 拉取模型至本地 NVMe（失败自动回退 FUSE），并将 Triton / Inductor 编译缓存按架构与版本持久化至 Drive（`.cache/`）。
- **独立推理引擎分层（`engines/`）**：内置三个纯 PyTorch 推理引擎，`engines/h3_infer/`（MiniMax-H3）、`engines/qwen21_infer/`（Qwen-Image-2.1-Turbo，8 步蒸馏、Prefix KV Cache、RGBA `channels_last` VAE）与 `engines/seedvr2_infer/`（SeedVR2 7B 超分/修复，离线 LoRA 合并、`int8_convrot` / `fp8_e4m3`、融合 RMSNorm/Ada/RoPE 算子与 `cu_remote.tiling` 空间分块）。三者共用 `engines/shared_ops/` 中的 cuBLASLt INT8-ConvRot（含 Triton 融合 4 点蝶形 H4 旋转量化核）与反量化算子，与调度底座解耦并随 `sync-remote` 自动分发。
- **原生适配 AI Agent 协作**：长任务结束或出错即自动唤醒调用方（无需轮询），提供结构化 JSON 状态与日志输出，并支持本地零算力 `--dry-run` 预检。

---

## 3 分钟快速上手

在 Mac 上准备好 Python、`uv` 与 Google Cloud CLI（`gcloud`）。需要本地与云盘双向同步时，用 Google Drive for Desktop 登录同一 Google 账户；使用免费双卡时将 Kaggle API Token 放入 `~/.kaggle/access_token`。

在仓库根目录执行安装（已有 `~/.local/bin/colab-ultra` 软链可跳过 `ln -s`）：

```bash
uv tool install --with requests --with rich --with websocket-client google-colab-cli==0.8.0
mkdir -p ~/.local/bin
ln -s "$PWD/colab_ultra/breaker.py" ~/.local/bin/colab-ultra
export PATH="$HOME/.local/bin:$PATH"
colab-ultra init --with-drive-scope
```

随后按最小闭环跑通全流程：

```bash
colab-ultra up -s demo
colab-ultra exec -s demo -f workflows/check_env.py
colab-ultra logs -s demo -n 20
colab-ultra down -s demo
```

在项目的 `code/pipeline_worker.json` 中设置 `run_name`，将含有唯一 `slug` 和 `prompt` 的任务放入 `code/prompts.json`。以下命令为同一运行生成清单、查看进度和预览清理范围。

```bash
colab-ultra shard plan -p tiles --run-name landscapes --shard-size 100
colab-ultra shard status -p tiles --run-name landscapes
colab-ultra shard clean -p tiles --run-name landscapes --stage embed
colab-ultra dashboard --project tiles --run-name landscapes
```

自定义分片任务可以复制 `recipes/shard_pipeline_template.py`，继承 `cu_remote.pipeline.StageHandler` 实现 CPU 读取、主线程计算和 CPU 写入。用 `PipelineConfig` 设置预读和写入缓冲区，再交给 `ShardPipeline` 运行。每个分片日志中的 `gpu` 是主线程计算耗时占计算与等待总耗时的比例；`wait_load`、`wait_save`、`shard_in` 和 `shard_out` 分别显示等待任务读写和分片交接的秒数。

> 完整子命令与参数说明以 CLI 实时帮助为准，运行 `colab-ultra --help` 或 `colab-ultra <子命令> --help` 查看；完整命令约定与 Agent 协作规范见 [SKILL.md](SKILL.md)。

---

## 工作区目录约定

本机 `~/ColabUltra/` 映射 Google Drive 的 `MyDrive/ColabUltra/`；Colab 挂载在 `/content/drive/MyDrive/ColabUltra/`，Kaggle 在本地磁盘模拟同名路径并自动同步：

```text
~/ColabUltra/
├── models/                    所有项目共用的全局模型库（按 <模型>/<量化版本>/ 与 manifest.json 组织）
├── .cache/                    按 GPU 架构与 PyTorch/Triton 版本隔离的编译缓存
├── scripts/
│   ├── cu_remote/             VM 上直接 import 的共享运行库（含 tiling 空间分块）
│   ├── shared_ops/            由 `sync-remote` 自动同步的公共算子
│   ├── h3_infer/              MiniMax-H3 推理引擎
│   ├── qwen21_infer/          Qwen-Image-2.1-Turbo 推理引擎
│   └── seedvr2_infer/         SeedVR2 7B 超分/修复引擎
└── <项目>/
    ├── code/                  任务脚本与配置
    ├── data/                  输入数据
    └── runs/                  输出产物（自动保留/回传至本机）
```

---

## 仓库导航与参考文档

| 路径 / 文档 | 说明 |
| --- | --- |
| `colab_ultra/` | 本机 CLI、调度与生命周期管理、Drive 分片（`shard_cli.py`）、Web 看板（`dashboard.py`）及 VM 共享运行库（`remote/`） |
| `engines/` | 纯 PyTorch 推理引擎 `engines/h3_infer/`、`engines/qwen21_infer/`、`engines/seedvr2_infer/` 与公共算子 `engines/shared_ops/` |
| `recipes/` | 异构流水线 Worker（`h3_pipeline_worker.py`、`qwen21_pipeline_worker.py`、`seedvr2_pipeline_worker.py`）、单机推理配方与自定义模板，详见 [recipes/README.md](recipes/README.md) |
| `workflows/` & `tools/` | 环境自检、初始化与模型迁移等辅助脚本 |
| [SKILL.md](SKILL.md) | 完整命令约定、硬件路由规则、Agent 零轮询协作规范与实机踩坑记录 |
| [references/](references/) | 专题参考文档目录（硬件规格、H3 基准 [h3-infer-benchmarks.md](references/h3-infer-benchmarks.md)、SeedVR2 基准 [seedvr2-infer-benchmarks.md](references/seedvr2-infer-benchmarks.md)、共享模型库规范、NVMe 暂存基准等） |
