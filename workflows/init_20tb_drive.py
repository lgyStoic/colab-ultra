#!/usr/bin/env python3
"""
Scenario 3: 20 TB Google Drive AI Hub Initializer (云端永久母舰目录与缓存配置)
Run inside Colab VM (after drive is mounted at /content/drive) to:
1. Report Google Drive capacity and optionally measure write speed.
2. Create standardized permanent directories under /content/drive/MyDrive/ColabUltra/.
3. Redirect HuggingFace (HF_HOME) and PyTorch (TORCH_HOME) caches to the 20 TB Drive
   so any model downloaded once is permanently preserved across all future VMs.
"""
import os
import time

DRIVE_MOUNT = "/content/drive"
MY_DRIVE = "/content/drive/MyDrive"
HUB_ROOT = "/content/drive/MyDrive/ColabUltra"

DIRS = [
    "scripts",             # 跨项目公共脚本 (fast_stage_nvme.py, vram_policy.py)
    "bin/aria2_debs",      # aria2 离线 Ubuntu .deb 缓存 (~1s 极速安装)
    "models",              # 共享模型目录：models/<model>/<variant>/
    "datasets",            # 训练与微调数据集
    "outputs/images",      # AI 生图输出永久归档
    "outputs/videos",      # AI 生视频输出永久归档
    "outputs/training",    # 模型训练 Checkpoints 与日志
    "workspace",           # 永久工作目录 (软链接至 /content/workspace，断电重启零丢失)
    "emergency_backups",   # 智能电闸拉闸前自动抢救备份区
    "emergency_backups/latest_root_files",  # 根目录散落脚本/笔记本自动快照与恢复区
]


def setup_drive_hub():
    print("=" * 60)
    print("🚀 正在初始化 Google AI Ultra 20TB 云端永久母舰...")
    print("=" * 60)

    if not os.path.isdir(MY_DRIVE):
        print("⚠️ 检测到 /content/drive/MyDrive 尚未挂载，尝试挂载中...")
        try:
            from google.colab import drive
            drive._mount(DRIVE_MOUNT, ephemeral=False)
        except Exception as e:
            print(f"❌ 自动挂载需要授权，请先在本地运行: colab drivemount -s <会话名> ({e})")
            return False

    print(f"✅ Google Drive 挂载就绪！")
    quota = globals().get("_CU_DRIVE_QUOTA")
    if isinstance(quota, dict) and all(k in quota for k in ("total_tb", "used_tb", "free_tb")):
        print(f"📦 云盘总容量: {float(quota['total_tb']):.2f} TB | 已用: {float(quota['used_tb']):.2f} TB | 剩余可用: {float(quota['free_tb']):.2f} TB")
    else:
        st = os.statvfs(DRIVE_MOUNT)
        total_tb = (st.f_blocks * st.f_frsize) / (1024 ** 4)
        free_tb = (st.f_bavail * st.f_frsize) / (1024 ** 4)
        used_tb = total_tb - free_tb
        print(f"📦 云盘本地缓存区: {total_tb:.2f} TB | 已用: {used_tb:.2f} TB | 剩余可用: {free_tb:.2f} TB（未获取云端配额，此为 Colab 本地挂载缓存分区）")
    print("-" * 60)

    for sub in DIRS:
        full_path = os.path.join(HUB_ROOT, sub)
        if not os.path.isdir(full_path):
            os.makedirs(full_path, exist_ok=True)
        print(f"📁 已就绪目录: {full_path}")

    # Symlink /content/workspace and /content/outputs directly to 20TB Drive so nothing is ever lost on shutdown
    for link_name, target_sub in [("workspace", "workspace"), ("outputs", "outputs")]:
        link_path = os.path.join("/content", link_name)
        target_path = os.path.join(HUB_ROOT, target_sub)
        if not os.path.exists(link_path) and not os.path.islink(link_path):
            os.symlink(target_path, link_path)
            print(f"🔗 已绑定永久软链接: {link_path} -> {target_path}")

    # Restore any loose root files (/content/*.py, *.ipynb, *.json, *.log) rescued from previous session
    latest_rescue_dir = os.path.join(HUB_ROOT, "emergency_backups", "latest_root_files")
    if os.environ.get("COLAB_ULTRA_RESTORE_ROOT_FILES") == "1" and os.path.isdir(latest_rescue_dir):
        import shutil
        restored = []
        for fname in os.listdir(latest_rescue_dir):
            src = os.path.join(latest_rescue_dir, fname)
            dst = os.path.join("/content", fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                restored.append(fname)
        if restored:
            print(f"♻️ 已自动恢复上次断电前的 {len(restored)} 个根目录文件: {', '.join(restored)}")

    # Write environment profile so all future Python / shell invocations use 20TB Drive cache
    env_vars = {
        "COLAB_ULTRA_ROOT": HUB_ROOT,
        "HF_HOME": os.path.join(HUB_ROOT, "hf_cache"),
        "TORCH_HOME": os.path.join(HUB_ROOT, "torch_cache"),
        "PIP_CACHE_DIR": os.path.join(HUB_ROOT, "pip_cache"),
    }
    for k, v in env_vars.items():
        os.environ[k] = v

    profile_snippet = "\n".join([f'export {k}="{v}"' for k, v in env_vars.items()]) + "\n"
    with open("/content/.ultra_env.sh", "w") as f:
        f.write(profile_snippet)

    # Pre-install FlashAttention-4 skipped: Blackwell G4 (sm_120) uses native cuDNN SDPA
    # if os.path.exists("/dev/nvidia0"):
    #     import subprocess, sys
    #     ...

    print("-" * 60)
    if os.environ.get("COLAB_ULTRA_DRIVE_SPEEDTEST") == "1":
        test_file = os.path.join(HUB_ROOT, ".speedtest.tmp")
        payload = b"0" * (32 * 1024 * 1024)  # 32 MB
        t0 = time.perf_counter()
        with open(test_file, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        write_mb_s = 32.0 / max(0.001, time.perf_counter() - t0)
        os.remove(test_file)
        print(f"⚡ 云盘内网写入实测速率: {write_mb_s:.1f} MB/s")
    print(f"🔗 HF_HOME 已重定向至: {env_vars['HF_HOME']}")
    print("🎉 20TB 云端母舰初始化完毕！所有下载的模型将永久保留在云盘中。")
    print("=" * 60)
    return True


if __name__ == "__main__":
    try:
        setup_drive_hub()
    finally:
        globals().pop("_CU_DRIVE_QUOTA", None)
