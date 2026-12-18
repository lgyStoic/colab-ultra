"""Copy into a project's code directory and implement the three methods below."""
import argparse
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, "/content/drive/MyDrive/ColabUltra/scripts")
try:
    from cu_remote.shards import safe_name
    from cu_remote.pipeline import PipelineConfig, ShardPipeline, StageHandler
except ModuleNotFoundError as exc:
    if exc.name != "cu_remote":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from colab_ultra.remote.shards import safe_name
    from colab_ultra.remote.pipeline import PipelineConfig, ShardPipeline, StageHandler


class PromptStage(StageHandler):
    def load(self, task):
        # CPU reader. Later stages can read the upstream member from task["_input"].
        return task["prompt"].strip()

    def compute(self, task, loaded, progress):
        # Initialize your model in main(). Move all results to CPU before returning.
        progress("normalizing")
        return " ".join(loaded.split()).encode("utf-8")

    def save(self, task, result):
        # CPU writer. Intermediate stages return a file and JSON-serializable metadata.
        path = task["_output_dir"] / (task["slug"] + ".pt")
        path.write_bytes(result)
        return path, {"bytes": len(result)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="custom_pipeline")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not safe_name(args.run_name):
        parser.error("run name must be a safe single path component")
    code = Path.cwd()
    if code.name != "code":
        code = code / "code"
    run = code.parent / "runs" / args.run_name
    config = PipelineConfig(prefetch_workers=2, save_workers=2)
    if args.dry_run or os.getenv("CU_DRY_RUN") == "1":
        print(f"Dry run: role=embed run={run} config={config}")
        return 0
    return ShardPipeline(
        role="embed", worker_id=os.getenv("COLAB_ULTRA_WORKER_ID") or socket.gethostname(),
        run_dir=run, project_root=code.parent, code_dir=code,
        config=config, handler=PromptStage(),
    ).run()


if __name__ == "__main__":
    # The notebook kernel supplies its own argv when executing a recipe's source.
    result = main(sys.argv[1:] if Path(sys.argv[0]).name == "shard_pipeline_template.py" else [])
    if result:
        raise SystemExit(result)
