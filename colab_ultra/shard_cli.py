"""Workstation commands for planning and inspecting Drive shards."""
import json
from pathlib import Path

from .drive import detect_local_drive_hub
from .remote.shards import (STAGES, build_manifest, clear_stage_artifacts, inspect_run_status,
                            read_manifest, safe_name, stage_artifacts, write_manifest)


def resolve_run_dir(hub, project, run_name_override=None):
    run_name = run_name_override
    if not safe_name(project):
        raise ValueError("Invalid project")
    root = Path(hub).resolve() / project
    runs = root / "runs"
    if runs.resolve() != runs:
        raise ValueError("Unsafe project runs directory")
    if run_name is None:
        config = root / "code" / "pipeline_worker.json"
        if config.resolve() != config:
            raise ValueError("Unsafe project configuration path")
        if config.is_file():
            run_name = json.loads(config.read_text(encoding="utf-8")).get("run_name")
        if not run_name:
            candidates = (p for p in runs.glob("*/manifest.json") if p.resolve() == p and p.is_file())
            newest = max(candidates, key=lambda p: (p.parent.stat().st_mtime, p.parent.name), default=None)
            run_name = newest.parent.name if newest else "pipe_demo"
    if not safe_name(run_name) or (runs / run_name).is_symlink():
        raise ValueError("Invalid run_name")
    return runs / run_name


def add_shard_parser(sub):
    actions = sub.add_parser("shard", help="Manage Drive shards").add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="Write the run manifest")
    status = actions.add_parser("status", help="Inspect stage artifacts and workers")
    clean = actions.add_parser("clean", help="Preview or clear stage artifacts")
    for action in (plan, status, clean):
        action.add_argument("-p", "--project", required=True)
        action.add_argument("--run-name")
        action.add_argument("--hub", type=Path)
    source = plan.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path)
    source.add_argument("--demo", type=int, metavar="N")
    plan.add_argument("--shard-size", type=int, default=100)
    plan.add_argument("--stages", default=",".join(STAGES))
    plan.add_argument("--output-format", default="png")
    for action in (plan, status):
        action.add_argument("--json", action="store_true")
    clean.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    clean.add_argument("--yes", action="store_true")


def cmd_shard(args):
    hub = args.hub or detect_local_drive_hub(create=False)
    if not hub:
        raise SystemExit("Specify --hub or mount the Drive project hub")
    try:
        run = resolve_run_dir(hub, args.project, args.run_name)
        if args.action == "plan":
            if args.demo is not None:
                if args.demo < 1:
                    raise ValueError("--demo must be positive")
                prompts = [dict(slug=f"task_{i:02d}", prompt=f"Landscape {i}") for i in range(1, args.demo + 1)]
            else:
                source = args.file or Path(hub) / args.project / "code" / "prompts.json"
                data = json.loads(source.read_text(encoding="utf-8"))
                prompts = data["prompts"] if isinstance(data, dict) else data
            result = build_manifest(prompts, run_name=run.name, shard_size=args.shard_size,
                                    stages=tuple(s.strip() for s in args.stages.split(",")), output_format=args.output_format)
            if (run / "manifest.json").exists():
                previous = read_manifest(run)
                if all(result[k] == previous[k] for k in result if k != "created_at"):
                    result = previous
                elif any(next(stage_artifacts(run, stage, include_outputs=True), None) for stage in STAGES):
                    raise ValueError("The existing manifest has stage artifacts. Specify a new --run-name.")
                else:
                    write_manifest(run, result)
            else:
                write_manifest(run, result)
            summary = f"{run}: {result['total_tasks']} tasks in {result['total_shards']} shards"
        elif args.action == "status":
            result = inspect_run_status(run)
            summary = "\n".join([str(run)] + [f"{s}: {v['done_shards']}/{v['total_shards']} shards  {v['counts']}"
                                               for s, v in result["stages"].items()])
        else:
            for stage in STAGES if args.stage == "all" else (args.stage,):
                if args.yes:
                    print(f"{stage}: removed {clear_stage_artifacts(run, stage)['removed']} files")
                else:
                    files = list(stage_artifacts(run, stage))
                    print(f"{stage}: would remove {len(files)} files", *(str(p) for p in files), sep="\n")
            return
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else summary)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
