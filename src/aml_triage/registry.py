"""aml-registry (Entry 2, Session 6): register gated runs and move aliases in the MLflow model registry.

    aml-registry register [--run-id ID]   register the last tracked run, only if it passed the gate,
                                          scored the frozen holdout and came from committed code
    aml-registry alias champion 2         point the champion alias at version 2 (a rollback is the same move)
    aml-registry card 2 docs/model_card.md   attach the model card to version 2
    aml-registry show                     list versions, their holdout metric and aliases
"""
import argparse
import logging
import os
import sys
from pathlib import Path

from .config import load_config
from .gate import LAST_RUN

log = logging.getLogger("aml_triage")


def register(client, cfg, run_id=None) -> int:
    import mlflow
    if run_id is None:
        if not Path(LAST_RUN).exists():
            log.error("no tracked run here yet: run `make train` first, or pass --run-id")
            return 1
        run_id = Path(LAST_RUN).read_text().strip()
    tags = client.get_run(run_id).data.tags
    params = client.get_run(run_id).data.params
    refusals = [(params.get("split") != "forward", "was not scored on the forward holdout"),
                (tags.get("gate_passed") != "true", "failed the gate"),
                (tags.get("holdout_frozen") != "true", "scored a holdout that is not the frozen one"),
                (tags.get("git_dirty") != "false", "came from uncommitted changes: commit, train again, register")]
    for refused, why in refusals:
        if refused:
            log.error("run %s %s: tracked, but not registered", run_id, why)
            return 1
    version = mlflow.register_model(tags["model_uri"], cfg.mlflow["model_name"],
                                     tags={"git_commit": tags["git_commit"], "train_start": params["train_start"]})
    log.info("registered run %s as %s version %s", run_id, version.name, version.version)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aml-registry", description="Work with the aml_triage model registry.")
    ap.add_argument("--config", default="config/config.yaml")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("register").add_argument("--run-id")
    a = sub.add_parser("alias")
    a.add_argument("name")
    a.add_argument("version")
    c = sub.add_parser("card")
    c.add_argument("version")
    c.add_argument("path")
    sub.add_parser("show")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow["tracking_uri"]))
    client, name = MlflowClient(), cfg.mlflow["model_name"]

    if args.command == "register":
        return register(client, cfg, args.run_id)
    if args.command == "alias":
        before = {a: v for a, v in client.get_registered_model(name).aliases.items()}.get(args.name)
        client.set_registered_model_alias(name, args.name, args.version)
        log.info("%s@%s: version %s -> version %s", name, args.name, before, args.version)
    elif args.command == "card":
        client.update_model_version(name, args.version, description=Path(args.path).read_text())
        log.info("model card %s attached to %s version %s", args.path, name, args.version)
    elif args.command == "show":
        if not client.search_registered_models(filter_string=f"name='{name}'"):
            log.error("no model called %s is registered yet: run `make register`", name)
            return 1
        aliases = {}
        for alias_name, version in client.get_registered_model(name).aliases.items():
            aliases.setdefault(version, []).append(alias_name)
        metric = cfg.gate_metric
        for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
            run = client.get_run(v.run_id)
            print(f"version {v.version:>3}  {metric} {run.data.metrics.get(metric, float('nan')):.3f}  "
                  f"train_start {run.data.params.get('train_start')}  run {v.run_id[:8]}  "
                  f"commit {run.data.tags.get('git_commit', '')[:7]}  {' '.join(aliases.get(v.version, []))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
