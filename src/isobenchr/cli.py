from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .demo import generate_demo
from .crossisofun import import_crossisofun_demo
from .direct import evaluate_direct, import_tfiso_pairs
from .diffuse_d2 import build_diffuse_d2_inputs
from .errors import IsoBenchError
from .evaluate import evaluate_benchmark
from .io import read_table, read_yaml, validate_inputs
from .isoresolve import import_isoresolve_demo
from .prism_d2 import train_prism_d2_predictions
from .prism_d2_v17f import train_prism_d2_v17f_predictions
from .report import build_report


def _common_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--predictions", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isobenchr",
        description="Resolution-aware audit framework for isoform-function prediction",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate benchmark inputs")
    _common_inputs(validate)

    evaluate = subparsers.add_parser("evaluate", help="run operator and leakage audits")
    _common_inputs(evaluate)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split", default="test", choices=["train", "validation", "test"])
    evaluate.add_argument("--bootstrap", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=1729)

    tfiso = subparsers.add_parser("tfiso-import", help="import P12 TFIso scored pairs")
    tfiso.add_argument("--pairs", required=True)
    tfiso.add_argument("--mapping", required=True)
    tfiso.add_argument("--output", required=True)

    direct = subparsers.add_parser("direct-evaluate", help="evaluate direct-assay predictions")
    direct.add_argument("--input", required=True)
    direct.add_argument("--output", required=True)
    direct.add_argument("--bootstrap", type=int, default=2000)
    direct.add_argument("--permutation", type=int, default=5000)
    direct.add_argument("--seed", type=int, default=2718)

    report = subparsers.add_parser("report", help="build a self-contained HTML report")
    report.add_argument("--evaluation", required=True)
    report.add_argument("--direct")
    report.add_argument("--output", required=True)

    demo = subparsers.add_parser("demo", help="generate deterministic example inputs")
    demo.add_argument("--output", required=True)

    d2 = subparsers.add_parser(
        "diffuse-d2-build", help="build common-core Dataset #2 inputs and ESM baselines"
    )
    d2.add_argument("--data-dir", required=True)
    d2.add_argument("--train-embeddings", required=True)
    d2.add_argument("--test-embeddings", required=True)
    d2.add_argument("--output", required=True)
    d2.add_argument("--knn", type=int, default=5)
    d2.add_argument("--batch-size", type=int, default=128)
    d2.add_argument("--skip-knn", action="store_true")
    d2.add_argument("--include-oracle", action="store_true")

    prism_d2 = subparsers.add_parser(
        "prism-d2-predict", help="train the PRISM ESM2 MLP on Dataset #2 with gene validation"
    )
    prism_d2.add_argument("--data-dir", required=True)
    prism_d2.add_argument("--train-embeddings", required=True)
    prism_d2.add_argument("--test-embeddings", required=True)
    prism_d2.add_argument("--output", required=True)
    prism_d2.add_argument("--seeds", type=int, nargs="+", default=[42, 179, 316, 453, 590])
    prism_d2.add_argument("--validation-fraction", type=float, default=0.1)
    prism_d2.add_argument("--validation-seed", type=int, default=1729)
    prism_d2.add_argument("--epochs", type=int, default=80)
    prism_d2.add_argument("--batch-size", type=int, default=512)
    prism_d2.add_argument("--patience", type=int, default=10)
    prism_d2.add_argument("--max-terms", type=int)
    prism_d2.add_argument("--term-start", type=int, default=0)
    prism_d2.add_argument("--term-stop", type=int)
    prism_d2.add_argument("--cache-only", action="store_true")

    prism_v17f = subparsers.add_parser(
        "prism-d2-v17f-predict",
        help="train PRISM v17f* (ESM2 L30-L15 plus L30) on Dataset #2",
    )
    prism_v17f.add_argument("--data-dir", required=True)
    prism_v17f.add_argument("--train-layer15", required=True)
    prism_v17f.add_argument("--train-layer30", required=True)
    prism_v17f.add_argument("--test-layer15", required=True)
    prism_v17f.add_argument("--test-layer30", required=True)
    prism_v17f.add_argument("--output", required=True)
    prism_v17f.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13, 21, 99])
    prism_v17f.add_argument("--validation-fraction", type=float, default=0.1)
    prism_v17f.add_argument("--validation-seed", type=int, default=1729)
    prism_v17f.add_argument("--epochs", type=int, default=60)
    prism_v17f.add_argument("--batch-size", type=int, default=512)
    prism_v17f.add_argument("--patience", type=int, default=10)
    prism_v17f.add_argument(
        "--feature-mode",
        choices=["layer30", "layer15", "delta", "concat", "concat_zero_delta"],
        default="concat",
    )
    prism_v17f.add_argument("--loss-mode", choices=["focal", "bce"], default="focal")

    isoresolve = subparsers.add_parser(
        "isoresolve-import", help="import the official IsoResolve train/test demo"
    )
    isoresolve.add_argument("--repository", required=True)
    isoresolve.add_argument("--output", required=True)
    isoresolve.add_argument("--commit", default="unknown")
    isoresolve.add_argument("--label-id", default="official-demo-target")

    crossisofun = subparsers.add_parser(
        "crossisofun-import", help="import a completed official CrossIsoFun demo"
    )
    crossisofun.add_argument("--repository", required=True)
    crossisofun.add_argument("--output", required=True)
    crossisofun.add_argument("--commit", default="unknown")

    reproduce = subparsers.add_parser("reproduce", help="inspect or run a registered model")
    reproduce.add_argument("--registry", required=True)
    reproduce.add_argument("--model", required=True)
    reproduce.add_argument("--repo-root", default=".")
    reproduce.add_argument("--execute", action="store_true")
    return parser


def _load_and_validate(args):
    manifest = read_yaml(args.manifest)
    samples = read_table(args.samples)
    labels = read_table(args.labels)
    predictions = read_table(args.predictions)
    summary = validate_inputs(manifest, samples, labels, predictions)
    return manifest, samples, labels, predictions, summary


def _reproduce(args) -> dict:
    registry = read_yaml(args.registry)
    matches = [item for item in registry.get("models", []) if item.get("model_id") == args.model]
    if not matches:
        raise IsoBenchError(f"Model is not registered: {args.model}")
    model = matches[0]
    command = model.get("command")
    result = {"model": model, "executed": False}
    if args.execute:
        if not command:
            raise IsoBenchError(f"No executable command is registered for {args.model}")
        completed = subprocess.run(
            command,
            shell=True,
            cwd=Path(args.repo_root),
            check=False,
        )
        result.update({"executed": True, "returncode": completed.returncode})
        if completed.returncode:
            raise IsoBenchError(f"Registered command failed with exit code {completed.returncode}")
    return result


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            *_, result = _load_and_validate(args)
        elif args.command == "evaluate":
            manifest, samples, labels, predictions, _ = _load_and_validate(args)
            result = evaluate_benchmark(
                manifest,
                samples,
                labels,
                predictions,
                {
                    "manifest": args.manifest,
                    "samples": args.samples,
                    "labels": args.labels,
                    "predictions": args.predictions,
                },
                args.output,
                split=args.split,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
        elif args.command == "tfiso-import":
            frame = import_tfiso_pairs(args.pairs, args.mapping, args.output)
            result = {"status": "complete", "rows": len(frame), "output": args.output}
        elif args.command == "direct-evaluate":
            result = evaluate_direct(
                args.input,
                args.output,
                bootstrap=args.bootstrap,
                permutation=args.permutation,
                seed=args.seed,
            )
        elif args.command == "report":
            build_report(args.evaluation, args.output, args.direct)
            result = {"status": "complete", "output": args.output}
        elif args.command == "demo":
            paths = generate_demo(args.output)
            result = {"status": "complete", "paths": {key: str(value) for key, value in paths.items()}}
        elif args.command == "diffuse-d2-build":
            result = build_diffuse_d2_inputs(
                args.data_dir,
                args.train_embeddings,
                args.test_embeddings,
                args.output,
                k=args.knn,
                batch_size=args.batch_size,
                include_knn=not args.skip_knn,
                include_oracle=args.include_oracle,
            )
        elif args.command == "prism-d2-predict":
            result = train_prism_d2_predictions(
                args.data_dir,
                args.train_embeddings,
                args.test_embeddings,
                args.output,
                seeds=args.seeds,
                validation_fraction=args.validation_fraction,
                validation_seed=args.validation_seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                max_terms=args.max_terms,
                term_start=args.term_start,
                term_stop=args.term_stop,
                cache_only=args.cache_only,
            )
        elif args.command == "prism-d2-v17f-predict":
            result = train_prism_d2_v17f_predictions(
                args.data_dir,
                args.train_layer15,
                args.train_layer30,
                args.test_layer15,
                args.test_layer30,
                args.output,
                seeds=args.seeds,
                validation_fraction=args.validation_fraction,
                validation_seed=args.validation_seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                feature_mode=args.feature_mode,
                loss_mode=args.loss_mode,
            )
        elif args.command == "isoresolve-import":
            result = import_isoresolve_demo(
                args.repository,
                args.output,
                commit=args.commit,
                label_id=args.label_id,
            )
        elif args.command == "crossisofun-import":
            result = import_crossisofun_demo(
                args.repository,
                args.output,
                commit=args.commit,
            )
        elif args.command == "reproduce":
            result = _reproduce(args)
        else:
            parser.error("unknown command")
            return
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    except IsoBenchError as exc:
        print(f"IsoBench-R error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
