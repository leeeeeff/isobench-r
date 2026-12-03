from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from .errors import IsoBenchError


DEFAULT_SEEDS = (42, 179, 316, 453, 590)


def _clean_ids(values) -> list[str]:
    return [
        (value.decode() if isinstance(value, bytes) else str(value)).strip()
        for value in values
    ]


def _load_annotations(path: Path) -> dict[str, set[str]]:
    annotations: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields and fields[0]:
                annotations[fields[0]].update(value for value in fields[1:] if value)
    return annotations


def gene_validation_masks(
    genes: Sequence[str], fraction: float = 0.1, seed: int = 1729
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < fraction < 1.0:
        raise IsoBenchError("validation fraction must lie strictly between 0 and 1")
    genes = np.asarray(genes, dtype=str)
    unique = np.asarray(sorted(set(genes)))
    if len(unique) < 2:
        raise IsoBenchError("gene-grouped validation requires at least two genes")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_validation = min(len(unique) - 1, max(1, int(round(len(unique) * fraction))))
    validation_genes = set(unique[:n_validation])
    validation = np.asarray([gene in validation_genes for gene in genes], dtype=bool)
    training = ~validation
    return training, validation


def _build_model(tf, input_dim: int):
    layers = tf.keras.layers
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def train_prism_d2_predictions(
    data_dir: str | Path,
    train_embeddings_path: str | Path,
    test_embeddings_path: str | Path,
    output_dir: str | Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    validation_fraction: float = 0.1,
    validation_seed: int = 1729,
    epochs: int = 80,
    batch_size: int = 512,
    patience: int = 10,
    max_terms: int | None = None,
    term_start: int = 0,
    term_stop: int | None = None,
    cache_only: bool = False,
) -> dict[str, Any]:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise IsoBenchError("PRISM Dataset #2 training requires TensorFlow") from exc

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    cache_dir = output_dir / "term_seed_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ids = data_dir / "id_lists"
    train_isoforms = _clean_ids(np.load(ids / "train_isoform_list.npy", allow_pickle=True))
    train_genes = _clean_ids(np.load(ids / "train_gene_list.npy", allow_pickle=True))
    test_isoforms = _clean_ids(np.load(ids / "test_isoform_list.npy", allow_pickle=True))
    test_genes = _clean_ids(np.load(ids / "test_gene_list.npy", allow_pickle=True))
    train_embeddings = np.load(train_embeddings_path, mmap_mode="r")
    test_embeddings = np.load(test_embeddings_path, mmap_mode="r")
    if train_embeddings.shape[0] != len(train_isoforms) or test_embeddings.shape[0] != len(test_isoforms):
        raise IsoBenchError("Dataset #2 embeddings and ID arrays have inconsistent row counts")

    terms = []
    with (data_dir / "go_terms" / "go_slim.txt").open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if fields:
                terms.append(fields[0])
    if max_terms is not None:
        terms = terms[:max_terms]
    terms = terms[term_start:term_stop]
    annotations = _load_annotations(data_dir / "annotations" / "human_annotations.txt")
    training_mask, validation_mask = gene_validation_masks(
        train_genes, validation_fraction, validation_seed
    )
    if set(np.asarray(train_genes)[training_mask]) & set(np.asarray(train_genes)[validation_mask]):
        raise IsoBenchError("internal gene validation split overlaps training genes")
    x_training = np.asarray(train_embeddings[training_mask], dtype=np.float32)
    x_validation = np.asarray(train_embeddings[validation_mask], dtype=np.float32)
    x_test = np.asarray(test_embeddings, dtype=np.float32)

    try:
        for device in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(device, True)
    except RuntimeError:
        pass

    seeds = tuple(int(seed) for seed in seeds)
    completed = []
    skipped = []
    for index, term in enumerate(terms, start=1):
        safe_term = term.replace(":", "_")
        cache_path = cache_dir / f"{safe_term}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            if (
                cached["scores"].shape == (len(seeds), len(test_isoforms))
                and np.array_equal(cached["seeds"], np.asarray(seeds))
            ):
                completed.append(term)
                print(f"PRISM D2 {index}/{len(terms)} {term}: cached", flush=True)
                continue

        y_train = np.asarray(
            [int(term in annotations.get(gene, set())) for gene in train_genes], dtype=np.float32
        )
        y_test = np.asarray(
            [int(term in annotations.get(gene, set())) for gene in test_genes], dtype=np.float32
        )
        if y_train.sum() < 10 or y_test.sum() < 5:
            skipped.append(term)
            print(
                f"PRISM D2 {index}/{len(terms)} {term}: skipped "
                f"train_pos={int(y_train.sum())} test_pos={int(y_test.sum())}",
                flush=True,
            )
            continue

        seed_scores = []
        for seed_index, seed in enumerate(seeds, start=1):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = _build_model(tf, int(train_embeddings.shape[1]))
            model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0),
            )
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=patience, restore_best_weights=True, verbose=0
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", patience=max(2, patience // 2), factor=0.5, verbose=0
                ),
            ]
            history = model.fit(
                x_training,
                y_train[training_mask],
                validation_data=(
                    x_validation,
                    y_train[validation_mask],
                ),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=0,
            )
            score = model.predict(x_test, batch_size=1024, verbose=0).reshape(-1)
            seed_scores.append(score.astype(np.float32))
            print(
                f"PRISM D2 {index}/{len(terms)} {term} seed "
                f"{seed_index}/{len(seeds)} epochs={len(history.history['loss'])}",
                flush=True,
            )
        np.savez_compressed(
            cache_path,
            scores=np.stack(seed_scores),
            seeds=np.asarray(seeds, dtype=np.int64),
            test_isoforms=np.asarray(test_isoforms),
        )
        completed.append(term)

    if cache_only:
        result = {
            "status": "cache_complete",
            "term_start": term_start,
            "term_stop": term_stop,
            "completed_terms": len(completed),
            "skipped_terms": skipped,
            "seeds": list(seeds),
        }
        with (output_dir / f"shard_{term_start}_{term_stop or 'end'}.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return result

    predictions_path = output_dir / "predictions.tsv.gz"
    if predictions_path.exists():
        predictions_path.unlink()
    first = True
    for term in completed:
        cached = np.load(cache_dir / f"{term.replace(':', '_')}.npz")
        scores = cached["scores"]
        for seed_index, seed in enumerate(seeds):
            frame = pd.DataFrame(
                {
                    "model_id": "PRISM-D2-ESM2-MLP",
                    "run_id": "common-core-gene-validation",
                    "seed": seed,
                    "isoform_id": test_isoforms,
                    "label_id": term,
                    "score": scores[seed_index],
                }
            )
            frame.to_csv(
                predictions_path,
                sep="\t",
                index=False,
                compression="gzip",
                mode="wt" if first else "at",
                header=first,
            )
            first = False

    manifest = {
        "model_id": "PRISM-D2-ESM2-MLP",
        "version": "dataset2-retrained-gene-validation-v1",
        "protocol": "common-core-gene-validation",
        "score_semantics": "probability",
        "dataset": "DIFFUSE Dataset #2 human",
        "label_semantics": "gene-inherited",
        "training": {
            "architecture": [int(train_embeddings.shape[1]), 256, 128, 64, 1],
            "loss": "binary_focal_crossentropy_gamma_2",
            "seeds": list(seeds),
            "validation_group": "gene_id",
            "validation_fraction": validation_fraction,
            "validation_seed": validation_seed,
            "epochs_max": epochs,
            "early_stopping_patience": patience,
        },
        "homology_audit": "not_available_until_sequence_clustering",
    }
    manifest_path = output_dir / "manifest.yaml"
    with manifest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)

    result = {
        "status": "complete",
        "model_id": manifest["model_id"],
        "train_isoforms": len(train_isoforms),
        "test_isoforms": len(test_isoforms),
        "test_genes": len(set(test_genes)),
        "completed_terms": len(completed),
        "skipped_terms": skipped,
        "seeds": list(seeds),
        "predictions": str(predictions_path),
        "manifest": str(manifest_path),
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result
