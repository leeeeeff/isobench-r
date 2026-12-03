from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from .errors import IsoBenchError
from .prism_d2 import _clean_ids, _load_annotations, gene_validation_masks


DEFAULT_SEEDS = (42, 7, 13, 21, 99)
FEATURE_MODES = ("layer30", "layer15", "delta", "concat", "concat_zero_delta")
LOSS_MODES = ("focal", "bce")


def build_v17f_features(
    layer15: np.ndarray, layer30: np.ndarray, train_max_abs: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the scaled layer delta and its training-derived scale."""
    if layer15.shape != layer30.shape:
        raise IsoBenchError("v17f* layer-15 and layer-30 arrays must have identical shapes")
    delta = np.asarray(layer30, dtype=np.float32) - np.asarray(layer15, dtype=np.float32)
    if train_max_abs is None:
        train_max_abs = np.max(np.abs(delta), axis=0)
    scale = np.asarray(train_max_abs, dtype=np.float32).copy()
    scale[scale < 1e-8] = 1.0
    return (delta / scale).astype(np.float32), scale


def select_v17f_inputs(
    feature_mode: str,
    layer15: np.ndarray,
    layer30: np.ndarray,
    delta: np.ndarray,
):
    if feature_mode == "layer30":
        return layer30
    if feature_mode == "layer15":
        return layer15
    if feature_mode == "delta":
        return delta
    if feature_mode == "concat":
        return [delta, layer30]
    if feature_mode == "concat_zero_delta":
        return [np.zeros_like(delta), layer30]
    raise IsoBenchError(f"Unknown v17f feature mode: {feature_mode}")


def _build_model(tf, embedding_dim: int, n_terms: int, feature_mode: str):
    layers = tf.keras.layers
    if feature_mode in {"concat", "concat_zero_delta"}:
        delta_input = layers.Input(shape=(embedding_dim,), name="delta_layer")
        final_input = layers.Input(shape=(embedding_dim,), name="layer30")
        model_inputs = [delta_input, final_input]
        x = layers.Concatenate()([delta_input, final_input])
    else:
        single_input = layers.Input(shape=(embedding_dim,), name=feature_mode)
        model_inputs = single_input
        x = single_input
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(n_terms, activation="sigmoid")(x)
    return tf.keras.Model(inputs=model_inputs, outputs=outputs)


def _terms(data_dir: Path) -> list[str]:
    values = []
    with (data_dir / "go_terms" / "go_slim.txt").open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if fields:
                values.append(fields[0])
    return values


def train_prism_d2_v17f_predictions(
    data_dir: str | Path,
    train_layer15_path: str | Path,
    train_layer30_path: str | Path,
    test_layer15_path: str | Path,
    test_layer30_path: str | Path,
    output_dir: str | Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    validation_fraction: float = 0.1,
    validation_seed: int = 1729,
    epochs: int = 60,
    batch_size: int = 512,
    patience: int = 10,
    feature_mode: str = "concat",
    loss_mode: str = "focal",
) -> dict[str, Any]:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise IsoBenchError("PRISM Dataset #2 v17f* training requires TensorFlow") from exc

    data_dir = Path(data_dir)
    if feature_mode not in FEATURE_MODES:
        raise IsoBenchError(f"feature_mode must be one of {FEATURE_MODES}")
    if loss_mode not in LOSS_MODES:
        raise IsoBenchError(f"loss_mode must be one of {LOSS_MODES}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = data_dir / "id_lists"
    train_isoforms = _clean_ids(np.load(ids / "train_isoform_list.npy", allow_pickle=True))
    train_genes = _clean_ids(np.load(ids / "train_gene_list.npy", allow_pickle=True))
    test_isoforms = _clean_ids(np.load(ids / "test_isoform_list.npy", allow_pickle=True))
    test_genes = _clean_ids(np.load(ids / "test_gene_list.npy", allow_pickle=True))

    train_l15 = np.load(train_layer15_path, mmap_mode="r")
    train_l30 = np.load(train_layer30_path, mmap_mode="r")
    test_l15 = np.load(test_layer15_path, mmap_mode="r")
    test_l30 = np.load(test_layer30_path, mmap_mode="r")
    expected = (
        (train_l15, len(train_isoforms)), (train_l30, len(train_isoforms)),
        (test_l15, len(test_isoforms)), (test_l30, len(test_isoforms)),
    )
    if any(array.shape[0] != rows for array, rows in expected):
        raise IsoBenchError("v17f* embeddings and Dataset #2 ID arrays have inconsistent rows")
    if train_l15.shape[1] != train_l30.shape[1] or test_l15.shape[1] != test_l30.shape[1]:
        raise IsoBenchError("v17f* layer dimensions are inconsistent")

    delta_train, max_abs = build_v17f_features(train_l15, train_l30)
    delta_test, _ = build_v17f_features(test_l15, test_l30, max_abs)
    final_train = np.asarray(train_l30, dtype=np.float32)
    final_test = np.asarray(test_l30, dtype=np.float32)
    layer15_train = np.asarray(train_l15, dtype=np.float32)
    layer15_test = np.asarray(test_l15, dtype=np.float32)
    train_inputs = select_v17f_inputs(feature_mode, layer15_train, final_train, delta_train)
    test_inputs = select_v17f_inputs(feature_mode, layer15_test, final_test, delta_test)

    terms = _terms(data_dir)
    annotations = _load_annotations(data_dir / "annotations" / "human_annotations.txt")
    y_train = np.asarray(
        [[int(term in annotations.get(gene, set())) for term in terms] for gene in train_genes],
        dtype=np.float32,
    )
    y_test = np.asarray(
        [[int(term in annotations.get(gene, set())) for term in terms] for gene in test_genes],
        dtype=np.float32,
    )
    if np.any(y_train.sum(axis=0) < 10) or np.any(y_test.sum(axis=0) < 5):
        raise IsoBenchError("v17f* common-core requires 10 train and 5 test positives per GO")

    training_mask, validation_mask = gene_validation_masks(
        train_genes, validation_fraction, validation_seed
    )
    if set(np.asarray(train_genes)[training_mask]) & set(np.asarray(train_genes)[validation_mask]):
        raise IsoBenchError("v17f* internal validation overlaps training genes")

    try:
        for device in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(device, True)
    except RuntimeError:
        pass

    seeds = tuple(int(seed) for seed in seeds)
    cache_path = output_dir / "seed_predictions.npz"
    histories: dict[str, Any] = {}
    seed_scores: list[np.ndarray] = []
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if (
            cached["scores"].shape == (len(seeds), len(test_isoforms), len(terms))
            and np.array_equal(cached["seeds"], np.asarray(seeds))
            and np.array_equal(cached["terms"].astype(str), np.asarray(terms))
        ):
            seed_scores = [row for row in cached["scores"]]
            print("PRISM v17f* Dataset #2: using cached seed predictions", flush=True)

    if not seed_scores:
        for seed_index, seed in enumerate(seeds, start=1):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = _build_model(tf, int(train_l30.shape[1]), len(terms), feature_mode)
            loss = (
                tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0)
                if loss_mode == "focal"
                else tf.keras.losses.BinaryCrossentropy()
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=loss,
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
                [value[training_mask] for value in train_inputs]
                if isinstance(train_inputs, list) else train_inputs[training_mask],
                y_train[training_mask],
                validation_data=(
                    [value[validation_mask] for value in train_inputs]
                    if isinstance(train_inputs, list) else train_inputs[validation_mask],
                    y_train[validation_mask],
                ),
                epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=0,
            )
            score = model.predict(test_inputs, batch_size=1024, verbose=0)
            seed_scores.append(np.asarray(score, dtype=np.float32))
            histories[str(seed)] = {
                "epochs": len(history.history["loss"]),
                "best_validation_loss": float(np.min(history.history["val_loss"])),
            }
            print(
                f"PRISM v17f* seed {seed_index}/{len(seeds)} seed={seed} "
                f"epochs={histories[str(seed)]['epochs']}", flush=True,
            )
        np.savez_compressed(
            cache_path, scores=np.stack(seed_scores), seeds=np.asarray(seeds, dtype=np.int64),
            terms=np.asarray(terms), test_isoforms=np.asarray(test_isoforms), delta_max_abs=max_abs,
            feature_mode=np.asarray(feature_mode), loss_mode=np.asarray(loss_mode),
        )

    predictions_path = output_dir / "predictions.tsv.gz"
    if predictions_path.exists():
        predictions_path.unlink()
    first = True
    canonical = feature_mode == "concat" and loss_mode == "focal"
    model_id = "PRISM-D2-v17f-star" if canonical else f"PRISM-D2-{feature_mode}-{loss_mode}"
    run_id = "common-core-gene-validation" if canonical else "ablation-common-core-gene-validation"
    for seed_index, seed in enumerate(seeds):
        scores = seed_scores[seed_index]
        for term_index, term in enumerate(terms):
            frame = pd.DataFrame({
                "model_id": model_id,
                "run_id": run_id,
                "seed": seed,
                "isoform_id": test_isoforms,
                "label_id": term,
                "score": scores[:, term_index],
            })
            frame.to_csv(
                predictions_path, sep="\t", index=False, compression="gzip",
                mode="wt" if first else "at", header=first,
            )
            first = False

    manifest = {
        "model_id": model_id,
        "version": "dataset2-v17f-star-retrained-v1" if canonical else "dataset2-v17f-ablation-v1",
        "protocol": run_id,
        "score_semantics": "probability",
        "dataset": "DIFFUSE Dataset #2 human",
        "label_semantics": "gene-inherited",
        "training": {
            "representation": feature_mode,
            "architecture": [
                int(train_l30.shape[1]) * (2 if feature_mode.startswith("concat") else 1),
                256, 128, len(terms),
            ],
            "loss": "binary_focal_crossentropy_gamma_2" if loss_mode == "focal" else "binary_crossentropy",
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
        "status": "complete", "model_id": manifest["model_id"],
        "train_isoforms": len(train_isoforms), "test_isoforms": len(test_isoforms),
        "test_genes": len(set(test_genes)), "completed_terms": len(terms),
        "seeds": list(seeds), "histories": histories,
        "predictions": str(predictions_path), "manifest": str(manifest_path),
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result
