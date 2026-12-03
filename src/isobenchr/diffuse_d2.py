from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .errors import IsoBenchError
from .io import write_table


def _clean_ids(values) -> list[str]:
    cleaned = []
    for value in values:
        if isinstance(value, bytes):
            value = value.decode()
        cleaned.append(str(value).strip())
    return cleaned


def _load_annotations(path: Path) -> dict[str, set[str]]:
    annotations: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields and fields[0]:
                annotations[fields[0]].update(value for value in fields[1:] if value)
    return annotations


def _label_matrix(genes: list[str], terms: list[str], annotations: dict[str, set[str]]) -> np.ndarray:
    term_index = {term: index for index, term in enumerate(terms)}
    matrix = np.zeros((len(genes), len(terms)), dtype=np.float32)
    for row, gene in enumerate(genes):
        for term in annotations.get(gene, set()):
            column = term_index.get(term)
            if column is not None:
                matrix[row, column] = 1.0
    return matrix


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _centroid_scores(train: np.ndarray, test: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    train = _l2_normalize(train)
    test = _l2_normalize(test)
    positive_count = y_train.sum(axis=0)
    negative_count = len(y_train) - positive_count
    positive = y_train.T @ train
    negative = (1.0 - y_train).T @ train
    positive /= np.maximum(positive_count[:, None], 1.0)
    negative /= np.maximum(negative_count[:, None], 1.0)
    direction = positive - negative
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    cosine = test @ direction.T
    return np.clip((cosine + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


def _knn_scores(
    train: np.ndarray,
    test: np.ndarray,
    y_train: np.ndarray,
    k: int,
    batch_size: int,
) -> np.ndarray:
    train = _l2_normalize(train)
    test = _l2_normalize(test)
    output = np.empty((len(test), y_train.shape[1]), dtype=np.float32)
    k = min(k, len(train))
    for start in range(0, len(test), batch_size):
        end = min(start + batch_size, len(test))
        similarity = test[start:end] @ train.T
        nearest = np.argpartition(similarity, -k, axis=1)[:, -k:]
        output[start:end] = y_train[nearest].mean(axis=1)
        print(f"D2 ESM2-kNN: {end}/{len(test)}", flush=True)
    return output


def build_diffuse_d2_inputs(
    data_dir: str | Path,
    train_embeddings_path: str | Path,
    test_embeddings_path: str | Path,
    output_dir: str | Path,
    k: int = 5,
    batch_size: int = 128,
    include_knn: bool = True,
    include_oracle: bool = False,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = data_dir / "id_lists"
    train_isoforms = _clean_ids(np.load(ids / "train_isoform_list.npy", allow_pickle=True))
    train_genes = _clean_ids(np.load(ids / "train_gene_list.npy", allow_pickle=True))
    test_isoforms = _clean_ids(np.load(ids / "test_isoform_list.npy", allow_pickle=True))
    test_genes = _clean_ids(np.load(ids / "test_gene_list.npy", allow_pickle=True))
    if not (len(train_isoforms) == len(train_genes) and len(test_isoforms) == len(test_genes)):
        raise IsoBenchError("Dataset #2 isoform and gene arrays have inconsistent lengths")

    train_embeddings = np.load(train_embeddings_path, mmap_mode="r")
    test_embeddings = np.load(test_embeddings_path, mmap_mode="r")
    if train_embeddings.shape[0] != len(train_isoforms) or test_embeddings.shape[0] != len(test_isoforms):
        raise IsoBenchError(
            "Embedding row counts do not match Dataset #2 ID arrays: "
            f"train {train_embeddings.shape[0]} vs {len(train_isoforms)}, "
            f"test {test_embeddings.shape[0]} vs {len(test_isoforms)}"
        )

    terms = []
    with (data_dir / "go_terms" / "go_slim.txt").open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if fields:
                terms.append(fields[0])
    annotations = _load_annotations(data_dir / "annotations" / "human_annotations.txt")
    y_train = _label_matrix(train_genes, terms, annotations)
    y_test = _label_matrix(test_genes, terms, annotations)

    sample_rows = []
    for isoform, gene, split in zip(
        train_isoforms + test_isoforms,
        train_genes + test_genes,
        ["train"] * len(train_isoforms) + ["test"] * len(test_isoforms),
    ):
        sample_rows.append(
            {
                "isoform_id": isoform,
                "gene_id": gene,
                "species": "Homo sapiens",
                "split": split,
                "sequence_sha256": "",
                "homology_cluster": "",
            }
        )
    samples = pd.DataFrame(sample_rows)

    unique_test_genes = list(dict.fromkeys(test_genes))
    label_rows = []
    for gene in unique_test_genes:
        positives = annotations.get(gene, set())
        for term in terms:
            label_rows.append(
                {
                    "entity_id": gene,
                    "label_id": term,
                    "value": int(term in positives),
                    "label_level": "gene",
                    "provenance": "DIFFUSE-Dataset2-human_annotations-gene-inherited",
                }
            )
    labels = pd.DataFrame(label_rows)

    prevalence = y_train.mean(axis=0)
    model_scores = {
        "training-prevalence": np.broadcast_to(prevalence, y_test.shape),
        "ESM2-centroid": _centroid_scores(train_embeddings, test_embeddings, y_train),
    }
    if include_knn:
        model_scores[f"ESM2-kNN-k{k}"] = _knn_scores(
            train_embeddings, test_embeddings, y_train, k, batch_size
        )
    if include_oracle:
        model_scores["inherited-label-oracle"] = y_test * 0.98 + 0.01

    prediction_rows = []
    for model_id, matrix in model_scores.items():
        for row, isoform in enumerate(test_isoforms):
            for column, term in enumerate(terms):
                prediction_rows.append(
                    {
                        "model_id": model_id,
                        "run_id": "common-core-original-split",
                        "seed": 0,
                        "isoform_id": isoform,
                        "label_id": term,
                        "score": float(matrix[row, column]),
                    }
                )
    predictions = pd.DataFrame(prediction_rows)

    paths = {
        "samples": output_dir / "samples.tsv",
        "labels": output_dir / "labels.tsv",
        "predictions": output_dir / "predictions.tsv.gz",
        "manifest": output_dir / "manifest.yaml",
    }
    write_table(samples, paths["samples"])
    write_table(labels, paths["labels"])
    predictions.to_csv(paths["predictions"], sep="\t", index=False, compression="gzip")
    manifest = {
        "model_id": "DIFFUSE-Dataset2-baseline-bundle",
        "version": "1.0",
        "protocol": "common-core-original-split",
        "score_semantics": "probability",
        "dataset": "DIFFUSE Dataset #2 human",
        "label_semantics": "gene-inherited",
        "homology_audit": "not_available_until_sequence_clustering",
        "models": list(model_scores),
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return {
        "paths": {key: str(value) for key, value in paths.items()},
        "train_isoforms": len(train_isoforms),
        "test_isoforms": len(test_isoforms),
        "test_genes": len(unique_test_genes),
        "terms": len(terms),
        "models": list(model_scores),
    }

