"""CiABL: completeness-induced adaptive broad learning with WRDA.

The network is deliberately implemented as the broad learning system in the
paper rather than replaced by a neural approximation.  Mapping and enhancement
nodes are fixed random BLS nodes; the output layer is solved by the WRDA
closed form.  Target labels are used only after fitting for evaluation and the
optional post-hoc contribution report.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.svm import SVC
from sklearn.preprocessing import OneHotEncoder

from comparisons.common import (
    DATASET_CONFIGS, add_experiment_args, make_datasets, print_epoch_metrics,
    run_experiments, save_result,
)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class CiABL:
    def __init__(self, eeg_dim, eye_dim, n_classes, n_groups=11, nodes_per_group=31,
                 enhancement_nodes=310, regularization=2 ** -30, alpha=1.0, mu=0.5,
                 seed=42):
        self.eeg_dim = eeg_dim
        self.eye_dim = eye_dim
        self.input_dim = eeg_dim + eye_dim
        self.n_classes = n_classes
        self.n_groups = n_groups
        self.nodes_per_group = nodes_per_group
        self.enhancement_nodes = enhancement_nodes
        self.regularization = regularization
        self.alpha = alpha
        self.mu = mu
        rng = np.random.default_rng(seed)
        self.mapping_weights = []
        self.mapping_biases = []
        for input_dim in (eeg_dim, eye_dim):
            self.mapping_weights.append([
                rng.normal(0.0, 1.0 / np.sqrt(input_dim), (input_dim, nodes_per_group))
                for _ in range(n_groups)
            ])
            self.mapping_biases.append([rng.normal(0.0, 0.1, nodes_per_group) for _ in range(n_groups)])
        self.enhancement_weight = rng.normal(
            0.0, 1.0 / np.sqrt(2 * n_groups * nodes_per_group),
            (2 * n_groups * nodes_per_group, enhancement_nodes),
        )
        self.enhancement_bias = rng.normal(0.0, 0.1, enhancement_nodes)
        self.output_weight = None

    def representation(self, eeg, eye):
        modalities = (eeg, eye)
        nodes = []
        for modality, weights, biases in zip(modalities, self.mapping_weights, self.mapping_biases):
            for weight, bias in zip(weights, biases):
                nodes.append(sigmoid(modality @ weight + bias))
        z_all = np.concatenate(nodes, axis=1)
        enhancement = np.tanh(z_all @ self.enhancement_weight + self.enhancement_bias)
        return np.concatenate([z_all, enhancement], axis=1)

    @staticmethod
    def _alignment_matrix(source, target, source_labels, target_labels, n_classes, mu):
        # A^T M A is formed directly from mean-difference vectors, avoiding the
        # O((ns+nt)^2) matrix used in the paper's equivalent trace expression.
        total = source.shape[0] + target.shape[0]
        marginal_vector = np.concatenate([
            np.full(source.shape[0], 1.0 / source.shape[0]),
            np.full(target.shape[0], -1.0 / target.shape[0]),
        ])
        all_features = np.concatenate([source, target], axis=0)
        marginal_projection = all_features.T @ marginal_vector
        matrix = (1.0 - mu) * np.outer(marginal_projection, marginal_projection)
        for label in range(n_classes):
            source_mask = source_labels == label
            target_mask = target_labels == label
            if not source_mask.any() or not target_mask.any():
                continue
            conditional_vector = np.zeros(total, dtype=np.float64)
            source_indices = np.flatnonzero(source_mask)
            target_indices = np.flatnonzero(target_mask) + source.shape[0]
            conditional_vector[source_indices] = 1.0 / source_mask.sum()
            conditional_vector[target_indices] = -1.0 / target_mask.sum()
            projection = all_features.T @ conditional_vector
            matrix += mu * np.outer(projection, projection)
        return matrix

    def fit(self, source_eeg, source_eye, source_labels, target_eeg, target_eye):
        source_features = self.representation(source_eeg, source_eye)
        target_features = self.representation(target_eeg, target_eye)
        svm = SVC(C=1.0, kernel="rbf")
        svm.fit(source_features, source_labels)
        target_pseudo = svm.predict(target_features)
        all_features = np.concatenate([source_features, target_features], axis=0)
        alignment = self._alignment_matrix(
            source_features, target_features, source_labels, target_pseudo,
            self.n_classes, self.mu,
        )
        regularized = source_features.T @ source_features
        regularized = regularized + self.regularization * np.eye(regularized.shape[0])
        regularized = regularized + self.alpha * alignment
        labels = np.eye(self.n_classes, dtype=np.float64)[source_labels]
        right_hand = source_features.T @ labels
        try:
            self.output_weight = np.linalg.solve(regularized, right_hand)
        except np.linalg.LinAlgError:
            self.output_weight = np.linalg.pinv(regularized) @ right_hand
        return target_pseudo

    def decision_function(self, eeg, eye):
        if self.output_weight is None:
            raise RuntimeError("CiABL must be fitted before prediction")
        return self.representation(eeg, eye) @ self.output_weight

    def predict(self, eeg, eye):
        return self.decision_function(eeg, eye).argmax(axis=1)

    def group_importance(self, eeg, eye, labels, repeats=3):
        """Permutation-style post-hoc approximation of the paper's SAGE report."""
        base = (self.predict(eeg, eye) == labels).mean()
        result = {"eeg": [], "eye": [], "baseline_accuracy": float(base)}
        rng = np.random.default_rng(1234)
        for name, width, offset in (("eeg", self.eeg_dim, 0), ("eye", self.eye_dim, self.eeg_dim)):
            values = []
            for index in range(width):
                drops = []
                for _ in range(repeats):
                    eeg_copy, eye_copy = eeg.copy(), eye.copy()
                    if name == "eeg":
                        eeg_copy[:, index] = eeg_copy[rng.permutation(len(eeg_copy)), index]
                    else:
                        eye_copy[:, index] = eye_copy[rng.permutation(len(eye_copy)), index]
                    drops.append(base - (self.predict(eeg_copy, eye_copy) == labels).mean())
                values.append(float(np.mean(drops)))
            result[name] = values
        if self.eeg_dim % 5 == 0:
            channels = self.eeg_dim // 5
            result["eeg_channel_importance"] = [
                float(sum(result["eeg"][channel + band * channels] for band in range(5)))
                for channel in range(channels)
            ]
        return result


def arrays(dataset):
    eeg, eye, labels = [], [], []
    for index in range(len(dataset)):
        current_eeg, current_eye, current_label = dataset[index]
        eeg.append(np.asarray(current_eeg).reshape(-1))
        eye.append(np.asarray(current_eye).reshape(-1))
        labels.append(int(current_label))
    return np.asarray(eeg, dtype=np.float64), np.asarray(eye, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def wasserstein_transfer_distance(source, target):
    source_eeg, source_eye, _ = source
    target_eeg, target_eye, _ = target
    eeg_distance = np.mean([
        wasserstein_distance(source_eeg[:, index], target_eeg[:, index])
        for index in range(source_eeg.shape[1])
    ])
    eye_distance = np.mean([
        wasserstein_distance(source_eye[:, index], target_eye[:, index])
        for index in range(source_eye.shape[1])
    ])
    return float(eeg_distance + eye_distance)


def run_one(args, dataset_name, session, val_subject, device=None):
    del device
    cfg = DATASET_CONFIGS[dataset_name]
    if val_subject not in cfg["subjects"]:
        raise ValueError(f"Unavailable subject {val_subject} for {dataset_name}")
    datasets = make_datasets(dataset_name, session)
    started = perf_counter()
    source_subjects = [s for s in cfg["subjects"] if s != val_subject]
    if args.source_subject is not None:
        source_subjects = [args.source_subject]
    target_arrays = arrays(datasets[val_subject])
    if args.source_subject is None and args.source_count > 0:
        ranked = sorted(
            ((wasserstein_transfer_distance(arrays(datasets[s]), target_arrays), s) for s in source_subjects),
            key=lambda item: item[0],
        )
        source_subjects = [subject for _, subject in ranked[: min(args.source_count, len(ranked))]]
    source_arrays = [arrays(datasets[s]) for s in source_subjects]
    source_eeg = np.concatenate([item[0] for item in source_arrays])
    source_eye = np.concatenate([item[1] for item in source_arrays])
    source_labels = np.concatenate([item[2] for item in source_arrays])
    target_eeg, target_eye, target_labels = target_arrays
    model = CiABL(
        source_eeg.shape[1], source_eye.shape[1], cfg["num_classes"], args.groups,
        args.nodes_per_group, args.enhancement_nodes, args.regularization,
        args.alpha, args.mu, args.seed,
    )
    pseudo = model.fit(source_eeg, source_eye, source_labels, target_eeg, target_eye)
    predictions = model.predict(target_eeg, target_eye)
    scores = model.decision_function(target_eeg, target_eye)
    scores = scores - scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True).clip(min=1e-8)
    from comparisons.common import metrics_from_probabilities
    metrics = metrics_from_probabilities(target_labels, probabilities, cfg["num_classes"])
    print_epoch_metrics("ciabl", dataset_name, session, val_subject, 1, metrics,
                        suffix=f" T={perf_counter() - started:.1f}s (CPU solve)")
    directory = Path(args.output) / dataset_name / f"session_{session}" / f"subject_{val_subject}"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "ciabl_outputs.npz", predictions=predictions, pseudo_labels=pseudo, labels=target_labels)
    if args.explain:
        (directory / "ciabl_explanation.json").write_text(
            json.dumps(model.group_importance(target_eeg, target_eye, target_labels), ensure_ascii=False),
            encoding="utf-8",
        )
    metrics.update({"dataset": dataset_name, "session": session, "subject": val_subject})
    save_result(Path(args.output), dataset_name, metrics)
    return metrics


def parse_args():
    parser = add_experiment_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--source-subject", type=int, default=None)
    parser.add_argument("--source-count", type=int, default=7)
    parser.add_argument("--groups", type=int, default=11)
    parser.add_argument("--nodes-per-group", type=int, default=31)
    parser.add_argument("--enhancement-nodes", type=int, default=310)
    parser.add_argument("--regularization", type=float, default=2 ** -30)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--explain", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args(), run_one)
