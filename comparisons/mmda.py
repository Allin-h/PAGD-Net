"""MMDA: multimodal multisource DA with CMD, centroid and associative losses."""

from __future__ import annotations

import argparse
from time import perf_counter
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch import nn

from comparisons.common import (
    DATASET_CONFIGS, DeviceSplit, add_experiment_args, cycle_loader, device_loader, evaluate,
    make_datasets, print_epoch_metrics, run_experiments, save_checkpoint, save_result, to_device,
)


def cmd(left, right, order=2):
    mean_left, mean_right = left.mean(0), right.mean(0)
    loss = (mean_left - mean_right).pow(2).sum()
    for power in range(2, order + 1):
        loss = loss + ((left - mean_left).pow(power).mean(0) - (right - mean_right).pow(power).mean(0)).pow(2).sum()
    return loss


class EEGSubnetwork(nn.Module):
    def __init__(self, channels=62, bands=5):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(nn.Linear(channels, 10), nn.ReLU(), nn.Linear(10, channels))
        self.conv1 = nn.Sequential(nn.Conv1d(channels, 128, kernel_size=3), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1))
        self.conv2 = nn.Sequential(nn.Conv1d(128, 256, kernel_size=3), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1))

    def forward(self, x):
        attention = self.squeeze(x).squeeze(-1)
        attention = torch.softmax(self.excitation(attention), dim=-1).unsqueeze(-1)
        x = x * attention
        return self.conv2(self.conv1(x)).squeeze(-1)


class EyeSubnetwork(nn.Module):
    def __init__(self, input_dim=33):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.network(x)


class MMDA(nn.Module):
    def __init__(self, eeg_shape=(62, 5), eye_dim=33, n_classes=3, radius=10.0):
        super().__init__()
        self.eeg = EEGSubnetwork(eeg_shape[0], eeg_shape[1])
        self.eye = EyeSubnetwork(eye_dim)
        self.classifier = nn.Linear(256, n_classes)
        self.radius = radius

    def forward(self, eeg, eye):
        eeg_features = self.eeg(eeg)
        eye_features = self.eye(eye)
        fused = torch.maximum(eeg_features, eye_features)
        fused = self.radius * F.normalize(fused, dim=-1)
        return {"logits": self.classifier(fused), "eeg": eeg_features, "eye": eye_features, "fused": fused}


def dynamic_weights(distances):
    if len(distances) == 1:
        return distances[0].new_ones(1)
    values = []
    for index, distance in enumerate(distances):
        others = torch.stack([item.detach() for j, item in enumerate(distances) if j != index])
        a = -distance.detach() + torch.logsumexp(others, dim=0)
        safe_a = torch.where(a.abs() < 1e-6, torch.full_like(a, 1e-6), a)
        values.append(1.0 / safe_a)
    return torch.softmax(torch.stack(values), dim=0)


def centroid_loss(source_features, source_labels, target_features, target_labels, n_classes):
    total = source_features.sum() * 0.0
    count = 0
    for label in range(n_classes):
        source_mask, target_mask = source_labels == label, target_labels == label
        if source_mask.any() and target_mask.any():
            source_center = F.normalize(source_features[source_mask].mean(0, keepdim=True), dim=-1)
            target_center = F.normalize(target_features[target_mask].mean(0, keepdim=True), dim=-1)
            total = total + (1.0 - (source_center * target_center).sum())
            count += 1
    return total / max(count, 1)


def associative_loss(source_probabilities, source_labels, target_probabilities, args):
    forward = torch.softmax(source_probabilities @ target_probabilities.t(), dim=1)
    backward = torch.softmax(target_probabilities @ source_probabilities.t(), dim=1)
    round_trip = forward @ backward
    same_class = source_labels[:, None].eq(source_labels[None, :]).to(round_trip.dtype)
    same_class = same_class / same_class.sum(dim=1, keepdim=True).clamp_min(1.0)
    walker = -(same_class * round_trip.clamp_min(1e-8).log()).sum(dim=1).mean()
    visit = forward.sum(dim=0)
    visit = visit / visit.sum().clamp_min(1e-8)
    uniform = torch.full_like(visit, 1.0 / visit.numel())
    visit_loss = -(uniform * visit.clamp_min(1e-8).log()).sum()
    return args.upsilon_1 * walker + args.upsilon_2 * visit_loss


def batch_loss(model, source_outputs, source_labels, target_output, args):
    source_features = torch.cat([item["fused"] for item in source_outputs])
    source_probabilities = torch.cat([torch.softmax(item["logits"], dim=-1) for item in source_outputs])
    target_features = target_output["fused"]
    target_probabilities = torch.softmax(target_output["logits"], dim=-1)
    target_pseudo = target_probabilities.detach().argmax(dim=-1)
    source_classification = sum(
        F.cross_entropy(item["logits"], labels)
        for item, labels in zip(source_outputs, source_labels)
    ) / len(source_outputs)
    marginal_distances = [cmd(item["fused"], target_features, args.cmd_order) for item in source_outputs]
    marginal_weights = dynamic_weights(marginal_distances)
    marginal = sum(weight * distance for weight, distance in zip(marginal_weights, marginal_distances))
    semantic_distances = [
        centroid_loss(item["fused"], labels, target_features, target_pseudo, args.num_classes)
        for item, labels in zip(source_outputs, source_labels)
    ]
    semantic_weights = dynamic_weights(semantic_distances)
    conditional = sum(
        weight * distance
        for weight, distance in zip(semantic_weights, semantic_distances)
    )
    prediction = associative_loss(source_probabilities, torch.cat(source_labels), target_probabilities, args)
    confidence = target_probabilities.detach().max(dim=-1).values
    separation = -(confidence * target_probabilities[torch.arange(len(target_pseudo), device=target_pseudo.device), target_pseudo].clamp_min(1e-8).log()).mean()
    return source_classification + args.alpha * marginal + args.lambda_s * conditional + args.lambda_p * prediction + args.beta * separation


def run_one(args, dataset_name, session, val_subject, device):
    cfg = DATASET_CONFIGS[dataset_name]
    if val_subject not in cfg["subjects"]:
        raise ValueError(f"Unavailable subject {val_subject} for {dataset_name}")
    datasets = make_datasets(dataset_name, session)
    source_subjects = [s for s in cfg["subjects"] if s != val_subject]
    sample_eeg, sample_eye, _ = datasets[val_subject][0]
    model = MMDA(tuple(sample_eeg.shape), sample_eye.shape[0], cfg["num_classes"], args.radius).to(device)
    args.num_classes = cfg["num_classes"]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # This method walks one loader per source subject, so each subject gets its
    # own resident split; the total footprint is the same as one concatenated
    # split because the sources are still stored once. ``device_loader`` keeps
    # the DataLoader and its sampler, so batch order and RNG are unchanged.
    source_stores = [DeviceSplit.from_dataset(datasets[s], device) for s in source_subjects]
    source_loaders = [device_loader(store, args.batch_size, True) for store in source_stores]
    source_iterators = [cycle_loader(loader) for loader in source_loaders]
    target_store = DeviceSplit.from_dataset(datasets[val_subject], device)
    target_loader = device_loader(target_store, args.batch_size, True)
    target_batches = cycle_loader(target_loader)
    steps = max(len(loader) for loader in source_loaders)
    validation_loader = device_loader(target_store, args.batch_size)
    directory = Path(args.output) / dataset_name / f"session_{session}" / f"subject_{val_subject}"
    best = {"accuracy": -1.0, "macro_f1": -1.0, "auc": -1.0}
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        for _ in range(steps):
            source_batches = [next(iterator) for iterator in source_iterators]
            target_batch = next(target_batches)
            source_values = [to_device(batch, device) for batch in source_batches]
            target_eeg, target_eye, _ = to_device(target_batch, device)
            outputs, labels = [], []
            for source_eeg, source_eye, source_label in source_values:
                outputs.append(model(source_eeg, source_eye))
                labels.append(source_label)
            loss = batch_loss(model, outputs, labels, model(target_eeg, target_eye), args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        current = evaluate(model, validation_loader, device, cfg["num_classes"])
        print_epoch_metrics("mmda", dataset_name, session, val_subject, epoch, current,
                            suffix=f" T={perf_counter() - started:.1f}s")
        if current["accuracy"] > best["accuracy"]:
            best = {key: current[key] for key in best}
            save_checkpoint(directory / "best_checkpoint.pt", model, current, args)
    result = {"dataset": dataset_name, "session": session, "subject": val_subject, **best}
    save_result(Path(args.output), dataset_name, result)
    return result


def parse_args():
    parser = add_experiment_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--lambda-s", type=float, default=0.01)
    parser.add_argument("--lambda-p", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--radius", type=float, default=10.0)
    parser.add_argument("--cmd-order", type=int, default=2)
    parser.add_argument("--upsilon-1", type=float, default=1.0)
    parser.add_argument("--upsilon-2", type=float, default=0.6)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args(), run_one)
