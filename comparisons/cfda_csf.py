"""CFDA-CSF: correlated features plus coarse/fine-grained UDA.

This implementation follows Eqs. (1)-(17) of the paper: modality-specific
DFNs, intra-domain CORAL, BN/L2-normalised CMD, fused-feature adversarial
alignment, and confidence-filtered target conditional entropy.
"""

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


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coefficient * grad, None


class FeatureDFN(nn.Module):
    def __init__(self, input_dim, output_dim=128):
        super().__init__()
        widths = [input_dim, 400, 200, 150, output_dim]
        layers = []
        for left, right in zip(widths[:-1], widths[1:]):
            layers.extend([nn.Linear(left, right), nn.BatchNorm1d(right), nn.ReLU(), nn.Dropout(0.1)])
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x.flatten(1))


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim=128):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x, coefficient=1.0):
        return self.network(GradientReversal.apply(x, coefficient))


def covariance(features):
    centered = features - features.mean(dim=0, keepdim=True)
    denominator = max(features.shape[0] - 1, 1)
    return centered.t().matmul(centered) / denominator


def coral(features_a, features_b):
    diff = covariance(features_a) - covariance(features_b)
    dimension = features_a.shape[1]
    return diff.pow(2).sum() / (4.0 * dimension * dimension)


def cmd(features_a, features_b, order=2):
    mean_loss = (features_a.mean(dim=0) - features_b.mean(dim=0)).pow(2).sum()
    loss = mean_loss
    mean_a, mean_b = features_a.mean(dim=0), features_b.mean(dim=0)
    for moment in range(2, order + 1):
        lhs = (features_a - mean_a).pow(moment).mean(dim=0)
        rhs = (features_b - mean_b).pow(moment).mean(dim=0)
        loss = loss + (lhs - rhs).pow(2).sum()
    return loss


class CFDACSF(nn.Module):
    def __init__(self, eeg_shape=(62, 5), eye_dim=33, n_classes=3, domain_reversal=1.0):
        super().__init__()
        self.eeg_encoder = FeatureDFN(eeg_shape[0] * eeg_shape[1])
        self.eye_encoder = FeatureDFN(eye_dim)
        self.eeg_norm = nn.BatchNorm1d(128)
        self.eye_norm = nn.BatchNorm1d(128)
        self.domain = DomainDiscriminator(128)
        self.classifier = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_classes))
        self.domain_reversal = domain_reversal

    def forward(self, eeg, eye):
        eeg_raw = self.eeg_encoder(eeg)
        eye_raw = self.eye_encoder(eye)
        eeg_features = F.normalize(self.eeg_norm(eeg_raw), dim=-1)
        eye_features = F.normalize(self.eye_norm(eye_raw), dim=-1)
        fused = eeg_features + eye_features
        return {
            "logits": self.classifier(fused), "eeg": eeg_features, "eye": eye_features,
            "eeg_raw": eeg_raw, "eye_raw": eye_raw,
            "fused": fused, "domain": self.domain(fused, self.domain_reversal),
        }


def entropy_loss(logits, threshold=0.5):
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=-1)
    reliable = entropy < threshold
    if not reliable.any():
        return logits.sum() * 0.0
    selected = probabilities[reliable]
    confidence = selected.max(dim=-1).values
    return -confidence.clamp_min(1e-8).log().mean()


def adaptation_loss(model, source_output, target_output, source_labels, args):
    source_domain = torch.zeros(source_output["domain"].shape[0], dtype=torch.long, device=source_labels.device)
    target_domain = torch.ones(target_output["domain"].shape[0], dtype=torch.long, device=source_labels.device)
    domain_logits = torch.cat([source_output["domain"], target_output["domain"]])
    domain_labels = torch.cat([source_domain, target_domain])
    domain = F.cross_entropy(domain_logits, domain_labels)
    corr = coral(source_output["eeg_raw"], source_output["eye_raw"]) + coral(target_output["eeg_raw"], target_output["eye_raw"])
    fine = cmd(source_output["eeg"], target_output["eeg"], args.cmd_order)
    fine = fine + cmd(source_output["eye"], target_output["eye"], args.cmd_order)
    coarse = domain
    target_entropy = entropy_loss(target_output["logits"], args.entropy_threshold)
    classification = F.cross_entropy(source_output["logits"], source_labels)
    return classification + args.lambda_corr * corr + args.lambda_a * fine + args.lambda_b * coarse + args.lambda_entropy * target_entropy


def run_one(args, dataset_name, session, val_subject, device):
    cfg = DATASET_CONFIGS[dataset_name]
    datasets = make_datasets(dataset_name, session)
    if val_subject not in cfg["subjects"]:
        raise ValueError(f"Unavailable subject {val_subject} for {dataset_name}")
    source_subjects = [s for s in cfg["subjects"] if s != val_subject]
    sample_eeg, sample_eye, _ = datasets[val_subject][0]
    model = CFDACSF(tuple(sample_eeg.shape), sample_eye.shape[0], cfg["num_classes"], args.domain_reversal).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Both splits stay resident on the device for the whole fold (about 12 MB on
    # SEED), so a batch is one index_select instead of a per-row collate plus a
    # host->device copy. Same rows, same order: ``device_loader`` still contains
    # a DataLoader, so only the collate step differs.
    source_store = DeviceSplit.from_datasets(datasets, source_subjects, device)
    target_store = DeviceSplit.from_dataset(datasets[val_subject], device)
    source_loader = device_loader(source_store, args.batch_size, True)
    target_loader = device_loader(target_store, args.batch_size, True)
    target_batches = cycle_loader(target_loader)
    validation_loader = device_loader(target_store, args.batch_size)
    directory = Path(args.output) / dataset_name / f"session_{session}" / f"subject_{val_subject}"
    best = {"accuracy": -1.0, "macro_f1": -1.0, "auc": -1.0}
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        for source_batch in source_loader:
            target_batch = next(target_batches)
            source_eeg, source_eye, source_labels = to_device(source_batch, device)
            target_eeg, target_eye, _ = to_device(target_batch, device)
            source_output = model(source_eeg, source_eye)
            target_output = model(target_eeg, target_eye)
            loss = adaptation_loss(model, source_output, target_output, source_labels, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        current = evaluate(model, validation_loader, device, cfg["num_classes"])
        print_epoch_metrics("cfda_csf", dataset_name, session, val_subject, epoch, current,
                            suffix=f" T={perf_counter() - started:.1f}s")
        if current["accuracy"] > best["accuracy"]:
            best = {k: current[k] if current[k] == current[k] else best[k] for k in best}
            save_checkpoint(directory / "best_checkpoint.pt", model, current, args)
    result = {"dataset": dataset_name, "session": session, "subject": val_subject, **best}
    save_result(Path(args.output), dataset_name, result)
    return result


def parse_args():
    parser = add_experiment_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--lambda-corr", type=float, default=0.5)
    parser.add_argument("--lambda-a", type=float, default=0.5)
    parser.add_argument("--lambda-b", type=float, default=0.5)
    parser.add_argument("--lambda-entropy", type=float, default=0.1)
    parser.add_argument("--entropy-threshold", type=float, default=0.5)
    parser.add_argument("--cmd-order", type=int, default=2)
    parser.add_argument("--domain-reversal", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args(), run_one)
