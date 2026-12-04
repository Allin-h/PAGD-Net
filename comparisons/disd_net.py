"""DISD-Net: dynamic intra/inter-modal interaction, self-distillation and DA."""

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


class EEGModalityEncoder(nn.Module):
    def __init__(self, bands=5, dim=128, heads=4):
        super().__init__()
        self.spatial = nn.Conv1d(bands, dim, kernel_size=3, padding=1)
        self.spatial_score = nn.Linear(dim, 1)
        self.temporal = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        features = self.spatial(x.transpose(1, 2)).transpose(1, 2)
        weights = torch.softmax(self.spatial_score(features).squeeze(-1), dim=1).unsqueeze(-1)
        spatial = features * weights + features
        temporal, _ = self.temporal(spatial, spatial, spatial, need_weights=False)
        return self.norm(spatial + temporal)


class EyeModalityEncoder(nn.Module):
    def __init__(self, input_dim=33, dim=128):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, dim), nn.ReLU())

    def forward(self, x):
        return self.network(x).unsqueeze(1)


class DynamicInteractive(nn.Module):
    def __init__(self, dim=128, layers=2, heads=4):
        super().__init__()
        self.layers = layers
        self.e_intra = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.f_intra = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.f_to_e = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.e_to_f = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.e_second = nn.MultiheadAttention(dim * 2, heads, batch_first=True)
        self.f_second = nn.MultiheadAttention(dim * 2, heads, batch_first=True)
        self.f_to_e_second = nn.MultiheadAttention(dim * 2, heads, batch_first=True)
        self.e_to_f_second = nn.MultiheadAttention(dim * 2, heads, batch_first=True)
        self.e_norm = nn.LayerNorm(dim * 2)
        self.f_norm = nn.LayerNorm(dim * 2)

    @staticmethod
    def attention(module, query, key, value):
        output, _ = module(query, key, value, need_weights=False)
        return output

    def forward(self, eeg, eye):
        eeg_intra = self.attention(self.e_intra[0], eeg, eeg, eeg)
        eye_intra = self.attention(self.f_intra[0], eye, eye, eye)
        eeg_cross = self.attention(self.f_to_e[0], eeg, eye, eye)
        eye_cross = self.attention(self.e_to_f[0], eye, eeg, eeg)
        eeg_first = eeg + eeg_intra
        eye_first = eye + eye_intra
        eeg_cross_first = eeg + eeg_cross
        eye_cross_first = eye + eye_cross
        eeg_second_input = torch.cat([eeg_first, eeg_cross_first], dim=-1)
        eye_second_input = torch.cat([eye_first, eye_cross_first], dim=-1)
        eeg_intra_second = self.attention(self.e_second, eeg_second_input, eeg_second_input, eeg_second_input)
        eye_intra_second = self.attention(self.f_second, eye_second_input, eye_second_input, eye_second_input)
        eeg_cross_second = self.attention(self.f_to_e_second, eeg_second_input, eye_second_input, eye_second_input)
        eye_cross_second = self.attention(self.e_to_f_second, eye_second_input, eeg_second_input, eeg_second_input)
        eeg_interactions = torch.cat([eeg_first, eeg_cross_first, eeg_intra_second, eeg_cross_second], dim=-1)
        eye_interactions = torch.cat([eye_first, eye_cross_first, eye_intra_second, eye_cross_second], dim=-1)
        return eeg_interactions.mean(dim=1), eye_interactions.mean(dim=1)


class DISDNet(nn.Module):
    def __init__(self, eeg_shape=(62, 5), eye_dim=33, n_classes=3, dim=128, domain_reversal=1.0):
        super().__init__()
        self.eeg_encoder = EEGModalityEncoder(eeg_shape[1], dim)
        self.eye_encoder = EyeModalityEncoder(eye_dim, dim)
        self.interaction = DynamicInteractive(dim, layers=2)
        interaction_dim = dim * 6
        self.eeg_student = nn.Linear(interaction_dim, n_classes)
        self.eye_student = nn.Linear(interaction_dim, n_classes)
        self.da_feature = nn.Sequential(nn.Linear(interaction_dim * 2, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU())
        self.label_classifier = nn.Linear(128, n_classes)
        self.domain_classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
        self.domain_reversal = domain_reversal

    def forward(self, eeg, eye):
        eeg_sequence = self.eeg_encoder(eeg)
        eye_sequence = self.eye_encoder(eye)
        eeg_interaction, eye_interaction = self.interaction(eeg_sequence, eye_sequence)
        joint = torch.cat([eeg_interaction, eye_interaction], dim=-1)
        transferred = self.da_feature(joint)
        label_logits = self.label_classifier(transferred)
        return {
            "teacher_logits": label_logits,
            "eeg_student_logits": self.eeg_student(eeg_interaction),
            "eye_student_logits": self.eye_student(eye_interaction),
            "label_logits": label_logits,
            "domain_logits": self.domain_classifier(GradientReversal.apply(transferred, self.domain_reversal)),
            "eeg_interaction": eeg_interaction, "eye_interaction": eye_interaction,
        }


def loss_function(source, target, labels, args):
    teacher = source["label_logits"]
    label_loss = F.cross_entropy(teacher, labels)
    student_loss = F.cross_entropy(source["eeg_student_logits"], labels) + F.cross_entropy(source["eye_student_logits"], labels)
    teacher_probability = torch.softmax(teacher.detach() / args.temperature, dim=-1)
    student_probability = [
        torch.log_softmax(source[key] / args.temperature, dim=-1)
        for key in ("eeg_student_logits", "eye_student_logits")
    ]
    distillation = sum(F.kl_div(item, teacher_probability, reduction="batchmean") for item in student_probability)
    source_domain = torch.zeros(source["domain_logits"].shape[0], dtype=torch.long, device=labels.device)
    target_domain = torch.ones(target["domain_logits"].shape[0], dtype=torch.long, device=labels.device)
    domain = F.cross_entropy(
        torch.cat([source["domain_logits"], target["domain_logits"]]),
        torch.cat([source_domain, target_domain]),
    )
    return label_loss + args.lambda_distill * (student_loss + args.temperature ** 2 * distillation) + args.gamma_domain * domain


def run_one(args, dataset_name, session, val_subject, device):
    cfg = DATASET_CONFIGS[dataset_name]
    if val_subject not in cfg["subjects"]:
        raise ValueError(f"Unavailable subject {val_subject} for {dataset_name}")
    datasets = make_datasets(dataset_name, session)
    source_subjects = [s for s in cfg["subjects"] if s != val_subject]
    sample_eeg, sample_eye, _ = datasets[val_subject][0]
    model = DISDNet(tuple(sample_eeg.shape), sample_eye.shape[0], cfg["num_classes"], domain_reversal=args.domain_reversal).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Both splits stay resident on the device for the whole fold (about 12 MB on
    # SEED), so a batch is one index_select instead of a per-row collate plus a
    # host->device copy. The rows and their order are unchanged: the loader is
    # still a DataLoader, only its collate step differs.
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
            loss = loss_function(model(source_eeg, source_eye), model(target_eeg, target_eye), source_labels, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        current = evaluate(model, validation_loader, device, cfg["num_classes"], "label_logits")
        print_epoch_metrics("disd_net", dataset_name, session, val_subject, epoch, current,
                            suffix=f" T={perf_counter() - started:.1f}s")
        if current["accuracy"] > best["accuracy"]:
            best = {key: current[key] for key in best}
            save_checkpoint(directory / "best_checkpoint.pt", model, current, args)
    result = {"dataset": dataset_name, "session": session, "subject": val_subject, **best}
    save_result(Path(args.output), dataset_name, result)
    return result


def parse_args():
    parser = add_experiment_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(epochs=30)
    parser.add_argument("--lambda-distill", type=float, default=1.0)
    parser.add_argument("--gamma-domain", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--domain-reversal", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args(), run_one)
