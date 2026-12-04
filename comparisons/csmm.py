"""CSMM reproduction using the authors' public implementation details.

The public repository is cloned under ``_external/CSMM``.  Its pipeline has
three distinct stages: a shallow/deep SANN for each modality with self-paced
source-domain selection, an EFCL modal-fusion model with three attention
blocks and momentum queues, and decision fusion of EEG, eye and cross-modal
logits.  This script keeps those stages explicit while using this project's
server-side ``EmotionDataset`` adapter.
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
from torch.utils.data import DataLoader, TensorDataset

from comparisons.common import (
    DATASET_CONFIGS, DeviceSplit, add_experiment_args, cycle_loader, device_loader, evaluate,
    make_datasets, print_epoch_metrics, run_experiments, save_checkpoint, save_result, to_device,
)

import warnings
warnings.filterwarnings("ignore")


class ReverseLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class SANN(nn.Module):
    def __init__(self, input_dim, classes, eye=False):
        super().__init__()
        shallow_width = 256 if eye else 128
        shallow_out = 256 if eye else 128
        deep_out = 128 if eye else 32
        domain_width = 32 if eye else 128
        self.shallow = nn.Sequential(
            nn.Linear(input_dim, shallow_width), nn.BatchNorm1d(shallow_width),
            nn.ReLU(), nn.Dropout(), nn.Linear(shallow_width, shallow_out),
            nn.BatchNorm1d(shallow_out), nn.ReLU(),
        )
        self.deep = nn.Sequential(nn.Linear(shallow_out, deep_out), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(deep_out, classes), nn.LogSoftmax(dim=1))
        self.domain_classifier = nn.Sequential(
            nn.Linear(shallow_out, domain_width), nn.ReLU(), nn.Dropout(),
            nn.Linear(domain_width, 2), nn.LogSoftmax(dim=1),
        )

    def forward(self, x, alpha=0.0):
        shallow = self.shallow(x.flatten(1))
        deep = self.deep(shallow)
        return {
            "shallow": shallow, "deep": deep, "logits": self.classifier(deep),
            "domain": self.domain_classifier(ReverseLayer.apply(shallow, alpha)),
        }


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, output_dim, heads=1, dropout=0.1):
        super().__init__()
        if input_dim % heads != 0:
            raise ValueError("input_dim must be divisible by heads")
        self.input_dim = input_dim
        self.heads = heads
        self.head_dim = input_dim // heads
        self.qkv = nn.Linear(input_dim, input_dim * 3)
        self.attention_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        batch, tokens, _ = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv[0], qkv[1], qkv[2]
        energy = torch.matmul(queries, keys.transpose(-2, -1))
        attention = torch.softmax(energy, dim=-1) / (self.input_dim ** 0.5)
        attention = self.attention_dropout(attention)
        output = torch.matmul(attention, values)
        output = output.transpose(1, 2).reshape(batch, tokens, self.input_dim)
        return self.projection(output), attention


class SAM(nn.Module):
    def __init__(self, input_dim, first_dim=64):
        super().__init__()
        self.attention_1 = MultiHeadAttention(input_dim, first_dim)
        self.norm_1 = nn.LayerNorm(first_dim)
        self.attention_2 = MultiHeadAttention(first_dim, 128)
        self.norm_2 = nn.LayerNorm(128)
        self.attention_3 = MultiHeadAttention(128, 64)
        self.norm_3 = nn.LayerNorm(64)

    def forward(self, x):
        first, weights_1 = self.attention_1(x)
        first = F.relu(self.norm_1(first))
        second, weights_2 = self.attention_2(first)
        second = F.relu(self.norm_2(second))
        third, weights_3 = self.attention_3(second)
        output = F.relu(first + self.norm_3(third))
        return output, (weights_1, weights_2, weights_3)


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_1 = MultiHeadAttention(128, 32)
        self.norm_1 = nn.LayerNorm(32)
        self.attention_2 = MultiHeadAttention(32, 64)
        self.norm_2 = nn.LayerNorm(64)
        self.attention_3 = MultiHeadAttention(64, 32)
        self.norm_3 = nn.LayerNorm(32)

    def forward(self, x):
        first, weights_1 = self.attention_1(x)
        first = F.relu(self.norm_1(first))
        second, weights_2 = self.attention_2(first)
        second = F.relu(self.norm_2(second))
        third, weights_3 = self.attention_3(second)
        output = F.relu(first + self.norm_3(third))
        return output, (weights_1, weights_2, weights_3)


class EFCL(nn.Module):
    def __init__(self, eeg_dim=32, eye_dim=128, classes=3, embed_dim=64,
                 queue_size=4096, temperature=0.5, momentum=0.9):
        super().__init__()
        self.eeg_sam = SAM(128, 64)
        self.eye_sam = SAM(256, 64)
        self.cross_attention = CrossAttention()
        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        self.momentum = momentum
        self.queue_size = queue_size
        self.efm_head = nn.Linear(32, 2)
        self.classifier = nn.Linear(32, classes)
        self.eeg_m = SAM(128, 64)
        self.eye_m = SAM(256, 64)
        self._copy_momentum()
        for parameter in list(self.eeg_m.parameters()) + list(self.eye_m.parameters()):
            parameter.requires_grad_(False)
        self.register_buffer("eeg_queue", F.normalize(torch.randn(embed_dim, queue_size), dim=0))
        self.register_buffer("eye_queue", F.normalize(torch.randn(embed_dim, queue_size), dim=0))
        self.register_buffer("index_queue", torch.full((1, queue_size), -1, dtype=torch.long))
        self.register_buffer("queue_pointer", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _copy_momentum(self):
        self.eeg_m.load_state_dict(self.eeg_sam.state_dict())
        self.eye_m.load_state_dict(self.eye_sam.state_dict())

    @torch.no_grad()
    def _momentum_update(self):
        for online, momentum in ((self.eeg_sam, self.eeg_m), (self.eye_sam, self.eye_m)):
            for parameter, momentum_parameter in zip(online.parameters(), momentum.parameters()):
                momentum_parameter.data.mul_(self.momentum).add_(parameter.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _enqueue(self, eeg_features, eye_features, indices):
        batch = eeg_features.shape[0]
        if batch > self.queue_size:
            eeg_features, eye_features, indices = eeg_features[-self.queue_size:], eye_features[-self.queue_size:], indices[-self.queue_size:]
            batch = self.queue_size
        pointer = int(self.queue_pointer.item())
        positions = (torch.arange(batch, device=eeg_features.device) + pointer) % self.queue_size
        self.eeg_queue[:, positions] = eeg_features.t()
        self.eye_queue[:, positions] = eye_features.t()
        self.index_queue[:, positions] = indices.view(1, -1)
        self.queue_pointer[0] = (pointer + batch) % self.queue_size

    @staticmethod
    def _tokens(features, modality_dim):
        return features.unsqueeze(1)

    def forward(self, eeg, eye, indices=None, labels=None):
        eeg_tokens = self._tokens(eeg, 128)
        eye_tokens = self._tokens(eye, 256)
        eeg_online, eeg_attention = self.eeg_sam(eeg_tokens)
        eye_online, eye_attention = self.eye_sam(eye_tokens)
        eeg_embedding = eeg_online.flatten(1)
        eye_embedding = eye_online.flatten(1)
        if indices is None:
            indices = torch.arange(eeg.shape[0], device=eeg.device)
        with torch.no_grad():
            self._momentum_update()
            eeg_m = self.eeg_m(eeg_tokens)[0].flatten(1)
            eye_m = self.eye_m(eye_tokens)[0].flatten(1)
            eeg_all = torch.cat([eeg_m.t(), self.eeg_queue.detach()], dim=1)
            eye_all = torch.cat([eye_m.t(), self.eye_queue.detach()], dim=1)
            index_all = torch.cat([indices.view(1, -1), self.index_queue.detach()], dim=1)
            targets = torch.eq(indices.view(-1, 1), index_all).float()
            targets = targets / targets.sum(dim=1, keepdim=True).clamp_min(1.0)
        similarity_eeg_eye = eeg_embedding @ eye_all / self.temperature.clamp_min(1e-4)
        similarity_eye_eeg = eye_embedding @ eeg_all / self.temperature.clamp_min(1e-4)
        contrastive = -0.5 * (
            torch.sum(F.log_softmax(similarity_eeg_eye, dim=1) * targets, dim=1).mean()
            + torch.sum(F.log_softmax(similarity_eye_eeg, dim=1) * targets, dim=1).mean()
        )
        if self.training:
            self._enqueue(F.normalize(eeg_m, dim=-1), F.normalize(eye_m, dim=-1), indices)
        positive_input = torch.cat([eeg_embedding, eye_embedding], dim=1).unsqueeze(1)
        positive = self.cross_attention(positive_input)[0]
        positive = positive.flatten(1)
        positive_logits = self.classifier(positive)
        with torch.no_grad():
            weights_eeg_eye = F.softmax(similarity_eeg_eye[:, : eeg.shape[0]], dim=1)
            weights_eye_eeg = F.softmax(similarity_eye_eeg[:, : eeg.shape[0]], dim=1)
        negative_eye = torch.stack([eye_embedding[torch.multinomial(weights_eeg_eye[row], 1).item()] for row in range(eeg.shape[0])])
        negative_eeg = torch.stack([eeg_embedding[torch.multinomial(weights_eye_eeg[row], 1).item()] for row in range(eeg.shape[0])])
        negative_input = torch.cat([
            torch.cat([negative_eeg, eeg_embedding], dim=0),
            torch.cat([eye_embedding, negative_eye], dim=0),
        ], dim=1).unsqueeze(1)
        negative = self.cross_attention(negative_input)[0].flatten(1)
        matching_logits = self.efm_head(torch.cat([positive, negative], dim=0))
        matching_labels = torch.cat([
            torch.ones(eeg.shape[0], dtype=torch.long, device=eeg.device),
            torch.zeros(2 * eeg.shape[0], dtype=torch.long, device=eeg.device),
        ])
        matching_loss = F.cross_entropy(matching_logits, matching_labels)
        return {
            "logits": positive_logits, "eeg_logits": torch.zeros_like(positive_logits),
            "eye_logits": torch.zeros_like(positive_logits), "cross_logits": positive_logits,
            "contrastive_loss": contrastive, "matching_loss": matching_loss,
            "attention": (eeg_attention, eye_attention), "cross_attention": self.cross_attention,
        }


class CSMMInference(nn.Module):
    def __init__(self, fusion, eeg_sann, eye_sann):
        super().__init__()
        self.fusion = fusion
        self.eeg_sann = eeg_sann
        self.eye_sann = eye_sann

    def forward(self, eeg, eye):
        fusion_output = self.fusion(eeg, eye)
        eeg_logits = self.eeg_sann.classifier(self.eeg_sann.deep(eeg))
        eye_logits = self.eye_sann.classifier(self.eye_sann.deep(eye))
        fused_logits = (
            F.normalize(eeg_logits, p=1, dim=1)
            + F.normalize(eye_logits, p=1, dim=1)
            + F.normalize(fusion_output["logits"], p=1, dim=1)
        )
        fusion_output["eeg_logits"] = eeg_logits
        fusion_output["eye_logits"] = eye_logits
        fusion_output["logits"] = fused_logits
        return fusion_output


def train_sann(model, source_stores, target_store, args, device, modality):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.sann_lr, weight_decay=args.sann_weight_decay)
    # Source and target rows are already on the device; the cycle loaders keep
    # the original shuffled order because a real DataLoader is still used.
    source_loaders = [cycle_loader(device_loader(store, args.batch_size, True))
                      for store in source_stores]
    target_loader = cycle_loader(device_loader(target_store, args.batch_size, True))
    remaining = set(range(len(source_stores)))
    for epoch in range(1, args.sann_epochs + 1):
        started = perf_counter()
        remaining = set(range(len(source_stores)))
        while remaining:
            target_batch = next(target_loader)
            target_value = target_batch[0 if modality == "eeg" else 1].to(device).flatten(1)
            with torch.no_grad():
                candidates = []
                target_domain = model(target_value, 0.0)["domain"]
                for index in remaining:
                    source_batch = next(source_loaders[index])
                    source_value = source_batch[0 if modality == "eeg" else 1].to(device).flatten(1)
                    source_domain = model(source_value, 0.0)["domain"]
                    domain_labels = torch.cat([
                        torch.zeros(source_domain.shape[0], dtype=torch.long, device=device),
                        torch.ones(target_domain.shape[0], dtype=torch.long, device=device),
                    ])
                    score = -F.nll_loss(torch.cat([source_domain, target_domain]), domain_labels)
                    candidates.append((float(score), index))
            selected = min(candidates)[1]
            remaining.remove(selected)
            for _ in range(args.sann_steps):
                source_batch = next(source_loaders[selected])
                target_batch = next(target_loader)
                source_value, labels = source_batch[0 if modality == "eeg" else 1].to(device).flatten(1), source_batch[2].to(device)
                target_value = target_batch[0 if modality == "eeg" else 1].to(device).flatten(1)
                source_output = model(source_value, args.domain_alpha)
                target_output = model(target_value, args.domain_alpha)
                domain_labels = torch.cat([
                    torch.zeros(source_output["domain"].shape[0], dtype=torch.long, device=device),
                    torch.ones(target_output["domain"].shape[0], dtype=torch.long, device=device),
                ])
                loss = F.nll_loss(source_output["logits"], labels)
                loss = loss + args.domain_weight * F.nll_loss(torch.cat([source_output["domain"], target_output["domain"]]), domain_labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(f"[csmm/sann] modality={modality} epoch={epoch:02d} T={perf_counter() - started:.1f}s",
              flush=True)


def run_one(args, dataset_name, session, val_subject, device):
    cfg = DATASET_CONFIGS[dataset_name]
    if val_subject not in cfg["subjects"]:
        raise ValueError(f"Unavailable subject {val_subject} for {dataset_name}")
    datasets = make_datasets(dataset_name, session)
    source_subjects = [subject for subject in cfg["subjects"] if subject != val_subject]
    sample_eeg, sample_eye, _ = datasets[val_subject][0]
    eeg_dim = int(sample_eeg.size)
    eye_dim = int(sample_eye.size)
    eeg_sann = SANN(eeg_dim, cfg["num_classes"], eye=False).to(device)
    eye_sann = SANN(eye_dim, cfg["num_classes"], eye=True).to(device)
    # Each subject's whole split lives on the device (11 subjects x 842 x 310
    # floats is about 11 MB on SEED); the loaders below only move indices.
    source_stores = [DeviceSplit.from_dataset(datasets[subject], device)
                     for subject in source_subjects]
    target_store = DeviceSplit.from_dataset(datasets[val_subject], device)
    train_sann(eeg_sann, source_stores, target_store, args, device, "eeg")
    train_sann(eye_sann, source_stores, target_store, args, device, "eye")
    eeg_sann.eval()
    eye_sann.eval()
    source_arrays, target_arrays = [], []
    with torch.no_grad():
        for store in source_stores:
            loader = device_loader(store, args.batch_size)
            eeg_features, eye_features, labels = [], [], []
            for eeg, eye, target in loader:
                eeg_out = eeg_sann(eeg.to(device).flatten(1), 0.0)
                eye_out = eye_sann(eye.to(device).flatten(1), 0.0)
                eeg_features.append(eeg_out["shallow"].cpu())
                eye_features.append(eye_out["shallow"].cpu())
                labels.append(target.cpu())
            source_arrays.append((torch.cat(eeg_features), torch.cat(eye_features), torch.cat(labels)))
        target_loader = device_loader(target_store, args.batch_size)
        eeg_features, eye_features, labels = [], [], []
        for eeg, eye, target in target_loader:
            eeg_features.append(eeg_sann(eeg.to(device).flatten(1), 0.0)["shallow"].cpu())
            eye_features.append(eye_sann(eye.to(device).flatten(1), 0.0)["shallow"].cpu())
            labels.append(target.cpu())
        target_arrays.append((torch.cat(eeg_features), torch.cat(eye_features), torch.cat(labels)))
    source_eeg = torch.cat([item[0] for item in source_arrays])
    source_eye = torch.cat([item[1] for item in source_arrays])
    source_labels = torch.cat([item[2] for item in source_arrays])
    target_eeg, target_eye, target_labels = target_arrays[0]
    source_eeg, target_eeg = minmax_pair_scale(source_eeg, target_eeg)
    source_eye, target_eye = minmax_pair_scale(source_eye, target_eye)
    fusion = EFCL(classes=cfg["num_classes"], queue_size=args.queue_size, temperature=args.temperature, momentum=args.momentum).to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # The fusion stage used to re-upload these four tensors batch by batch. They
    # are small (~4 MB of features per fold), so they go up once and stay there;
    # ``TensorDataset`` then collates on the device and ``shuffle=True`` still
    # draws its permutation from the same sampler as before.
    source_indices = torch.arange(source_labels.shape[0], dtype=torch.long, device=device)
    source_loader = DataLoader(
        TensorDataset(source_eeg.to(device), source_eye.to(device),
                      source_labels.to(device), source_indices),
        args.batch_size, shuffle=True, drop_last=True)
    validation_loader = DataLoader(
        TensorDataset(target_eeg.to(device), target_eye.to(device), target_labels.to(device)),
        args.batch_size)
    inference_model = CSMMInference(fusion, eeg_sann, eye_sann).to(device)
    directory = Path(args.output) / dataset_name / f"session_{session}" / f"subject_{val_subject}"
    best = {"accuracy": -1.0, "macro_f1": -1.0, "auc": -1.0}
    for epoch in range(args.epochs):
        started = perf_counter()
        fusion.train()
        for eeg, eye, labels, indices in source_loader:
            output = fusion(
                eeg.to(device), eye.to(device), indices=indices.to(device), labels=labels.to(device)
            )
            loss = args.contrastive_weight * output["contrastive_loss"] + output["matching_loss"] + F.cross_entropy(output["logits"], labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        # The public implementation's test path uses the positive cross-modal
        # classifier; evaluate through the same path without queue updates.
        current = evaluate(inference_model, validation_loader, device, cfg["num_classes"])
        print_epoch_metrics("csmm", dataset_name, session, val_subject, epoch + 1, current,
                            suffix=f" T={perf_counter() - started:.1f}s")
        if current["accuracy"] > best["accuracy"]:
            best = {key: current[key] for key in best}
            save_checkpoint(directory / "best_checkpoint.pt", inference_model, current, args)
    result = {"dataset": dataset_name, "session": session, "subject": val_subject, **best}
    save_result(Path(args.output), dataset_name, result)
    return result


def minmax_pair_scale(source, target):
    combined = torch.cat([source, target], dim=0)
    minimum = combined.amin(dim=0, keepdim=True)
    maximum = combined.amax(dim=0, keepdim=True)
    scaled = 2.0 * (combined - minimum) / (maximum - minimum).clamp_min(1e-8) - 1.0
    return scaled[: source.shape[0]], scaled[source.shape[0] :]


def parse_args():
    parser = add_experiment_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--sann-epochs", type=int, default=2)
    parser.add_argument("--sann-steps", type=int, default=1)
    parser.add_argument("--sann-lr", type=float, default=2e-3)
    parser.add_argument("--sann-weight-decay", type=float, default=1e-3)
    parser.add_argument("--domain-alpha", type=float, default=0.7)
    parser.add_argument("--domain-weight", type=float, default=1.0)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--contrastive-weight", type=float, default=0.9)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args(), run_one)
