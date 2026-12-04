import argparse
import csv
import itertools
import json
from math import exp
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from utils.datasets import EmotionDataset
from network import Net, pseudo_generator


DATASET_CONFIGS = {
    "seed": {"num_subs": 15, "eye_input_dim": 33, "n_classes": 3, "invalid_subjects": {6, 7, 15}},
    "seed_iv": {"num_subs": 15, "eye_input_dim": 31, "n_classes": 4, "invalid_subjects": set()},
    "seed_v": {"num_subs": 16, "eye_input_dim": 33, "n_classes": 5, "invalid_subjects": set()},
}
BRANCH_NAMES = ("eeg", "eye", "fusion")
BRANCH_STAGES = tuple(f"{branch}_branch" for branch in BRANCH_NAMES)
OVERALL_STAGE = "overall"
FINAL_STAGE = "decision_fusion"
DEFAULT_RESULTS_DIR = "/data/normal_data/hzh/first_work/results"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pretrain three decision branches, then train the decision-fusion network and final classifier."
    )
    parser.add_argument(
        "--datasets",
        default="all",
        help="Datasets to run: all, seed, seed_iv, seed_v, or comma-separated names. Default: all.",
    )
    parser.add_argument(
        "--sessions", default="all", help="Sessions to run: all or comma-separated ids, e.g. 1,2.")
    parser.add_argument(
        "--results-dir", default=f"{DEFAULT_RESULTS_DIR}/train", help="Directory to save results")
    parser.add_argument(
        "--skip", action="store_true", help="Skip a completed stage when its checkpoint already exists.")
    parser.add_argument(
        "--train-target",
        default="overall",
        choices=["overall", "eeg", "eye", "fusion"],
        help=(
            "Training target. overall trains the full model end-to-end; eeg/eye/fusion train only that branch; "
            "Default: overall."
        ),
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--output-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject-limit", type=int, default=None, help="Use the first N valid subjects per dataset.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--shuffle-source", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def parse_datasets(value):
    if value == "all":
        return list(DATASET_CONFIGS)
    datasets = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in datasets if item not in DATASET_CONFIGS]
    if invalid:
        raise ValueError(f"Unknown datasets: {invalid}. Valid values: all, {', '.join(DATASET_CONFIGS)}")
    return datasets


def parse_sessions(value):
    if value == "all":
        return [1, 2, 3]
    sessions = [int(item.strip()) for item in value.split(",") if item.strip()]
    invalid = [session for session in sessions if session not in {1, 2, 3}]
    if invalid:
        raise ValueError(f"Invalid sessions: {invalid}. Valid sessions are 1, 2, 3, or all.")
    return sessions


def get_device(args):
    if args.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(args.device)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_valid_subjects(dataset_name, subject_limit=None):
    config = DATASET_CONFIGS[dataset_name]
    subjects = [
        subject_id
        for subject_id in range(1, config["num_subs"] + 1)
        if subject_id not in config["invalid_subjects"]
    ]
    if subject_limit is not None:
        subjects = subjects[:subject_limit]
    return subjects


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def stage_dir(args, stage):
    return Path(args.results_dir) / stage


def checkpoint_path(args, dataset_name, session, test_id, stage):
    return stage_dir(args, stage) / "param" / f"{dataset_name}_{session}_{test_id}.pth"


def dataset_metrics_json_path(args, dataset_name, stage):
    return stage_dir(args, stage) / "metrics" / f"{dataset_name}_summary.json"


def dataset_metrics_csv_path(args, dataset_name, stage):
    return stage_dir(args, stage) / "metrics" / f"{dataset_name}_metrics.csv"


def save_checkpoint(model, args, dataset_name, session, test_id, stage):
    ensure_dir(stage_dir(args, stage) / "param")
    torch.save(
        {
            "dataset": dataset_name,
            "session": session,
            "subject": test_id,
            "stage": stage,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path(args, dataset_name, session, test_id, stage),
    )


def load_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)


def save_dataset_metrics(args, dataset_name, stage, records):
    ensure_dir(stage_dir(args, stage) / "metrics")
    metric_names = ("acc", "f1", "auc")
    summary = {}
    for metric_name in metric_names:
        values = np.asarray([record[metric_name] for record in records], dtype=np.float64)
        summary[metric_name] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
            "var": float(np.nanvar(values)),
        }

    with open(dataset_metrics_json_path(args, dataset_name, stage), "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "stage": stage,
                "fold_metrics": records,
                "summary": summary,
            },
            f,
            indent=2,
        )

    with open(dataset_metrics_csv_path(args, dataset_name, stage), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "stage", "session", "subject", "acc", "f1", "auc"])
        writer.writeheader()
        writer.writerows(records)


def build_loaders(dataset_name, session, test_id, args):
    config = DATASET_CONFIGS[dataset_name]
    source_ids = [
        subject_id
        for subject_id in range(1, config["num_subs"] + 1)
        if subject_id != test_id and subject_id not in config["invalid_subjects"]
    ]
    print("Source ID: ", source_ids)

    target = EmotionDataset(test_id, session, dataset_name)
    sources = [EmotionDataset(source_id, session, dataset_name) for source_id in source_ids]
    source = ConcatDataset(sources)

    source_loader = DataLoader(
        source,
        batch_size=args.batch_size,
        shuffle=args.shuffle_source,
        num_workers=args.num_workers,
    )
    target_loader = DataLoader(
        target,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    return source_loader, target_loader


def build_model(dataset_name, args, device):
    config = DATASET_CONFIGS[dataset_name]
    return Net(
        eeg_input_size=(62, 5),
        d_model=args.d_model,
        n_heads=args.n_heads,
        output_dim=args.output_dim,
        eye_input_dim=config["eye_input_dim"],
        n_classes=config["n_classes"],
        device=device,
    ).to(device)


def freeze_all(model):
    for param in model.parameters():
        param.requires_grad_(False)


def train_only(model, modules, extra_params=None):
    freeze_all(model)
    model.eval()
    for module in modules:
        module.train()
        for param in module.parameters():
            param.requires_grad_(True)
    for param in extra_params or []:
        param.requires_grad_(True)


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def branch_center_loss(model, features, logits, labels, batch_size, lambda_param):
    projected = model.proj(features)
    src_feat = projected[:batch_size]
    tgt_feat = projected[batch_size:]
    tgt_feat, pseudo = pseudo_generator(
        tgt_feat,
        logits[batch_size:].softmax(dim=-1),
        k=model.pseudo_threshold,
    )
    return model.center(src_feat, labels[:batch_size]) + lambda_param * model.center(tgt_feat, pseudo)


def forward_branch_logits(model, eeg, eye):
    eeg_feat = model.encoder.eeg_encoder(eeg)
    eye_feat = model.encoder.eye_encoder(eye)

    eeg_domain = model.encoder.eeg_domain_classifier(eeg_feat)
    eye_domain = model.encoder.eye_domain_classifier(eye_feat)
    eeg_logits = model.encoder.eeg_classifier(eeg_feat)
    eye_logits = model.encoder.eye_classifier(eye_feat)

    align_loss, eeg_aligned, eye_aligned = model.cross_modal_align(eeg_feat, eye_feat)
    _, fusion_out = model.gfn(eeg_aligned, eye_aligned)
    fusion_logits = model.classifier(fusion_out)

    return {
        "eeg_feat": eeg_feat,
        "eye_feat": eye_feat,
        "eeg_domain": eeg_domain,
        "eye_domain": eye_domain,
        "eeg_logits": eeg_logits,
        "eye_logits": eye_logits,
        "fusion_logits": fusion_logits,
        "align_loss": align_loss,
    }


def decision_logits_from_branch_probs(model, eeg, eye):
    with torch.no_grad():
        out = forward_branch_logits_for_eval(model, eeg, eye)
        branch_probs = torch.cat(
            [
                out["eeg_logits"].softmax(dim=-1),
                out["eye_logits"].softmax(dim=-1),
                out["fusion_logits"].softmax(dim=-1),
            ],
            dim=1,
        )
    return model.classifier_fusion(branch_probs)


def forward_branch_logits_for_eval(model, eeg, eye):
    eeg_feat = model.encoder.eeg_encoder(eeg)
    eye_feat = model.encoder.eye_encoder(eye)
    eeg_logits = model.encoder.eeg_classifier(eeg_feat)
    eye_logits = model.encoder.eye_classifier(eye_feat)

    projection = model.cross_modal_align.moco_align.projection
    eeg_aligned = nn.functional.normalize(projection(eeg_feat), dim=1)
    eye_aligned = nn.functional.normalize(projection(eye_feat), dim=1)
    _, fusion_out = model.gfn(eeg_aligned, eye_aligned)
    fusion_logits = model.classifier(fusion_out)

    return {
        "eeg_logits": eeg_logits,
        "eye_logits": eye_logits,
        "fusion_logits": fusion_logits,
    }


@torch.no_grad()
def evaluate_branch_model(model, branch_name, target_loader, device):
    model.eval()
    preds, labels, logits = [], [], []
    logits_key = f"{branch_name}_logits"

    for tgt_eeg, tgt_eye, tgt_y in target_loader:
        tgt_eeg = tgt_eeg.to(device)
        tgt_eye = tgt_eye.to(device)
        tgt_y = tgt_y.to(device)

        out = forward_branch_logits_for_eval(model, tgt_eeg, tgt_eye)
        cls = out[logits_key]
        preds.append(cls.argmax(-1).detach().cpu().numpy())
        labels.append(tgt_y.detach().cpu().numpy())
        logits.append(cls.softmax(1).detach().cpu().numpy())

    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)
    logits = np.concatenate(logits, axis=0)
    metrics = {
        "acc": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="macro")),
    }
    try:
        metrics["auc"] = float(roc_auc_score(labels, logits, multi_class="ovr"))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def select_branch_modules(model, branch_name):
    if branch_name == "eeg":
        return (
            [model.encoder.eeg_encoder, model.encoder.eeg_domain_classifier, model.encoder.eeg_classifier, model.proj],
            [model.proto],
        )
    if branch_name == "eye":
        return (
            [model.encoder.eye_encoder, model.encoder.eye_domain_classifier, model.encoder.eye_classifier, model.proj],
            [model.proto],
        )
    if branch_name == "fusion":
        return [model.cross_modal_align, model.gfn, model.classifier], []
    raise ValueError(f"Unsupported branch: {branch_name}")


def train_decision_branch(
        model, branch_name, source_loader, target_loader, criterion, device, args, dataset_name, session, test_id
    ):
    stage = f"{branch_name}_branch"
    path = checkpoint_path(args, dataset_name, session, test_id, stage)
    if args.skip and path.exists():
        print(f"Skipping completed stage: {path}")
        load_checkpoint(model, path, device)
        metrics = evaluate_branch_model(model, branch_name, target_loader, device)
        print_metrics(f"Skipped {branch_name} branch metrics", metrics)
        return metrics

    modules, extra_params = select_branch_modules(model, branch_name)
    train_only(model, modules, extra_params)
    optim = torch.optim.Adam(trainable_parameters(model), lr=args.lr)
    best_metrics = {"acc": 0.0, "f1": 0.0, "auc": 0.0}

    print(f"Pretraining {branch_name} decision branch")
    for epoch in range(1, args.epochs + 1):
        model.eval()
        for module in modules:
            module.train()
        correct, total = 0, 0
        last_loss = None
        lambda_param = 1 - exp(-(epoch - 1) / args.epochs)

        for (src_eeg, src_eye, src_y), (tgt_eeg, tgt_eye, tgt_y) in zip(source_loader, itertools.cycle(target_loader)):
            src_eeg, src_eye, src_y = src_eeg.to(device), src_eye.to(device), src_y.to(device).long()
            tgt_eeg, tgt_eye, tgt_y = tgt_eeg.to(device), tgt_eye.to(device), tgt_y.to(device).long()

            mix_eeg = torch.cat([src_eeg, tgt_eeg], dim=0)
            mix_eye = torch.cat([src_eye, tgt_eye], dim=0)
            mix_y = torch.cat([src_y, tgt_y], dim=0)
            domain_y = torch.cat([torch.ones_like(src_y), torch.zeros_like(tgt_y)], dim=0)
            source_batch_size = src_y.size(0)

            out = forward_branch_logits(model, mix_eeg, mix_eye)
            if branch_name == "eeg":
                branch_logits = out["eeg_logits"]
                loss = (
                    criterion(branch_logits[:source_batch_size], src_y)
                    + criterion(out["eeg_domain"], domain_y)
                    + branch_center_loss(model, out["eeg_feat"], branch_logits, mix_y, source_batch_size, lambda_param)
                )
            elif branch_name == "eye":
                branch_logits = out["eye_logits"]
                loss = (
                    criterion(branch_logits[:source_batch_size], src_y)
                    + criterion(out["eye_domain"], domain_y)
                    + branch_center_loss(model, out["eye_feat"], branch_logits, mix_y, source_batch_size, lambda_param)
                )
            else:
                branch_logits = out["fusion_logits"]
                loss = criterion(branch_logits[:source_batch_size], src_y) + out["align_loss"]

            optim.zero_grad()
            loss.backward()
            optim.step()

            correct += (src_y == branch_logits[:source_batch_size].argmax(-1)).sum().item()
            total += source_batch_size
            last_loss = loss.item()

        metrics = evaluate_branch_model(model, branch_name, target_loader, device)
        if metrics["acc"] >= best_metrics["acc"]:
            best_metrics = metrics
            save_checkpoint(model, args, dataset_name, session, test_id, stage)

        print(
            f"{branch_name} epoch: {epoch:3d}\tloss: {last_loss:.10f}\t"
            f"Train Acc: {correct / total:.2%}\t"
            f"Test Acc: {metrics['acc']:.2%}\t"
            f"Test macro-F1: {metrics['f1']:.2%}\t"
            f"Test AUC: {metrics['auc']:.2%}"
        )

    load_checkpoint(model, path, device)
    print_metrics(f"Best {branch_name} branch", best_metrics)
    return best_metrics


@torch.no_grad()
def evaluate_decision_model(model, target_loader, device):
    model.eval()
    preds, labels, logits = [], [], []

    for tgt_eeg, tgt_eye, tgt_y in target_loader:
        tgt_eeg = tgt_eeg.to(device)
        tgt_eye = tgt_eye.to(device)
        tgt_y = tgt_y.to(device)

        cls = decision_logits_from_branch_probs(model, tgt_eeg, tgt_eye)
        preds.append(cls.argmax(-1).detach().cpu().numpy())
        labels.append(tgt_y.detach().cpu().numpy())
        logits.append(cls.softmax(1).detach().cpu().numpy())

    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)
    logits = np.concatenate(logits, axis=0)
    metrics = {
        "acc": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="macro")),
    }
    try:
        metrics["auc"] = float(roc_auc_score(labels, logits, multi_class="ovr"))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


@torch.no_grad()
def evaluate_overall_model(model, target_loader, device):
    model.eval()
    preds, labels, logits = [], [], []

    for tgt_eeg, tgt_eye, tgt_y in target_loader:
        tgt_eeg = tgt_eeg.to(device)
        tgt_eye = tgt_eye.to(device)
        tgt_y = tgt_y.to(device)

        output = model(tgt_eeg, tgt_eye)
        preds.append(output["cls"].argmax(-1).detach().cpu().numpy())
        labels.append(tgt_y.detach().cpu().numpy())
        logits.append(output["cls"].softmax(1).detach().cpu().numpy())

    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)
    logits = np.concatenate(logits, axis=0)
    metrics = {
        "acc": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="macro")),
    }
    try:
        metrics["auc"] = float(roc_auc_score(labels, logits, multi_class="ovr"))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def train_overall_model(model, source_loader, target_loader, criterion, device, args, dataset_name, session, test_id):
    path = checkpoint_path(args, dataset_name, session, test_id, OVERALL_STAGE)
    if args.skip and path.exists():
        print(f"Skipping completed stage: {path}")
        load_checkpoint(model, path, device)
        metrics = evaluate_overall_model(model, target_loader, device)
        print_metrics("Skipped overall model metrics", metrics)
        return metrics

    for param in model.parameters():
        param.requires_grad_(True)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_metrics = {"acc": 0.0, "f1": 0.0, "auc": 0.0}

    print(f"Training overall model for subject {test_id}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        correct, total = 0, 0
        last_loss = None
        lambda_param = 1 - exp(-(epoch - 1) / args.epochs)

        for (src_eeg, src_eye, src_y), (tgt_eeg, tgt_eye, tgt_y) in zip(source_loader, itertools.cycle(target_loader)):
            src_eeg, src_eye, src_y = src_eeg.to(device), src_eye.to(device), src_y.to(device).long()
            tgt_eeg, tgt_eye, tgt_y = tgt_eeg.to(device), tgt_eye.to(device), tgt_y.to(device).long()

            mix_eeg = torch.cat([src_eeg, tgt_eeg], dim=0)
            mix_eye = torch.cat([src_eye, tgt_eye], dim=0)
            mix_y = torch.cat([src_y, tgt_y], dim=0)
            domain_y = torch.cat([torch.ones_like(src_y), torch.zeros_like(tgt_y)], dim=0)
            source_batch_size = src_y.size(0)

            output = model(
                mix_eeg,
                mix_eye,
                mix_y,
                source_batch_size,
                lambda_param,
            )

            cls_loss = criterion(output["cls"][:source_batch_size], src_y)
            eeg_domain_loss = criterion(output["eeg_domain"], domain_y)
            eye_domain_loss = criterion(output["eye_domain"], domain_y)
            eeg_loss = criterion(output["eeg_cls"][:source_batch_size], src_y)
            eye_loss = criterion(output["eye_cls"][:source_batch_size], src_y)
            fusion_loss = criterion(output["fusion_cls"][:source_batch_size], src_y)

            loss = (
                    cls_loss + eeg_domain_loss + eye_domain_loss
                    + output["center_loss"]
                    + eeg_loss + eye_loss + fusion_loss
            )

            optim.zero_grad()
            loss.backward()
            optim.step()

            correct += (src_y == output["cls"][:source_batch_size].argmax(-1)).sum().item()
            total += source_batch_size
            last_loss = loss.item()

        metrics = evaluate_overall_model(model, target_loader, device)
        if metrics["acc"] >= best_metrics["acc"]:
            best_metrics = metrics
            save_checkpoint(model, args, dataset_name, session, test_id, OVERALL_STAGE)

        print(
            f"overall epoch: {epoch:3d}\tloss: {last_loss:.10f}\t"
            f"Train Acc: {correct / total:.2%}\t"
            f"Test Acc: {metrics['acc']:.2%}\t"
            f"Test macro-F1: {metrics['f1']:.2%}\t"
            f"Test AUC: {metrics['auc']:.2%}"
        )

    load_checkpoint(model, path, device)
    print_metrics("Best overall model", best_metrics)
    return best_metrics


def print_metrics(prefix, metrics):
    print(
        f"{prefix}:\t"
        f"Test Acc: {metrics['acc']:.2%}\t"
        f"Test macro-F1: {metrics['f1']:.2%}\t"
        f"Test AUC: {metrics['auc']:.2%}"
    )


def result_stage_for_target(train_target):
    if train_target == "overall":
        return OVERALL_STAGE
    if train_target in BRANCH_NAMES:
        return f"{train_target}_branch"
    raise ValueError(f"Unsupported train target: {train_target}")


def train_decision_fusion(model, source_loader, target_loader, criterion, device, args, dataset_name, session, test_id):
    path = checkpoint_path(args, dataset_name, session, test_id, FINAL_STAGE)
    if args.skip and path.exists():
        print(f"Skipping completed stage: {path}")
        load_checkpoint(model, path, device)
        return evaluate_decision_model(model, target_loader, device)

    train_only(model, [model.classifier_fusion])
    optim = torch.optim.Adam(trainable_parameters(model), lr=args.lr)
    best_metrics = {"acc": 0.0, "f1": 0.0, "auc": 0.0}

    print(f"Training decision fusion and final classifier for subject {test_id}")
    for epoch in range(1, args.epochs + 1):
        model.eval()
        model.classifier_fusion.train()
        correct, total = 0, 0
        last_loss = None

        for (src_eeg, src_eye, src_y), (tgt_eeg, tgt_eye, tgt_y) in zip(source_loader, itertools.cycle(target_loader)):
            src_eeg, src_eye, src_y = src_eeg.to(device), src_eye.to(device), src_y.to(device).long()
            tgt_eeg, tgt_eye = tgt_eeg.to(device), tgt_eye.to(device)

            mix_eeg = torch.cat([src_eeg, tgt_eeg], dim=0)
            mix_eye = torch.cat([src_eye, tgt_eye], dim=0)
            source_batch_size = src_y.size(0)
            cls = decision_logits_from_branch_probs(model, mix_eeg, mix_eye)
            loss = criterion(cls[:source_batch_size], src_y)

            optim.zero_grad()
            loss.backward()
            optim.step()

            correct += (src_y == cls[:source_batch_size].argmax(-1)).sum().item()
            total += source_batch_size
            last_loss = loss.item()

        metrics = evaluate_decision_model(model, target_loader, device)
        if metrics["acc"] >= best_metrics["acc"]:
            best_metrics = metrics
            save_checkpoint(model, args, dataset_name, session, test_id, FINAL_STAGE)

        print(
            f"epoch: {epoch:3d}\tloss: {last_loss:.10f}\t"
            f"Train Acc: {correct / total:.2%}\t"
            f"Test Acc: {metrics['acc']:.2%}\t"
            f"Test macro-F1: {metrics['f1']:.2%}\t"
            f"Test AUC: {metrics['auc']:.2%}"
        )

    return best_metrics


def train_one_fold(dataset_name, session, test_id, args, device):
    set_seed(args.seed)
    print("loading data...")
    source_loader, target_loader = build_loaders(dataset_name, session, test_id, args)
    model = build_model(dataset_name, args, device)
    criterion = nn.CrossEntropyLoss()

    if args.train_target == "overall":
        return train_overall_model(
            model=model,
            source_loader=source_loader,
            target_loader=target_loader,
            criterion=criterion,
            device=device,
            args=args,
            dataset_name=dataset_name,
            session=session,
            test_id=test_id,
        )

    if args.train_target in BRANCH_NAMES:
        return train_decision_branch(
            model=model,
            branch_name=args.train_target,
            source_loader=source_loader,
            target_loader=target_loader,
            criterion=criterion,
            device=device,
            args=args,
            dataset_name=dataset_name,
            session=session,
            test_id=test_id,
        )

    raise ValueError(f"Unsupported train target: {args.train_target}")


def train_dataset(dataset_name, sessions, args, device):
    print(f"\n\ndataset: {dataset_name}, device: {device}")
    all_acc, all_f1, all_auc = [], [], []
    stage = result_stage_for_target(args.train_target)
    records = []

    for session in sessions:
        print(f"Training Session {session}")
        session_acc, session_f1, session_auc = [], [], []

        for test_id in get_valid_subjects(dataset_name, args.subject_limit):
            print(f"Test using subject {test_id}")
            metrics = train_one_fold(dataset_name, session, test_id, args, device)
            records.append(
                {
                    "dataset": dataset_name,
                    "stage": stage,
                    "session": session,
                    "subject": test_id,
                    "acc": metrics["acc"],
                    "f1": metrics["f1"],
                    "auc": metrics["auc"],
                }
            )
            session_acc.append(metrics["acc"])
            session_f1.append(metrics["f1"])
            session_auc.append(metrics["auc"])

        all_acc.append(session_acc)
        all_f1.append(session_f1)
        all_auc.append(session_auc)

    all_acc = torch.tensor(all_acc)
    all_f1 = torch.tensor(all_f1)
    all_auc = torch.tensor(all_auc)
    print(all_acc)
    print("mean:\t", all_acc.mean(1))
    print("std:\t", all_acc.std(1))
    print("all mean: ", all_acc.mean())
    print("all std:", all_acc.std())
    save_dataset_metrics(args, dataset_name, stage, records)
    print(f"Saved dataset metrics to: {dataset_metrics_json_path(args, dataset_name, stage)}")
    print("\n")
    return all_acc, all_f1, all_auc


def main():
    args = parse_args()
    torch.set_printoptions(linewidth=1000)
    ensure_dir(args.results_dir)
    device = get_device(args)
    datasets = parse_datasets(args.datasets)
    sessions = parse_sessions(args.sessions)

    results = {}
    for dataset_name in datasets:
        results[dataset_name] = train_dataset(dataset_name, sessions, args, device)

    print("\nFinal summary")
    for dataset_name, (acc, f1, auc) in results.items():
        print(
            f"{dataset_name:<7}:\tacc: {acc.mean():.2%} {acc.std():.2%}\t"
            f"f1: {f1.mean():.2%} {f1.std():.2%}\t"
            f"auc: {auc.mean():.2%} {auc.std():.2%}"
        )


if __name__ == "__main__":
    main()
