from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from utils.datasets import EmotionDataset


# --------------------------------------------------------------------------- #
# Canonical results directory. EVERY method writes its outputs under
#   <RESULT_ROOT>/output/<method>/
# where <method> is derived from the running script's filename (e.g. ciml.py ->
# "ciml"). This is independent of the working directory and of any launcher
# script, so running a method by clicking "Run" in PyCharm writes straight into
# this directory. Override with the RESULT_ROOT environment variable if needed.
# --------------------------------------------------------------------------- #
RESULT_ROOT = os.environ.get("RESULT_ROOT", "/data/normal_data/hzh/multimodal-emotion")


DATASET_CONFIGS = {
    "seed": {
        "subjects": [1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14],
        "sessions": [1, 2, 3], "num_classes": 3, "eye_dim": 33,
    },
    "seed_iv": {
        "subjects": list(range(1, 16)),
        "sessions": [1, 2, 3], "num_classes": 4, "eye_dim": 31,
    },
    "seed_v": {
        "subjects": list(range(1, 17)),
        "sessions": [1, 2, 3], "num_classes": 5, "eye_dim": 33,
    },
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_experiment_args(parser: argparse.ArgumentParser, default_output: str | None = None):
    parser.add_argument("--dataset", choices=[*DATASET_CONFIGS, "all"], default="all")
    parser.add_argument("--session", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--val-subject", type=int, default=None)
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    # Default output: <RESULT_ROOT>/output/<method-name>, where <method-name> is the
    # running script's filename stem (e.g. ciml.py -> "ciml"). This makes the output
    # location robust to the working directory and to how the script is launched.
    if default_output is None:
        default_output = os.path.join(RESULT_ROOT, "output", Path(sys.argv[0]).stem)
    parser.add_argument("--output", default=default_output)
    # Resume mode: skip subjects whose result is already recorded in the
    # per-dataset CSV. Useful for continuing an interrupted full LOSO sweep.
    parser.add_argument(
        "--skip",
        action="store_true",
        # default=True,
        help="Skip subjects that already have a result in <output>/<dataset>_results.csv (resume mode).",
    )
    return parser


def make_datasets(dataset_name: str, session: int):
    subjects = DATASET_CONFIGS[dataset_name]["subjects"]
    return {
        subject: EmotionDataset(subject, session, dataset_name=dataset_name)
        for subject in subjects
    }


def concat_subjects(datasets, subjects):
    values = [datasets[s] for s in subjects]
    if not values:
        raise ValueError("At least one source subject is required")
    return values[0] if len(values) == 1 else ConcatDataset(values)


def make_loader(dataset, batch_size, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


class DeviceSplit:
    """One split held as contiguous device tensors; a batch is one ``index_select``.

    Everything the method used to get from ``DataLoader`` + ``default_collate`` +
    ``.to(device)`` is preserved: the same rows for a given index list, the same
    dtype (float32 for the two inputs, int64 for the labels), the same shape and
    the same memory layout. What disappears is the per-batch host->device copy,
    which on this machine accounted for most of the step time.

    Batch order is untouched: ``device_loader`` still builds a real
    ``DataLoader``, so the sampler (and the global RNG it draws from) behaves
    exactly as before -- only the collate step changes. A rerun of an existing
    configuration therefore reproduces the same batches in the same order.

    ``models/main.py`` keeps its own copy of this class on purpose: that file is
    pinned to the reference numerical path, so it must not depend on edits here.
    """

    def __init__(self, eeg, eye, labels):
        self.eeg, self.eye, self.labels = eeg, eye, labels
        self.n = int(labels.shape[0])

    @staticmethod
    def _stack(datasets, subjects, attribute, dtype, device):
        parts = [np.ascontiguousarray(np.asarray(getattr(datasets[s], attribute), dtype=dtype))
                 for s in subjects]
        return torch.from_numpy(np.concatenate(parts, axis=0)).to(device)

    @classmethod
    def from_datasets(cls, datasets, subjects, device):
        subjects = list(subjects)
        if not subjects:
            raise ValueError("At least one subject is required")
        # The three row-aligned arrays of one subject must have the same length,
        # otherwise concatenating them separately would shift every later
        # subject's rows against each other. The old row-wise ``__getitem__``
        # could not hit this; fail loudly instead of training on misaligned data.
        for s in subjects:
            counts = {attribute: len(getattr(datasets[s], attribute))
                      for attribute in ("eeg_datas", "eye_datas", "labels")}
            if len(set(counts.values())) != 1:
                raise ValueError(f"subject {s}: row counts disagree: {counts}")
        return cls(cls._stack(datasets, subjects, "eeg_datas", np.float32, device),
                   cls._stack(datasets, subjects, "eye_datas", np.float32, device),
                   cls._stack(datasets, subjects, "labels", np.int64, device))

    @classmethod
    def from_dataset(cls, dataset, device):
        return cls.from_datasets({0: dataset}, [0], device)

    def batch(self, indices):
        index = torch.as_tensor(indices, dtype=torch.long, device=self.labels.device)
        return (self.eeg.index_select(0, index),
                self.eye.index_select(0, index),
                self.labels.index_select(0, index))


class _IndexDataset(Dataset):
    """Index-only view: the rows themselves already live on the device."""

    def __init__(self, size: int):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return int(index)


def device_loader(store: DeviceSplit, batch_size, shuffle=False, drop_last=False):
    """``make_loader`` over a :class:`DeviceSplit`: batches arrive on the device."""
    return DataLoader(_IndexDataset(store.n), batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, collate_fn=store.batch)


def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch


def to_device(batch, device):
    return tuple(item.to(device) for item in batch)


def metrics_from_probabilities(labels, probabilities, num_classes):
    predictions = probabilities.argmax(axis=1)
    result = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }
    try:
        binary = label_binarize(labels, classes=np.arange(num_classes))
        if num_classes == 2:
            result["auc"] = float(roc_auc_score(binary, probabilities[:, 1]))
        else:
            result["auc"] = float(
                roc_auc_score(binary, probabilities, average="macro", multi_class="ovr")
            )
    except ValueError:
        result["auc"] = float("nan")
    return result


def print_epoch_metrics(script_name, dataset_name, session, subject, epoch, metrics, suffix=""):
    def format_metric(value):
        return "nan" if value != value else f"{value:.2%}"

    print(
        f"[{script_name}] dataset={dataset_name} session={session} "
        f"subject={subject:02d} epoch={epoch:02d} "
        f"ACC={format_metric(metrics['accuracy'])} "
        f"macro-F1={format_metric(metrics['macro_f1'])} "
        f"AUC={format_metric(metrics['auc'])}{suffix}",
        flush=True,
    )


@torch.no_grad()
def evaluate(model, loader, device, num_classes, output_key="logits"):
    model.eval()
    probabilities, labels = [], []
    for eeg, eye, target in loader:
        output = model(eeg.to(device), eye.to(device))
        logits = output[output_key] if isinstance(output, dict) else output
        probabilities.append(torch.softmax(logits, dim=-1).cpu())
        # ``target`` is already on the device when the loader comes from a
        # DeviceSplit, and ``.cpu()`` is a no-op for the plain DataLoader path.
        labels.append(target.cpu())
    probs = torch.cat(probabilities).numpy()
    y = torch.cat(labels).numpy()
    return metrics_from_probabilities(y, probs, num_classes)


def save_result(output_dir: Path, dataset_name: str, result: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{dataset_name}_results.csv"
    fields = ["dataset", "session", "subject", "accuracy", "macro_f1", "auc"]
    rows = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    key = (dataset_name, str(result["session"]), str(result["subject"]))
    rows = [r for r in rows if (r.get("dataset"), r.get("session"), r.get("subject")) != key]
    rows.append({field: result.get(field, "") for field in fields})
    rows.sort(key=lambda r: (int(r["session"]), int(r["subject"])))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    average_path = output_dir / "dataset_average_results.csv"
    valid = lambda name: [float(r[name]) for r in rows if r.get(name) not in ("", "nan", None)]
    average_rows = []
    if average_path.exists():
        with average_path.open("r", newline="", encoding="utf-8") as stream:
            average_rows = list(csv.DictReader(stream))
    average_rows = [r for r in average_rows if r.get("dataset") != dataset_name]
    average_rows.append({
        "dataset": dataset_name,
        "num_results": len(rows),
        "mean_accuracy": float(np.mean(valid("accuracy"))) if valid("accuracy") else float("nan"),
        "mean_macro_f1": float(np.mean(valid("macro_f1"))) if valid("macro_f1") else float("nan"),
        "mean_auc": float(np.mean(valid("auc"))) if valid("auc") else float("nan"),
    })
    with average_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["dataset", "num_results", "mean_accuracy", "mean_macro_f1", "mean_auc"]
        )
        writer.writeheader()
        writer.writerows(sorted(average_rows, key=lambda r: r["dataset"]))
    _register_result(dataset_name, result)


# --------------------------------------------------------------------------- #
# Per-dataset result accumulator + batched xlsx export.
#
# Every method's ``run_one`` calls :func:`save_result`, which records each
# subject's result into a module-level accumulator keyed by dataset. After all
# subjects of a run finish, :func:`run_experiments` writes ONE per-dataset xlsx
# (e.g. ``output/ciml_mi_da/seed_results.xlsx``) from the accumulated arrays,
# instead of rewriting an xlsx per subject. When openpyxl is unavailable a
# dependency-free stdlib writer is used so a valid .xlsx is always produced.
# --------------------------------------------------------------------------- #
_RESULT_ACCUMULATOR: dict[str, dict[tuple, dict]] = {}


def _register_result(dataset_name: str, result: dict):
    """Record a single subject result into the per-dataset accumulator."""
    try:
        key = (int(result["session"]), int(result["subject"]))
    except (KeyError, TypeError, ValueError):
        return
    _RESULT_ACCUMULATOR.setdefault(dataset_name, {})[key] = result


def _float_or_nan(value):
    return float(value) if value not in ("", "nan", None) else float("nan")


def _coerce_number(value):
    """Coerce a cell value to a native Python int/float, or return the original
    (string/None) when it is non-numeric / missing.

    - numpy scalars (np.float32/64, np.int*) are converted to native types so the
      xlsx writer stores a real *number*, not text.
    - NaN and missing values become None -> written as a blank cell (never the
      literal text "nan").
    - This guarantees the .xlsx keeps metrics as genuine numeric cells (period
      decimal, no thousands-separator commas), not text that only *looks* like a
      CSV row. Excel in a comma-decimal locale then only affects DISPLAY, not the
      stored value.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        if value in ("nan", "NaN", "None"):
            return None
        try:
            value = float(value)
        except ValueError:
            return value  # non-numeric text -> keep as-is
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return None if f != f else f  # f != f detects NaN -> blank


def _load_existing_results(output_dir: Path, dataset_name: str):
    """Pre-populate the accumulator from an existing per-dataset CSV so the
    final xlsx also contains subjects trained in a previous run / partial sweep."""
    path = output_dir / f"{dataset_name}_results.csv"
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                _register_result(dataset_name, {
                    "dataset": row.get("dataset", dataset_name),
                    "session": int(row["session"]),
                    "subject": int(row["subject"]),
                    "accuracy": _float_or_nan(row.get("accuracy")),
                    "macro_f1": _float_or_nan(row.get("macro_f1")),
                    "auc": _float_or_nan(row.get("auc")),
                })
            except (KeyError, ValueError):
                continue


def _read_finished(output_dir: Path, dataset_name: str):
    """Return the set of (session, subject) pairs already present in the
    per-dataset CSV (used by ``--skip`` to resume interrupted runs)."""
    finished = set()
    path = output_dir / f"{dataset_name}_results.csv"
    if not path.exists():
        return finished
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                finished.add((int(row["session"]), int(row["subject"])))
            except (KeyError, ValueError):
                continue
    return finished


def _write_xlsx(output_dir: Path, dataset_name: str, rows: list):
    """Write ``<output_dir>/<dataset>_results.xlsx`` from the collected rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{dataset_name}_results.xlsx"
    try:
        _write_xlsx_openpyxl(path, dataset_name, rows)
    except ImportError:
        _write_xlsx_stdlib(path, dataset_name, rows)


# Column order is shared by both xlsx writers; widths chosen so metric values
# (up to ~6 decimals) are always visible and never collapse to "####" in WPS/Excel.
_XLSX_HEADERS = ["dataset", "session", "subject", "accuracy", "macro_f1", "auc"]
_XLSX_NUMERIC = {"session", "subject", "accuracy", "macro_f1", "auc"}
_XLSX_WIDTHS = [12, 9, 9, 12, 12, 12]
_XLSX_PRECISION = 6  # decimals to keep for metric columns


def _round_num(value):
    """Coerce to a native int/float, rounding floats to _XLSX_PRECISION.

    Returns None for non-numeric / missing values so the cell is written blank."""
    num = _coerce_number(value)
    if not isinstance(num, (int, float)):
        return None
    if isinstance(num, float):
        if num != num:  # NaN
            return None
        return round(num, _XLSX_PRECISION)
    return num


def _write_xlsx_openpyxl(path: Path, dataset_name: str, rows: list):
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = dataset_name[:31]
    ws.append(_XLSX_HEADERS)
    for r in rows:
        row = []
        for h in _XLSX_HEADERS:
            if h in _XLSX_NUMERIC:
                row.append(_round_num(r.get(h, "")))   # genuine number or blank
            else:
                v = r.get(h, "")
                row.append("" if v is None else str(v))
        ws.append(row)

    def _mean(col):
        vals = [_round_num(r.get(col)) for r in rows]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(float(np.mean(vals)), _XLSX_PRECISION) if vals else None

    ws.append(["MEAN", None, None, _mean("accuracy"), _mean("macro_f1"), _mean("auc")])
    # Explicit column widths: prevents the "####" (column-too-narrow) artifact.
    for i, w in enumerate(_XLSX_WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    wb.save(path)


def _write_xlsx_stdlib(path: Path, dataset_name: str, rows: list):
    """Dependency-free .xlsx writer (single sheet). Produces a complete,
    standards-compliant OOXML package so strict readers (WPS/Excel) parse it as a
    real spreadsheet rather than falling back to a text/CSV import (which would
    surface comma delimiters). Numeric cells use period decimals and explicit
    column widths so values are never rendered as "####"."""
    import zipfile
    from xml.sax.saxutils import escape

    def _cell(row_idx: int, col_idx: int, value):
        col = chr(ord("A") + col_idx)
        ref = f"{col}{row_idx}"
        num = _round_num(value)
        if isinstance(num, (int, float)):
            text = f"{num:.{_XLSX_PRECISION}f}" if isinstance(num, float) else f"{num}"
            return f'<c r="{ref}"><v>{text}</v></c>'
        s = "" if num is None else str(num)
        return (f'<c r="{ref}" t="inlineStr">'
                f'<is><t xml:space="preserve">{escape(s)}</t></is></c>')

    def _mean(col):
        vals = [_round_num(r.get(col)) for r in rows]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(float(np.mean(vals)), _XLSX_PRECISION) if vals else None

    mean_vals = [_mean(h) for h in ("accuracy", "macro_f1", "auc")]
    matrix = [_XLSX_HEADERS] + \
             [[r.get(h, "") for h in _XLSX_HEADERS] for r in rows] + \
             [["MEAN", "", "", *mean_vals]]
    row_xml = []
    for ridx, row in enumerate(matrix, start=1):
        cells = "".join(_cell(ridx, cidx, val) for cidx, val in enumerate(row))
        row_xml.append(f'<row r="{ridx}">{cells}</row>')
    cols_xml = "<cols>" + "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(_XLSX_WIDTHS)
    ) + "</cols>"
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'{cols_xml}'
        f'<sheetData>{"".join(row_xml)}</sheetData></worksheet>'
    )
    name = escape(dataset_name[:31])
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{name}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("xl/workbook.xml", workbook_xml)
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _flush_xlsx(output_dir: Path):
    """Write one xlsx per dataset that accumulated results during this run."""
    for dataset_name, rows_map in _RESULT_ACCUMULATOR.items():
        rows = sorted(rows_map.values(), key=lambda r: (int(r["session"]), int(r["subject"])))
        _write_xlsx(output_dir, dataset_name, rows)


def save_checkpoint(path: Path, model, metrics, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "metrics": metrics, "args": vars(args)}, path)
    path.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_experiments(args, run_one):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = list(DATASET_CONFIGS) if args.run_all or args.dataset == "all" else [args.dataset]
    output_dir = Path(args.output)
    # Reset the per-dataset accumulator and pre-load any already-recorded results
    # so the final xlsx reflects every subject (including ones trained in a
    # previous run, which matters in --skip / resume mode).
    _RESULT_ACCUMULATOR.clear()
    for dataset_name in names:
        _load_existing_results(output_dir, dataset_name)
    for dataset_name in names:
        cfg = DATASET_CONFIGS[dataset_name]
        sessions = cfg["sessions"] if args.run_all or args.dataset == "all" else [args.session]
        subjects = cfg["subjects"] if args.run_all or args.val_subject is None else [args.val_subject]
        finished = _read_finished(output_dir, dataset_name) if args.skip else set()
        for session in sessions:
            for subject in subjects:
                if (session, subject) in finished:
                    print(
                        f"[skip] dataset={dataset_name} session={session} "
                        f"subject={subject:02d} already trained, skipping",
                        flush=True,
                    )
                    continue
                run_one(args, dataset_name, session, subject, device)
    # Write one xlsx per dataset from the accumulated arrays
    # (e.g. <output>/seed_results.xlsx, <output>/seed_iv_results.xlsx, ...).
    _flush_xlsx(output_dir)
