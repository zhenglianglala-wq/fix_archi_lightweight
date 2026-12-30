"""Train Q1 with whole-building integer translations and a matched no-move ablation."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for directory in ("light_v3_fixed", "shared_eval", "light_correction"):
    sys.path.insert(0, str(ROOT / directory))
sys.path.insert(0, str(ROOT))

from atomic_move import move_batch
from train_v3_fixed import (
    LightV3FixedNet,
    _build_native_1024_512_loaders,
    _make_warmup_cosine_scheduler,
    compute_v3_fixed_loss,
)
from train_lite import (
    ImageMaskRoofEpisodes, _build_bonai_val_loader, _make_loader,
    atomic_checkpoint, configure_runtime, corrupt_severe_fn,
    materialize_batch, prepare_partition, write_json,
)
from visual_audit_zh import export_visual_audit_zh, stream_calibrate_3action, stream_eval_rules

SIDES = {"bonai": 1024, "whu": 512, "inria": 1024}
FIXED_RULE = {"add_blank_th": 0.80, "add_edge_th": 0.55, "erase_th": 0.40}
IDENTITY_RULE = {"add_blank_th": 2.0, "add_edge_th": 2.0, "erase_th": 0.0}


class AtomicShiftCorrector(LightV3FixedNet):
    def __init__(self, **kwargs):
        super().__init__(variant="q1_raft_corr", **kwargs)
        self.moves_enabled = True
        self.alignment_policy = self._move

    def _move(self, prior, flow, gate, evidence, original_hw):
        return move_batch(prior, flow, gate, evidence, original_hw) if self.moves_enabled else prior

    def forward_full(self, rgb, prior, run_r2=True, rgb_only_stage=False):
        output = super().forward_full(rgb, prior, run_r2, rgb_only_stage)
        if not self.training and not rgb_only_stage:
            aligned = output["working_prior"] >= 0.5
            committed = (prior >= 0.5) != aligned
            # Apply the same committed edits in scoring and in the visual audit.
            for key in ("r1_logits", "final_logits"):
                logits = output[key]
                output[key] = torch.where(committed, (2 * aligned.to(logits.dtype) - 1) * 32, logits)
        return output


def assert_size(batch, side, split):
    for key in ("rgb", "initial", "reference", "valid"):
        if tuple(batch[key].shape[-2:]) != (side, side):
            raise ValueError(f"{split}: {key} is {batch[key].shape}, expected native {side}x{side}")


def train_batch(model, batch, device, amp):
    rgb, prior, ref, valid, shift, active, weight = [
        batch[key].to(device, non_blocking=True) for key in
        ("rgb", "initial", "reference", "valid", "shift_target_s4", "shift_active_s4", "shift_weight_s4")
    ]
    with amp:
        output = model.forward_full(rgb, prior)
    # The discrete move anchors the residual head. The continuous field retains its training gradients.
    output["raft_out"]["aligned_prior"] = output["raft_out"]["dense_aligned_prior"]
    return compute_v3_fixed_loss(output, prior, ref, valid, shift, active, weight)


def ext_loader(manifest, name, split):
    ds = ImageMaskRoofEpisodes(
        items=manifest[f"{name}_{split}"], corrupt_severe_fn=corrupt_severe_fn,
        seed=20261202 + {"whu": 301, "inria": 401}[name], training=False, severity="mild85",
    )
    return _make_loader(ds, 1 if SIDES[name] == 1024 else 2, 0, False)


def subset_loader(loader, image_limit, side):
    ds = loader.dataset
    image_ids = np.linspace(0, len(ds) // 5 - 1, min(image_limit, len(ds) // 5), dtype=int)
    selected = torch.utils.data.Subset(ds, [int(index) * 5 + mode for index in image_ids for mode in range(5)])
    return _make_loader(selected, 1 if side == 1024 else 2, 0, False)


def scores(model, loaders, device):
    return {
        name: stream_eval_rules(model, loader, device, {"fixed": (FIXED_RULE, "working_prior")})["fixed"]
        for name, loader in loaders.items()
    }


def macro(rows, field):
    return sum(row[field] for row in rows.values()) / len(rows)


def main():
    parser = argparse.ArgumentParser()
    for name in ("work-root", "cache", "manifest", "pretrained", "vendor"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cpu-preflight", action="store_true")
    parser.add_argument("--gpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.min_epochs < 10 or args.patience != 5:
        parser.error("Require a minimum of 10 epochs and patience 5")
    root = configure_runtime(args.work_root)
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = json.loads(manifest_bytes)
    settings = dict(
        patch_size=1024, batch_per_gpu=1, validation_crops_per_image=1,
        seed=20261202, validation_seed=20261202 + 777, calibration_fraction=0.5,
        calibration_seed=20261104, release_current_below=0.5, release_candidate_threshold=0.85,
    )
    excluded = ["L18_107040_219552"]
    _, partition = prepare_partition(args.cache, settings, verify=False)
    calib = {"bonai": _build_bonai_val_loader(args.cache, settings, partition["calibration_groups"], excluded, "mild85")}
    audit = {"bonai": _build_bonai_val_loader(args.cache, settings, partition["audit_groups"], excluded, "mild85")}
    for name in ("whu", "inria"):
        calib[name] = ext_loader(manifest, name, "calib")
        audit[name] = ext_loader(manifest, name, "val")
    for name, side in SIDES.items():
        assert_size(next(iter(calib[name])), side, f"{name}/calib")
        assert_size(next(iter(audit[name])), side, f"{name}/audit")

    def training_loaders(epoch, workers):
        loaders = _build_native_1024_512_loaders(
            args.cache, manifest, excluded, epoch, None, False, 1, 4, workers, False,
        )
        result = {tag.split("_")[0]: loader for tag, loader in loaders}
        if set(result) != set(SIDES):
            raise ValueError("All three training datasets are required")
        return result

    if args.cpu_preflight:
        shapes = {}
        for name, loader in training_loaders(0, 0).items():
            batch = materialize_batch(next(iter(loader)))
            assert_size(batch, SIDES[name], f"{name}/train")
            shapes[name] = {"batch": list(batch["rgb"].shape), "calib_episodes": len(calib[name].dataset), "audit_episodes": len(audit[name].dataset)}
        write_json(root / "data_preflight.json", shapes)
        print(json.dumps(shapes), flush=True)
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A single assigned CUDA device is required")
    device = torch.device("cuda:0")
    torch.manual_seed(20261202)
    np.random.seed(20261202)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    model = AtomicShiftCorrector(pretrained_file=args.pretrained, vendor_dir=args.vendor).to(device)
    parameters = model.count_infer_params()
    if parameters >= 20_000_000:
        raise ValueError(f"Parameter budget exceeded: {parameters}")
    print(f"parameters={parameters}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)
    if args.gpu_smoke:
        result = {}
        model.train()
        for name, loader in training_loaders(0, 0).items():
            batch = materialize_batch(next(iter(loader)), pin_memory=True)
            assert_size(batch, SIDES[name], f"{name}/train")
            loss = train_batch(model, batch, device, amp)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss in {name}")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            result[name] = float(loss.detach())
        quick_eval = {name: subset_loader(loader, 1, SIDES[name]) for name, loader in calib.items()}
        write_json(root / "gpu_smoke.json", {"parameters": parameters, "loss": result, "native_calibration": scores(model, quick_eval, device)})
        return

    config = {
        "parameters": parameters, "native_sizes": SIDES, "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "min_epochs": args.min_epochs, "patience": args.patience, "input_mode": "mild85",
        "clean_min_calibration": 0.986, "clean_min_audit": 0.98, "move_gate": 0.50,
        "move_evidence_margin": 0.08, "starting_weights": args.pretrained, "teacher": None,
    }
    write_json(root / "config_used.json", config)
    write_json(root / "partition.json", partition)
    quick_eval = {name: subset_loader(loader, 12, SIDES[name]) for name, loader in calib.items()}
    estimated_steps = (2412 + 1600 + 800) // 16
    scheduler = _make_warmup_cosine_scheduler(optimizer, estimated_steps, 35 * estimated_steps, 0.05)
    best_score, best_epoch, stale, start = -float("inf"), 0, 0, 1
    last_path, best_path = root / "last.pt", root / "best.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Saved checkpoint protocol differs from this invocation")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_score, best_epoch, stale, start = state["best_score"], state["best_epoch"], state["stale"], state["epoch"] + 1
    for epoch in count(start):
        if epoch > args.min_epochs and stale >= args.patience:
            break
        torch.manual_seed(20261202 + epoch)
        loaders = training_loaders(epoch - 1, 2)
        schedule = [name for name, loader in loaders.items() for _ in range(len(loader))]
        random.Random(20261202 + epoch).shuffle(schedule)
        batches = {name: iter(loader) for name, loader in loaders.items()}
        model.train()
        loss_total = microbatch_count = accumulated = 0
        for index, name in enumerate(schedule, start=1):
            batch = materialize_batch(next(batches[name]), pin_memory=True)
            assert_size(batch, SIDES[name], name)
            loss = train_batch(model, batch, device, amp)
            batch_size = batch["rgb"].size(0)
            (loss * (batch_size / 16)).backward()
            loss_total += float(loss.detach())
            microbatch_count += 1
            accumulated += batch_size
            if accumulated >= 16 or index == len(schedule):
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(16 / accumulated)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
        val = scores(model, quick_eval, device)
        worst_clean = min(row["clean_iou"] for row in val.values())
        corrected = macro(val, "final_corrupted_macro_iou")
        score = corrected - 2.0 * max(0.0, 0.986 - worst_clean)
        if score > best_score + 0.0001:
            best_score, best_epoch, stale = score, epoch, 0
            atomic_checkpoint(best_path, {"model": model.state_dict(), "epoch": epoch})
        else:
            stale += 1
        history = dict(
            epoch=epoch, loss=loss_total / microbatch_count, corrected=corrected,
            min_clean=worst_clean, score=score, stale=stale,
            per_dataset={name: {k: row[k] for k in ("clean_iou", "final_corrupted_macro_iou")} for name, row in val.items()},
        )
        with (root / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(history) + "\n")
        atomic_checkpoint(last_path, dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            config=config, best_score=best_score, best_epoch=best_epoch, epoch=epoch, stale=stale,
        ))
        print(json.dumps(history), flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model"])
    reports = {}
    for name, loader in audit.items():
        rule, passes = stream_calibrate_3action(model, calib[name], device, clean_min=0.986)
        specs = {
            "fixed_rule": (FIXED_RULE, "working_prior"),
            "only_atomic_shift": (IDENTITY_RULE, "working_prior"),
            "calibrated": (rule, "working_prior"),
        }
        reports[name] = dict(
            calibration_passed=passes, rule=rule,
            calibration=stream_eval_rules(model, calib[name], device, {"selected": specs["calibrated"]})["selected"],
            audit=stream_eval_rules(model, loader, device, specs),
        )
        model.moves_enabled = False
        reports[name]["audit"]["same_weights_no_shift"] = stream_eval_rules(
            model, loader, device, {"fixed": specs["fixed_rule"]},
        )["fixed"]
        model.moves_enabled = True
    selected = {name: row["audit"]["calibrated"] for name, row in reports.items()}
    final = {
        "config": config, "best_epoch": best_epoch, "datasets": reports,
        "initial_iou_macro": macro(selected, "initial_corrupted_macro_iou"),
        "corrected_iou_macro": macro(selected, "final_corrupted_macro_iou"),
        "passed_clean_gate": all(row["calibration_passed"] and row["audit"]["calibrated"]["clean_iou"] >= 0.98 for row in reports.values()),
    }
    write_json(root / "final_report.json", final)
    for name, loader in audit.items():
        export_visual_audit_zh(
            model=model, dataset_specs=[(name, loader, True)], rule=reports[name]["rule"],
            out_dir=root / "predictions" / name, device=device, run_name=root.name,
            anchor="working_prior", worst_per_mode=2, mid_per_mode=0, best_per_mode=1,
        )
    print(json.dumps({key: final[key] for key in ("best_epoch", "initial_iou_macro", "corrected_iou_macro", "passed_clean_gate")}), flush=True)


if __name__ == "__main__":
    main()
