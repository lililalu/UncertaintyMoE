"""Run one utterance through the stage-3 MoE model and export route diagnostics.

Example:
    python analyze_single_utterance.py \
        --checkpoint a_train_log/stage3/version_2 \
        --dataset LA19 \
        --filename LA_E_5849185.flac \
        --output-dir analysis_outputs_LA_E_5849185

The two route scores are diagnostic scores from the same AASIST classifier.
Each route is assembled frame by frame from the raw output of the expert ranked
first/second by the original Top-k gate; it is not one fixed expert for the
whole utterance.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

from models.moe_research.MoLE import SparseDispatcher
from utils.loadData.asvspoof_data_DA import pad


DEFAULT_DATA_ROOTS = {
    "LA19": Path("/mnt/d/datasets/ASVspoof2019/LA/ASVspoof2019_LA_eval"),
    "LA21": Path("/mnt/d/datasets/ASVspoof2021_LA_eval"),
    "DF21": Path("/mnt/d/datasets/ASVspoof2021_DF_eval"),
    "ITW": Path("/mnt/d/datasets/release_in_the_wild/wav"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export frame-level gates, uncertainty, and two unfused expert-route scores."
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint file or run directory.")
    parser.add_argument("--filename", required=True, help="Utterance ID, filename, or audio path.")
    parser.add_argument(
        "--dataset",
        choices=tuple(DEFAULT_DATA_ROOTS),
        default="ITW",
        help="Dataset used to resolve --filename when it is not an existing path.",
    )
    parser.add_argument("--data-root", default="", help="Override the dataset audio root.")
    parser.add_argument("--output-dir", default="analysis_outputs")
    parser.add_argument("--label", default="", help="Optional ground-truth label for the CSV.")
    parser.add_argument("--device", default="cuda", help="For example: cuda, cuda:0, or cpu.")
    parser.add_argument(
        "--module-model",
        default="",
        help="Override the model module stored in hparams.yaml.",
    )
    return parser.parse_args()


def resolve_checkpoint(value: str) -> tuple[Path, Path]:
    path = Path(value)
    if path.is_file():
        ckpt = path
        run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        return ckpt, run_dir

    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    checkpoint_dir = path / "checkpoints" if (path / "checkpoints").is_dir() else path
    candidates = sorted(
        checkpoint_dir.glob("*.ckpt"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No .ckpt file found under: {checkpoint_dir}")
    return candidates[0], path


def load_hparams(run_dir: Path, checkpoint: dict) -> dict:
    hparams_path = run_dir / "hparams.yaml"
    if hparams_path.is_file():
        with hparams_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    return dict(checkpoint.get("hyper_parameters", {}).get("args", {}) or {})


def resolve_audio(filename: str, dataset: str, data_root: str) -> Path:
    direct = Path(filename)
    if direct.is_file():
        return direct

    root = Path(data_root) if data_root else DEFAULT_DATA_ROOTS[dataset]
    supplied = Path(filename)
    names = [supplied.name]
    if not supplied.suffix:
        names.extend([f"{supplied.name}.flac", f"{supplied.name}.wav"])

    search_roots = [root]
    if dataset != "ITW":
        search_roots.append(root / "flac")

    for search_root in search_roots:
        for name in names:
            candidate = search_root / name
            if candidate.is_file():
                return candidate

    tried = ", ".join(str(root_item / name) for root_item in search_roots for name in names)
    raise FileNotFoundError(f"Could not resolve '{filename}'. Tried: {tried}")


def load_model(ckpt_path: Path, hparams: dict, module_override: str, device: torch.device):
    config = dict(hparams)
    config["stage"] = 3
    config.setdefault("moe_topk", 2)
    config.setdefault("moe_experts", 4)
    config.setdefault("moe_exp_hid", 128)
    config.setdefault("beta", 0.15)
    config.setdefault("truncate", 64600)

    module_name = module_override or config.get(
        "module_model", "models.moe_research.w2v2_moe_fz24_aasist_stage"
    )
    args = SimpleNamespace(**config)
    model = importlib.import_module(module_name).Model(args)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = {}
    for key, value in checkpoint["state_dict"].items():
        if key.startswith("model."):
            state_dict[key[len("model.") :]] = value

    incompatible = model.load_state_dict(state_dict, strict=False)
    unexpected = [key for key in incompatible.unexpected_keys if not key.startswith("evidential_loss")]
    if incompatible.missing_keys or unexpected:
        print(f"Warning: missing model keys: {incompatible.missing_keys}")
        print(f"Warning: unexpected model keys: {unexpected}")

    model.configure_stage(3)
    model.to(device)
    model.eval()
    return model, args


def assemble_unfused_routes(
    dispatcher: SparseDispatcher,
    expert_outputs_all: list[list[torch.Tensor]],
    top_k_indices: torch.Tensor,
) -> torch.Tensor:
    """Return raw expert outputs in gate-rank order: [tokens, top_k, feature]."""
    stitched = torch.cat(
        [torch.cat(layer_outputs, dim=0) for layer_outputs in expert_outputs_all],
        dim=0,
    )
    token_indices = dispatcher._batch_index
    expert_indices = dispatcher._expert_index.squeeze(1)
    num_tokens, top_k = top_k_indices.shape

    routes = stitched.new_zeros(num_tokens, top_k, stitched.size(-1))
    matched = expert_indices.unsqueeze(1).eq(top_k_indices[token_indices])
    for rank in range(top_k):
        rows = torch.nonzero(matched[:, rank], as_tuple=False).squeeze(1)
        routes[token_indices[rows], rank] = stitched[rows]

    if matched.sum().item() != num_tokens * top_k:
        raise RuntimeError("Failed to reconstruct every frame/rank expert route.")
    return routes


@torch.no_grad()
def diagnostic_forward(model, audio: torch.Tensor):
    wav_out = model.pretrain_model(
        audio,
        output_hidden_states=True,
        output_attentions=False,
    )
    batch_size, num_frames, feature_size = wav_out.last_hidden_state.shape
    if batch_size != 1:
        raise ValueError("This analysis script expects exactly one utterance.")

    layer_features = [
        wav_out.hidden_states[layer].reshape(batch_size * num_frames, feature_size)
        for layer in range(24)
    ]
    gate_input = wav_out.last_hidden_state.reshape(batch_size * num_frames, feature_size)
    moe = model.moe_l

    gate_info = moe.noisy_top_k_gating_with_logits(gate_input, train=False)
    raw_gates = gate_info["gates"]
    top_k_indices = gate_info["top_k_indices"]
    raw_dispatcher = SparseDispatcher(moe.num_experts, raw_gates)

    moe._last_num_tokens = gate_input.size(0)
    expert_outputs_all = moe._run_experts(raw_dispatcher, layer_features)
    route_features = assemble_unfused_routes(
        raw_dispatcher,
        expert_outputs_all,
        top_k_indices,
    )

    evidence_full = moe._expert_evidence(raw_dispatcher, expert_outputs_all)
    gather_index = top_k_indices.unsqueeze(-1).expand(-1, -1, 2)
    evidence = evidence_full.gather(1, gather_index)
    alpha = evidence + 1.0
    uncertainty = 2.0 / alpha.sum(dim=-1)
    reliability = 1.0 - uncertainty

    adjusted_logits = gate_info["top_k_logits"] + moe.beta * (
        reliability - reliability.mean(dim=1, keepdim=True)
    )
    adjusted_top_k_gates = F.softmax(adjusted_logits, dim=1)
    adjusted_gates = torch.zeros_like(raw_gates).scatter(
        1, top_k_indices, adjusted_top_k_gates
    )
    adjusted_dispatcher = SparseDispatcher(moe.num_experts, adjusted_gates)
    fused_features = adjusted_dispatcher.combine_tuple(expert_outputs_all)

    fused_features = fused_features.view(batch_size, num_frames, feature_size)
    route_features = route_features.view(
        batch_size, num_frames, moe.k, feature_size
    )

    fused_logits, _ = model.classifier(fused_features)
    route_logits = []
    for rank in range(moe.k):
        logits, _ = model.classifier(route_features[:, :, rank, :])
        route_logits.append(logits)

    return {
        "num_frames": num_frames,
        "fused_logits": fused_logits,
        "route_logits": torch.stack(route_logits, dim=1),
        "top_k_indices": top_k_indices.view(batch_size, num_frames, moe.k),
        "raw_top_k_gates": raw_gates.gather(1, top_k_indices).view(
            batch_size, num_frames, moe.k
        ),
        "adjusted_top_k_gates": adjusted_top_k_gates.view(
            batch_size, num_frames, moe.k
        ),
        "uncertainty": uncertainty.view(batch_size, num_frames, moe.k),
        "reliability": reliability.view(batch_size, num_frames, moe.k),
        "evidence": evidence.view(batch_size, num_frames, moe.k, 2),
        "alpha": alpha.view(batch_size, num_frames, moe.k, 2),
    }


def probability_fields(logits: torch.Tensor, prefix: str) -> dict:
    probabilities = F.softmax(logits, dim=-1)[0].detach().cpu().numpy()
    predicted_class = int(np.argmax(probabilities))
    return {
        f"{prefix}_predicted_class": predicted_class,
        f"{prefix}_class0_probability": float(probabilities[0]),
        f"{prefix}_class1_probability": float(probabilities[1]),
    }


def append_summary(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_frames(path: Path, result: dict, experts_per_layer: int):
    top_indices = result["top_k_indices"][0].cpu().numpy()
    raw_gates = result["raw_top_k_gates"][0].cpu().numpy()
    adjusted_gates = result["adjusted_top_k_gates"][0].cpu().numpy()
    uncertainty = result["uncertainty"][0].cpu().numpy()
    reliability = result["reliability"][0].cpu().numpy()
    evidence = result["evidence"][0].cpu().numpy()
    alpha = result["alpha"][0].cpu().numpy()

    columns = [
        "frame_index",
        "time_seconds",
        "route_rank",
        "expert_index",
        "layer_index",
        "expert_within_layer",
        "raw_gate",
        "adjusted_gate",
        "gate_delta",
        "uncertainty",
        "reliability",
        "evidence_class0",
        "evidence_class1",
        "alpha_class0",
        "alpha_class1",
        "expert_class0_probability",
        "expert_class1_probability",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for frame in range(top_indices.shape[0]):
            for rank in range(top_indices.shape[1]):
                expert = int(top_indices[frame, rank])
                alpha_sum = float(alpha[frame, rank].sum())
                writer.writerow(
                    {
                        "frame_index": frame,
                        "time_seconds": frame * 0.02,
                        "route_rank": rank + 1,
                        "expert_index": expert,
                        "layer_index": expert // experts_per_layer + 1,
                        "expert_within_layer": expert % experts_per_layer + 1,
                        "raw_gate": float(raw_gates[frame, rank]),
                        "adjusted_gate": float(adjusted_gates[frame, rank]),
                        "gate_delta": float(
                            adjusted_gates[frame, rank] - raw_gates[frame, rank]
                        ),
                        "uncertainty": float(uncertainty[frame, rank]),
                        "reliability": float(reliability[frame, rank]),
                        "evidence_class0": float(evidence[frame, rank, 0]),
                        "evidence_class1": float(evidence[frame, rank, 1]),
                        "alpha_class0": float(alpha[frame, rank, 0]),
                        "alpha_class1": float(alpha[frame, rank, 1]),
                        "expert_class0_probability": float(
                            alpha[frame, rank, 0] / alpha_sum
                        ),
                        "expert_class1_probability": float(
                            alpha[frame, rank, 1] / alpha_sum
                        ),
                    }
                )


def main():
    cli = parse_args()
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu if intended.")
    device = torch.device(cli.device)

    ckpt_path, run_dir = resolve_checkpoint(cli.checkpoint)
    raw_checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = load_hparams(run_dir, raw_checkpoint)
    model, model_args = load_model(
        ckpt_path,
        hparams,
        cli.module_model,
        device,
    )

    audio_path = resolve_audio(cli.filename, cli.dataset, cli.data_root)
    waveform, sample_rate = sf.read(audio_path)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {waveform.shape}: {audio_path}")
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz: {audio_path}")

    original_samples = int(waveform.shape[0])
    truncate = int(getattr(model_args, "truncate", 64600))
    model_input = waveform if truncate == 0 else pad(waveform, truncate)
    audio = torch.as_tensor(model_input, dtype=torch.float32, device=device).unsqueeze(0)
    result = diagnostic_forward(model, audio)

    output_dir = Path(cli.output_dir)
    safe_id = audio_path.stem.replace(" ", "_")
    frame_csv = output_dir / f"{safe_id}_frames.csv"
    summary_csv = output_dir / "summary.csv"

    fused_fields = probability_fields(result["fused_logits"], "fused")
    route_fields = {}
    for rank in range(result["route_logits"].shape[1]):
        route_fields.update(
            probability_fields(result["route_logits"][:, rank, :], f"route{rank + 1}")
        )

    uncertainty = result["uncertainty"][0]
    adjusted = result["adjusted_top_k_gates"][0]
    weighted_frame_uncertainty = (uncertainty * adjusted).sum(dim=-1)
    summary = {
        "utterance_id": audio_path.stem,
        "dataset": cli.dataset,
        "audio_path": str(audio_path),
        "label": cli.label,
        "checkpoint": str(ckpt_path),
        "sample_rate": sample_rate,
        "original_samples": original_samples,
        "input_samples": int(audio.shape[-1]),
        "num_frames": result["num_frames"],
        **fused_fields,
        **route_fields,
        "route1_mean_uncertainty": float(uncertainty[:, 0].mean().cpu()),
        "route2_mean_uncertainty": float(uncertainty[:, 1].mean().cpu()),
        "gate_weighted_mean_uncertainty": float(
            weighted_frame_uncertainty.mean().cpu()
        ),
        "frame_csv": str(frame_csv),
    }

    append_summary(summary_csv, summary)
    write_frames(frame_csv, result, int(model_args.moe_experts))
    print(f"Summary written to: {summary_csv}")
    print(f"Frame diagnostics written to: {frame_csv}")


if __name__ == "__main__":
    main()
