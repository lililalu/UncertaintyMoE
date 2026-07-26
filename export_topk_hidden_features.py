"""Export frame-level top-k wav2vec hidden, expert-output, and fused vectors.

Example:
    python export_topk_hidden_features.py \
        --checkpoint a_train_log/stage3/version_4 \
        --dataset ITW \
        --filename 8.wav \
        --output-dir feature_exports \
        --device cuda

For each frame, this script saves:
    000000_01_rank01_expert000.npy/.png
    000000_01_rank01_expert000_expert_out.npy/.png
    000000_05_rank02_expert017.npy/.png
    000000_05_rank02_expert017_expert_out.npy/.png
    000000_fusion.npy/.png

The layer vector is the 1024-d wav2vec hidden-state vector selected by the
top-k expert route. The expert-output vector is the 1024-d feature after that
expert processes the selected hidden vector. The fusion vector is the 1024-d
vector after MoE fusion.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        description="Export top-k hidden, expert-output, and fused MoE vectors for one file."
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
    parser.add_argument("--output-dir", default="feature_exports")
    parser.add_argument("--device", default="cuda", help="For example: cuda, cuda:0, or cpu.")
    parser.add_argument("--module-model", default="", help="Override module_model in hparams.yaml.")
    parser.add_argument(
        "--image-width",
        type=int,
        default=1024,
        help="PNG width in pixels. Default keeps one pixel column per feature dimension.",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=96,
        help="PNG height in pixels for each 1024-d feature vector.",
    )
    parser.add_argument(
        "--no-npy",
        action="store_true",
        help="Only save PNG visualizations and metadata, not .npy vectors.",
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

    if hasattr(model, "configure_stage"):
        model.configure_stage(3)
    model.to(device)
    model.eval()
    return model, args


def assemble_topk_expert_outputs(
    dispatcher: SparseDispatcher,
    expert_outputs_all: list[list[torch.Tensor]],
    top_k_indices: torch.Tensor,
) -> torch.Tensor:
    """Return expert-processed features in gate-rank order: [tokens, top_k, feature]."""
    stitched = torch.cat(
        [torch.cat(layer_outputs, dim=0) for layer_outputs in expert_outputs_all],
        dim=0,
    )
    token_indices = dispatcher._batch_index
    expert_indices = dispatcher._expert_index.squeeze(1)
    num_tokens, top_k = top_k_indices.shape

    selected = stitched.new_zeros(num_tokens, top_k, stitched.size(-1))
    matched = expert_indices.unsqueeze(1).eq(top_k_indices[token_indices])
    for rank in range(top_k):
        rows = torch.nonzero(matched[:, rank], as_tuple=False).squeeze(1)
        selected[token_indices[rows], rank] = stitched[rows]

    if matched.sum().item() != num_tokens * top_k:
        raise RuntimeError("Failed to reconstruct every frame/rank expert output.")
    return selected


@torch.no_grad()
def collect_features(model, audio: torch.Tensor):
    wav_out = model.pretrain_model(
        audio,
        output_hidden_states=True,
        output_attentions=False,
    )
    batch_size, num_frames, feature_size = wav_out.last_hidden_state.shape
    if batch_size != 1:
        raise ValueError("This exporter expects exactly one utterance.")
    if feature_size != 1024:
        raise ValueError(f"Expected 1024-d wav2vec features, got {feature_size}.")

    moe = model.moe_l
    num_hidden_layers = min(24, len(wav_out.hidden_states))
    if num_hidden_layers < 24:
        raise ValueError(f"Expected at least 24 wav2vec hidden states, got {num_hidden_layers}.")

    hidden_layers = [
        wav_out.hidden_states[layer].reshape(batch_size * num_frames, feature_size)
        for layer in range(24)
    ]
    gate_input = wav_out.last_hidden_state.reshape(batch_size * num_frames, feature_size)

    gate_info = moe.noisy_top_k_gating_with_logits(gate_input, train=False)
    raw_gates = gate_info["gates"]
    top_k_indices = gate_info["top_k_indices"]
    raw_dispatcher = SparseDispatcher(moe.num_experts, raw_gates)

    moe._last_num_tokens = gate_input.size(0)
    expert_outputs_all = moe._run_experts(raw_dispatcher, hidden_layers)
    selected_expert_outputs = assemble_topk_expert_outputs(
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
    adjusted_gates = torch.zeros_like(raw_gates).scatter(1, top_k_indices, adjusted_top_k_gates)
    adjusted_dispatcher = SparseDispatcher(moe.num_experts, adjusted_gates)
    fused_features = adjusted_dispatcher.combine_tuple(expert_outputs_all)

    experts_per_layer = moe.num_experts // 24
    selected_layers = top_k_indices // experts_per_layer
    token_index = torch.arange(gate_input.size(0), device=gate_input.device).unsqueeze(1)
    stacked_hidden = torch.stack(hidden_layers, dim=1)
    selected_hidden = stacked_hidden[token_index, selected_layers]

    return {
        "num_frames": num_frames,
        "experts_per_layer": experts_per_layer,
        "top_k_indices": top_k_indices.view(num_frames, moe.k),
        "selected_layers": selected_layers.view(num_frames, moe.k),
        "raw_top_k_gates": raw_gates.gather(1, top_k_indices).view(num_frames, moe.k),
        "adjusted_top_k_gates": adjusted_top_k_gates.view(num_frames, moe.k),
        "uncertainty": uncertainty.view(num_frames, moe.k),
        "selected_hidden": selected_hidden.view(num_frames, moe.k, feature_size),
        "selected_expert_outputs": selected_expert_outputs.view(num_frames, moe.k, feature_size),
        "fused_features": fused_features.view(num_frames, feature_size),
    }


def save_vector_image(vector: np.ndarray, path: Path, width: int, height: int):
    image = np.repeat(vector.reshape(1, -1), height, axis=0)
    fig_width = max(width / 100.0, 1.0)
    fig_height = max(height / 100.0, 1.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=100)
    ax.imshow(image, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def write_metadata(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame_index",
        "time_seconds",
        "kind",
        "route_rank",
        "expert_index",
        "hidden_layer_index_0based",
        "hidden_layer_index_1based",
        "expert_within_layer_0based",
        "raw_gate",
        "adjusted_gate",
        "uncertainty",
        "npy_path",
        "png_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_features(result: dict, export_dir: Path, save_npy: bool, image_width: int, image_height: int):
    export_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    top_k = result["top_k_indices"].shape[1]
    experts_per_layer = int(result["experts_per_layer"])

    top_k_indices = result["top_k_indices"].cpu().numpy()
    selected_layers = result["selected_layers"].cpu().numpy()
    raw_gates = result["raw_top_k_gates"].cpu().numpy()
    adjusted_gates = result["adjusted_top_k_gates"].cpu().numpy()
    uncertainty = result["uncertainty"].cpu().numpy()
    selected_hidden = result["selected_hidden"].cpu().numpy()
    selected_expert_outputs = result["selected_expert_outputs"].cpu().numpy()
    fused_features = result["fused_features"].cpu().numpy()

    for frame in range(result["num_frames"]):
        for rank in range(top_k):
            expert = int(top_k_indices[frame, rank])
            layer = int(selected_layers[frame, rank])
            stem = f"{frame:06d}_{layer + 1:02d}_rank{rank + 1:02d}_expert{expert:03d}"
            npy_path = export_dir / f"{stem}.npy"
            png_path = export_dir / f"{stem}.png"
            vector = selected_hidden[frame, rank].astype(np.float32)
            if save_npy:
                np.save(npy_path, vector)
            save_vector_image(vector, png_path, image_width, image_height)
            rows.append(
                {
                    "frame_index": frame,
                    "time_seconds": frame * 0.02,
                    "kind": "topk_hidden",
                    "route_rank": rank + 1,
                    "expert_index": expert,
                    "hidden_layer_index_0based": layer,
                    "hidden_layer_index_1based": layer + 1,
                    "expert_within_layer_0based": expert % experts_per_layer,
                    "raw_gate": float(raw_gates[frame, rank]),
                    "adjusted_gate": float(adjusted_gates[frame, rank]),
                    "uncertainty": float(uncertainty[frame, rank]),
                    "npy_path": str(npy_path) if save_npy else "",
                    "png_path": str(png_path),
                }
            )

            expert_stem = f"{stem}_expert_out"
            expert_npy_path = export_dir / f"{expert_stem}.npy"
            expert_png_path = export_dir / f"{expert_stem}.png"
            expert_vector = selected_expert_outputs[frame, rank].astype(np.float32)
            if save_npy:
                np.save(expert_npy_path, expert_vector)
            save_vector_image(expert_vector, expert_png_path, image_width, image_height)
            rows.append(
                {
                    "frame_index": frame,
                    "time_seconds": frame * 0.02,
                    "kind": "topk_expert_output",
                    "route_rank": rank + 1,
                    "expert_index": expert,
                    "hidden_layer_index_0based": layer,
                    "hidden_layer_index_1based": layer + 1,
                    "expert_within_layer_0based": expert % experts_per_layer,
                    "raw_gate": float(raw_gates[frame, rank]),
                    "adjusted_gate": float(adjusted_gates[frame, rank]),
                    "uncertainty": float(uncertainty[frame, rank]),
                    "npy_path": str(expert_npy_path) if save_npy else "",
                    "png_path": str(expert_png_path),
                }
            )

        fusion_stem = f"{frame:06d}_fusion"
        fusion_npy = export_dir / f"{fusion_stem}.npy"
        fusion_png = export_dir / f"{fusion_stem}.png"
        fusion_vector = fused_features[frame].astype(np.float32)
        if save_npy:
            np.save(fusion_npy, fusion_vector)
        save_vector_image(fusion_vector, fusion_png, image_width, image_height)
        rows.append(
            {
                "frame_index": frame,
                "time_seconds": frame * 0.02,
                "kind": "fusion",
                "route_rank": "",
                "expert_index": "",
                "hidden_layer_index_0based": "",
                "hidden_layer_index_1based": "",
                "expert_within_layer_0based": "",
                "raw_gate": "",
                "adjusted_gate": "",
                "uncertainty": "",
                "npy_path": str(fusion_npy) if save_npy else "",
                "png_path": str(fusion_png),
            }
        )

    write_metadata(export_dir / "metadata.csv", rows)
    return rows


def main():
    cli = parse_args()
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu if intended.")
    device = torch.device(cli.device)

    ckpt_path, run_dir = resolve_checkpoint(cli.checkpoint)
    raw_checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = load_hparams(run_dir, raw_checkpoint)
    model, model_args = load_model(ckpt_path, hparams, cli.module_model, device)

    audio_path = resolve_audio(cli.filename, cli.dataset, cli.data_root)
    waveform, sample_rate = sf.read(audio_path)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {waveform.shape}: {audio_path}")
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz: {audio_path}")

    truncate = int(getattr(model_args, "truncate", 64600))
    model_input = waveform if truncate == 0 else pad(waveform, truncate)
    audio = torch.as_tensor(model_input, dtype=torch.float32, device=device).unsqueeze(0)

    result = collect_features(model, audio)
    file_dir = Path(cli.output_dir) / audio_path.stem.replace(" ", "_")
    rows = export_features(
        result,
        file_dir,
        save_npy=not cli.no_npy,
        image_width=cli.image_width,
        image_height=cli.image_height,
    )

    print(f"Checkpoint: {ckpt_path}")
    print(f"Audio: {audio_path}")
    print(f"Frames: {result['num_frames']}")
    print(f"Exported records: {len(rows)}")
    print(f"Output directory: {file_dir}")
    print(f"Metadata: {file_dir / 'metadata.csv'}")


if __name__ == "__main__":
    main()
