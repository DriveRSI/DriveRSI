from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Subset

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from configs import VA_CONFIGS
from dataset.navsim_dataset import NavSimEpisodeDataset
from modules.scene import SceneConditionEncoder
from modules.utils import PromptEncoder, encode_video_latents, load_text_encoder, load_tokenizer, load_vae
from src.navsim.grpo import SIMULATOR_LORA_FUTURE, SIMULATOR_LORA_FUTURE_KEY, apply_lora
from src.navsim.labels import PDMLabelProvider, pdm_score_from_metrics, pdms_utility
from src.navsim.stages import rollout_candidates, run_action_then_video, score_trajectory
from src.navsim.train_model import build_conditions, build_model
from utils.navsim_actions import actions_to_trajectory
from utils.scheduler import FlowMatchScheduler


def _rollout_shard(rank: int, args, shard_dir: Path) -> None:

    config = VA_CONFIGS["navsim_cfg"]
    config.dataset_path = args.dataset_path
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dataset = NavSimEpisodeDataset(config, require_future_trajectory=False, require_future_images=False)
    indices = list(range(rank, len(dataset), args.num_gpus))
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=config.load_worker)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    model = build_model(config)
    if checkpoint.get(SIMULATOR_LORA_FUTURE_KEY):
        apply_lora(model, "simulator", streams=SIMULATOR_LORA_FUTURE)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device=device, dtype=config.param_dtype).eval()
    model.requires_grad_(False)
    scene_encoder = SceneConditionEncoder(args.scene_weights or config.scene_weights, output_dim=model.config.scene_dim)
    scene_encoder.load_state_dict(checkpoint["scene_encoder"], strict=True)
    scene_encoder = scene_encoder.to(device).eval()
    del checkpoint
    vae = load_vae(os.path.join(config.wan22_pretrained_model_name_or_path, "vae"), torch_dtype=config.param_dtype, torch_device=device).eval()
    tokenizer = load_tokenizer(os.path.join(config.wan22_pretrained_model_name_or_path, "tokenizer"))
    text_encoder = load_text_encoder(os.path.join(config.wan22_pretrained_model_name_or_path, "text_encoder"), torch_dtype=config.param_dtype, torch_device=device).eval()
    prompt_encoder = PromptEncoder(tokenizer, text_encoder, config.text_max_length, config.param_dtype, device)
    prompt_encoder(list(config.command_prompts))
    prompt_encoder.text_encoder = None
    del text_encoder
    torch.cuda.empty_cache()
    action_scheduler = FlowMatchScheduler(num_inference_steps=config.action_num_inference_steps, shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    video_scheduler = FlowMatchScheduler(num_inference_steps=config.video_num_inference_steps, shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
    label_provider = PDMLabelProvider(args.metric_cache_path) if args.metric_cache_path else None
    if args.pdm_all_candidates:
        label_provider.metric_cache.get_from_token = functools.lru_cache(maxsize=1)(label_provider.metric_cache.get_from_token)
    with open(shard_dir / f"rank_{rank}.jsonl", "w", encoding="utf-8") as handle, torch.no_grad():
        for count, (index, batch) in enumerate(zip(indices, loader, strict=True), start=1):
            observation, future_template = encode_video_latents(vae, batch["images"].to(device), config.height, config.width)
            conditions = build_conditions(batch, prompt_encoder, scene_encoder, device)
            noise_future = args.mode == "vm" and args.evaluator_future == "noise"
            with torch.random.fork_rng(devices=[device.index]):
                torch.manual_seed(args.seed)
                if args.num_candidates > 1:
                    candidates = rollout_candidates(
                        model, observation, conditions, args.num_candidates, action_scheduler, video_scheduler,
                        action_steps=config.action_num_inference_steps,
                        video_steps=config.video_num_inference_steps,
                        video_shape=tuple(future_template.shape[1:]),
                        seed=args.seed,
                        sde=(args.candidate_sde_steps, args.candidate_eta) if args.candidate_sampler == "sde" else None,
                        noise_future=noise_future,
                    )
                    chosen = int(candidates["utility"][0].argmax())
                    result = {name: candidates[name][:, chosen] for name in ("action", "future_video", "scores")}
                else:
                    result = run_action_then_video(
                        model, observation, conditions, action_scheduler, video_scheduler,
                        action_steps=config.action_num_inference_steps,
                        video_steps=config.video_num_inference_steps,
                        video_shape=tuple(future_template.shape[1:]),
                        mode="acwm" if noise_future else args.mode,
                    )
                if noise_future and args.num_candidates == 1:
                    future = torch.randn_like(result["future_video"])
                    result["scores"] = score_trajectory(model, observation, result["action"], future, conditions)
            trajectory = actions_to_trajectory(result["action"], config.norm_stat["q01"], config.norm_stat["q99"])[0]
            record = {
                "index": index,
                "mode": args.mode,
                "scene_token": batch["scene_token"][0],
                "log_name": batch["log_name"][0],
                "action": result["action"][0].float().cpu().tolist(),
                "trajectory": trajectory.cpu().tolist(),
            }
            if "future_video" in result:
                future_video = result["future_video"]
                record["future_video_shape"] = list(future_video.shape[1:])
            if noise_future:
                record["evaluator_future"] = "noise"
            if args.num_candidates > 1:
                candidate_trajectories = actions_to_trajectory(candidates["action"][0], config.norm_stat["q01"], config.norm_stat["q99"])
                record["candidates"] = {
                    "chosen": chosen,
                    "utility": candidates["utility"][0].cpu().tolist(),
                    "scores": torch.sigmoid(candidates["scores"][0].float()).cpu().tolist(),
                    "trajectory": candidate_trajectories.cpu().tolist(),
                }
                if args.pdm_all_candidates:
                    labels = [label_provider(record["scene_token"], trajectory) for trajectory in candidate_trajectories]
                    record["candidates"]["pdm_metrics"] = [label.tolist() for label in labels]
                    record["candidates"]["pdm_score"] = [float(pdm_score_from_metrics(label)) for label in labels]
            if "scores" in result:
                metric_logits = result["scores"][0].float()
                record["score_logits"] = metric_logits.cpu().tolist()
                record["scores"] = torch.sigmoid(metric_logits).cpu().tolist()
                record["utility"] = float(pdms_utility(metric_logits).cpu())
            if label_provider is not None:
                labels = label_provider(record["scene_token"], trajectory)
                record["pdm_metrics"] = labels.tolist()
                record["pdm_score"] = float(pdm_score_from_metrics(labels))
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if rank == 0 and count % 50 == 0:
                print(f"[driversi-eval] rank 0: {count}/{len(indices)} scenes", flush=True)


def evaluate(args) -> None:
    if args.num_candidates > 1 and args.mode != "vm":
        raise ValueError("--num-candidates > 1 selects with the evaluator and needs --mode vm")
    if args.pdm_all_candidates and args.num_candidates < 2:
        raise ValueError("--pdm-all-candidates needs --num-candidates 2 or more")
    if args.pdm_all_candidates and not args.metric_cache_path:
        raise ValueError("--pdm-all-candidates needs --metric-cache-path")
    available = torch.cuda.device_count()
    if args.num_gpus > available:
        raise RuntimeError(f"Requested {args.num_gpus} GPUs but only {available} available.")
    output = Path(args.output)
    shard_dir = output.with_name(f"{output.stem}_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    if args.num_gpus == 1:
        _rollout_shard(0, args, shard_dir)
    else:
        mp.spawn(_rollout_shard, args=(args, shard_dir), nprocs=args.num_gpus, join=True)
    records = []
    for rank in range(args.num_gpus):
        with open(shard_dir / f"rank_{rank}.jsonl", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle)
    records.sort(key=lambda record: record["index"])
    with open(output, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record) + "\n" for record in records)
    shutil.rmtree(shard_dir)
    pdm_scores = [record["pdm_score"] for record in records if "pdm_score" in record]
    if pdm_scores:
        print(f"[driversi-eval] scenes={len(pdm_scores)} gpus={args.num_gpus} PDMS(mean)={sum(pdm_scores) / len(pdm_scores):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("wam", "vm"), default="vm")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="driversi_rollout.jsonl")
    parser.add_argument("--num-gpus", type=int, default=8, help="number of GPUs (cuda:0 ... N-1), one shard of scenes each")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene-weights", default=None, help="DINOv2 weights file (default: config.scene_weights)")
    parser.add_argument("--metric-cache-path", default=None, help="metric cache for scoring every trajectory with the official PDM")
    parser.add_argument("--evaluator-future", choices=("generated", "noise"), default="generated",
                        help="vm mode: let the evaluator score the imagined future, or noise in its place (to measure how "
                             "much the evaluator relies on the future)")
    parser.add_argument("--num-candidates", type=int, default=1,
                        help="vm mode: best-of-N selection of the candidate with the highest evaluator score")
    parser.add_argument("--candidate-sampler", choices=("ode", "sde"), default="sde",
                        help="best-of-N candidates: ode = candidate k from seed + k; sde = one deterministic chain plus SDE "
                             "chains from the same initial noise")
    parser.add_argument("--candidate-eta", type=float, default=0.5, help="SDE noise level (--candidate-sampler sde)")
    parser.add_argument("--candidate-sde-steps", type=int, default=7, help="number of final action steps that are stochastic (--candidate-sampler sde)")
    parser.add_argument("--pdm-all-candidates", action="store_true",
                        help="also score every candidate with the official PDM (candidates.pdm_score / pdm_metrics)")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
