from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from configs import VA_CONFIGS
from dataset.navsim_dataset import NavSimEpisodeDataset
from distributed.fsdp import apply_ac, shard_model
from distributed.util import dist_mean, init_distributed
from modules.initialization import SCENE_BRANCH, load_initialization_payload
from modules.lora import merge_lora_state_dict
from modules.scene import SceneConditionEncoder
from modules.world_action_model import ModelConfig, WorldActionModel
from modules.utils import PromptEncoder, encode_video_latents, load_text_encoder, load_tokenizer, load_vae
from src.navsim.grpo import (
    GRPO_ANCHOR_WEIGHTS, GRPO_BETAS, GRPO_LORA_ALPHA, GRPO_LORA_RANK, GRPO_LR, GRPO_PROGRESS_WEIGHT, GRPO_SDE_STEPS,
    GRPO_UPDATES, GRPO_WARMUP_STEPS, GRPO_WEIGHT_DECAY, SIMULATOR_LORA_FUTURE, SIMULATOR_LORA_FUTURE_KEY, apply_lora,
    grpo_rollout, grpo_evaluator_step, grpo_simulator_step, grpo_step, rollout_noise, sample_roles, simulator_adapter_key,
)
from src.navsim.labels import PDMLabelPool, PDMLabelProvider
from src.navsim.evaluator_training import EVALUATOR_CANDIDATES, EVALUATOR_LR, EVALUATOR_WARMUP_STEPS, evaluator_step
from src.navsim.stages import run_action_then_video
from training import ModeRouter, build_acwm_batch, build_vm_batch, build_wam_batch, flow_loss, evaluator_loss
from utils.navsim_actions import actions_to_trajectory
from utils.scheduler import FlowMatchScheduler

MODES = ("wam", "acwm", "vm", "grpo", "evaluator")
_MAX_SKIPPED_UPDATES = 20
_NEW_TOP_LEVEL = ("action_in", "action_out", "scene_proj", "evaluator_input", "evaluator_norm", "evaluator_heads")


def build_model(config) -> WorldActionModel:

    return WorldActionModel(
        ModelConfig(
            video_patch_size=tuple(config.patch_size),
            action_q01=tuple(config.norm_stat["q01"]),
            action_q99=tuple(config.norm_stat["q99"]),
        )
    )


def build_conditions(batch, prompt_encoder, scene_encoder, device) -> dict:

    return {
        "text": prompt_encoder(list(batch["prompt"])),
        "ego_raw": (
            batch["ego_velocity_acc"].to(device),
            batch["history_poses"].to(device),
            batch["command_id"].to(device),
        ),
        "scene": scene_encoder(batch["scene_images"].to(device)),
    }


def parameter_group(name: str) -> str:

    parts = name.replace("._checkpoint_wrapped_module", "").split(".")
    if parts[0] in _NEW_TOP_LEVEL or (parts[0] == "blocks" and parts[2] in SCENE_BRANCH):
        return "base"
    if (
        (parts[0] == "blocks" and parts[3] in ("policy", "evaluator"))
        or (parts[0] in ("text_proj", "ego_encoder", "time") and parts[1] in ("policy", "evaluator"))
        or parts[:2] == ["final_scale_shift_table", "policy"]
    ):
        return "policy_evaluator"
    return "simulator"


def log_name(prefix: str, group: str) -> str:

    return prefix if group == "base" else f"{prefix}_{group}"


def is_policy_parameter(name: str) -> bool:

    parts = name.replace("._checkpoint_wrapped_module", "").split(".")
    if parts[0] == "blocks":
        return parts[3] == "policy"
    return parts[0] in ("action_in", "action_out") or parts[1:2] == ["policy"]


def is_simulator_lora(name: str) -> bool:

    parts = name.replace("._checkpoint_wrapped_module", "").split(".")
    return "lora_" in name and parts[0] == "blocks" and parts[3] == "simulator"


def is_evaluator_parameter(name: str) -> bool:

    parts = name.replace("._checkpoint_wrapped_module", "").split(".")
    if parts[0] == "blocks":
        return parts[3] == "evaluator"
    return parts[0] in ("evaluator_input", "evaluator_norm", "evaluator_heads") or parts[1:2] == ["evaluator"]


def gradient_norm(parameters, device) -> torch.Tensor:

    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return torch.zeros((), device=device)
    norm = torch.nn.utils.get_total_norm(grads)
    return norm.full_tensor() if hasattr(norm, "full_tensor") else norm


@torch.no_grad()
def init_optimizer_state(optimizer) -> None:

    lrs = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = 0.0
        for parameter in group["params"]:
            parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    for group, lr in zip(optimizer.param_groups, lrs, strict=True):
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)


def build_optimizers(model, scene_encoder, config, rl: dict | None = None):

    lrs = {
        "simulator": config.simulator_learning_rate,
        "policy_evaluator": config.policy_evaluator_learning_rate,
        "base": config.learning_rate,
    }
    if rl is not None:
        lrs = dict.fromkeys(lrs, rl["lr"])
    groups = {name: [] for name in lrs}
    evaluator_lr, evaluator_group = (rl or {}).get("evaluator_lr"), []
    simulator_lora_lr, simulator_lora_group = (rl or {}).get("simulator_lora_lr"), []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if simulator_lora_lr and is_simulator_lora(name):
                simulator_lora_group.append(parameter)
            else:
                (evaluator_group if evaluator_lr and is_evaluator_parameter(name) else groups[parameter_group(name)]).append(parameter)
    kwargs = dict(
        betas=(rl or {}).get("betas", (config.beta1, config.beta2)), eps=1e-8,
        weight_decay=(rl or {}).get("weight_decay", config.weight_decay),
    )
    param_groups = [{"params": groups[name], "lr": lr, "name": name} for name, lr in lrs.items() if groups[name]]
    if simulator_lora_group:
        param_groups.append({"params": simulator_lora_group, "lr": simulator_lora_lr, "name": "simulator_lora"})
    if evaluator_group:
        param_groups.append({"params": evaluator_group, "lr": evaluator_lr, "name": "evaluator", "weight_decay": config.weight_decay,
                             "betas": (config.beta1, config.beta2)})
    optimizer = torch.optim.AdamW(param_groups, fused=True, foreach=False, **kwargs)
    scene_parameters = [p for p in scene_encoder.parameters() if p.requires_grad]
    scene_optimizer = torch.optim.AdamW(scene_parameters, lr=config.learning_rate, **kwargs) if scene_parameters else None
    optimizers = [opt for opt in (optimizer, scene_optimizer) if opt is not None]
    for opt in optimizers:
        init_optimizer_state(opt)
    if rl is None:
        milestones = sorted(int(step) for step in getattr(config, "lr_decay_milestones", []))
        gamma = float(getattr(config, "lr_decay_gamma", 1.0))
        warmup_steps, start = int(getattr(config, "warmup_steps", 0)), 0.0
    else:
        milestones, gamma, warmup_steps, start = [], 1.0, rl["warmup"], rl.get("warmup_start", 0.0)

    def lr_lambda(step: int, warmup_steps: int = warmup_steps, start: float = start) -> float:
        scale = start + (1.0 - start) * float(step) / float(max(1, warmup_steps)) if step < warmup_steps else 1.0
        return scale * gamma ** sum(step >= milestone for milestone in milestones)

    def evaluator_lambda(step: int) -> float:
        return lr_lambda(step, rl["evaluator_warmup"], 0.0)

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(opt, [evaluator_lambda if group.get("name") == "evaluator" else lr_lambda for group in opt.param_groups])
        for opt in optimizers
    ]
    return optimizer, scene_optimizer, schedulers


def train(args) -> None:
    config = VA_CONFIGS["navsim_cfg"]
    config.dataset_path = args.dataset_path
    grpo, evaluator_mode = args.train_mode == "grpo", args.train_mode == "evaluator"
    partial = grpo or evaluator_mode
    if args.batch_size:
        config.batch_size = args.batch_size
    elif partial:
        config.batch_size = 1
    if partial and not args.metric_cache_path:
        raise ValueError(f"--train-mode {args.train_mode} scores the candidates with the official NAVSIM PDM: pass --metric-cache-path")
    if evaluator_mode and not (args.evaluator_candidates >= 2 and 0 < args.evaluator_sde_steps < config.action_num_inference_steps):
        raise ValueError("--evaluator-candidates must be at least 2 and --evaluator-sde-steps between 1 and "
                         f"{config.action_num_inference_steps - 1}")
    if grpo and not 0 < args.grpo_sde_steps < config.action_num_inference_steps:
        raise ValueError(f"--grpo-sde-steps must be between 1 and {config.action_num_inference_steps - 1}: "
                         "the first step starts at sigma = 1, where the SDE is undefined")
    if grpo and not args.grpo_adv_eps > 0:
        raise ValueError(f"--grpo-adv-eps must be > 0, got {args.grpo_adv_eps}")
    if grpo and args.grpo_evaluator_lr < 0:
        raise ValueError(f"--grpo-evaluator-lr must be 0 (evaluator frozen) or positive, got {args.grpo_evaluator_lr}")
    grpo_evaluator = grpo and args.grpo_evaluator_lr > 0
    if grpo and args.grpo_simulator_lora_lr < 0:
        raise ValueError(f"--grpo-simulator-lora-lr must be 0 (no simulator LoRA) or positive, got {args.grpo_simulator_lora_lr}")
    grpo_simulator = grpo and args.grpo_simulator_lora_lr > 0
    if args.grpo_simulator_lora_future_only and not grpo_simulator:
        raise ValueError("--grpo-simulator-lora-future-only requires --grpo-simulator-lora-lr > 0")
    if grpo and not args.grpo_lr > 0:
        raise ValueError(f"--grpo-lr must be > 0, got {args.grpo_lr}")
    if args.grpo_eta_mix is not None and not (grpo and args.grpo_eta_mix[0] > 0 and 0 < args.grpo_eta_mix[1] < 1):
        raise ValueError(f"--grpo-eta-mix needs --train-mode grpo, a noise level > 0 and a share in (0, 1), got {args.grpo_eta_mix}")
    if grpo and args.grpo_routed:
        sample_roles(sorted(Path(args.dataset_path).glob("sample_*.pkl")))
    grpo_trained = lambda name: "lora_" in name or (grpo_evaluator and is_evaluator_parameter(name))
    grpo_args = {
        "grpo_eta": args.grpo_eta, "grpo_beta": args.grpo_beta, "grpo_sde_steps": args.grpo_sde_steps,
        "grpo_shared_noise": args.grpo_shared_noise, "grpo_anchor_weights": list(args.grpo_anchor_weights),
        "grpo_progress_weight": args.grpo_progress_weight, "grpo_adv_eps": args.grpo_adv_eps, "grpo_consensus": args.grpo_consensus, "grpo_evaluator_lr": args.grpo_evaluator_lr,
        "grpo_routed": args.grpo_routed, "grpo_simulator_lora_lr": args.grpo_simulator_lora_lr, "grpo_eta_mix": args.grpo_eta_mix,
        "grpo_lr": args.grpo_lr, "grpo_simulator_lora_future_only": args.grpo_simulator_lora_future_only,
    } if grpo else {}
    evaluator_args = {
        "evaluator_candidates": args.evaluator_candidates, "evaluator_sde_steps": args.evaluator_sde_steps, "evaluator_eta": args.evaluator_eta,
    } if evaluator_mode else {}
    pdm_pool = PDMLabelPool(args.metric_cache_path, args.pdm_workers) if partial else None
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    init_distributed(world_size, local_rank, rank)
    device = torch.device(f"cuda:{local_rank}")

    if sum(bool(start) for start in (args.resume, args.init_payload, args.init_from)) != 1:
        raise ValueError(
            "Give exactly one of --resume, --init-payload (build it with scripts/build_init_payload.py) or --init-from"
        )
    resume_state = torch.load(args.resume, map_location="cpu", mmap=True, weights_only=False) if args.resume else None
    if (resume_state is not None and (resume_state.get("train_mode") == "grpo") != grpo) or (grpo and args.init_payload):
        raise ValueError("GRPO starts from a trained checkpoint with --init-from; a GRPO checkpoint resumes only with --train-mode grpo")
    if grpo and resume_state is not None:
        saved = {key: resume_state.get(key) for key in grpo_args}
        if saved != grpo_args:
            raise ValueError(f"--resume needs the checkpoint's GRPO settings {saved}, got {grpo_args}")
    if (resume_state is not None and (resume_state.get("train_mode") == "evaluator") != evaluator_mode) or (evaluator_mode and args.init_payload):
        raise ValueError("--train-mode evaluator starts from a trained checkpoint with --init-from, and its checkpoints "
                         "resume only with --train-mode evaluator")
    if evaluator_mode and resume_state is not None:
        saved = {key: resume_state.get(key) for key in evaluator_args}
        if saved != evaluator_args:
            raise ValueError(f"--resume needs the checkpoint's candidate settings {saved}, got {evaluator_args}")
    config.stage = int(args.stage if args.stage is not None else (resume_state or {}).get("stage", config.stage))
    router = ModeRouter(config)
    vm_possible = args.train_mode == "vm" or (args.train_mode is None and router.ratios["vm"] > 0)
    if vm_possible and not args.metric_cache_path:
        raise ValueError("VM mode needs PDM labels: pass --metric-cache-path (or use --train-mode wam / acwm)")
    label_provider = PDMLabelProvider(args.metric_cache_path) if vm_possible else None

    torch.manual_seed(config.seed)
    model = build_model(config)
    base = resume_state[f"{args.train_mode}_base"] if partial and resume_state is not None else args.init_from
    init_state = torch.load(base, map_location="cpu", mmap=True, weights_only=False) if base else None
    if init_state is not None and init_state.get(SIMULATOR_LORA_FUTURE_KEY):
        raise ValueError(f"{base} has an unmerged simulator LoRA (an evaluation export) and cannot be a starting point")
    if resume_state is not None and not partial:
        model.load_state_dict(resume_state["model"], strict=True)
    elif init_state is not None:
        model.load_state_dict(init_state["model"], strict=True)
    else:
        load_initialization_payload(model, args.init_payload)
    if grpo:
        apply_lora(model)
        if grpo_simulator:
            apply_lora(model, "simulator", streams=SIMULATOR_LORA_FUTURE if args.grpo_simulator_lora_future_only else None)
        if resume_state is not None:
            if sorted(resume_state["model"]) != sorted(name for name in model.state_dict() if grpo_trained(name)):
                raise RuntimeError("--resume: the GRPO checkpoint's adapters do not match the model")
            model.load_state_dict(resume_state["model"], strict=False)
    if evaluator_mode and resume_state is not None:
        if sorted(resume_state["model"]) != sorted(name for name in model.state_dict() if is_evaluator_parameter(name)):
            raise RuntimeError("--resume: the evaluator checkpoint's parameters do not match the model")
        model.load_state_dict(resume_state["model"], strict=False)
    if partial:
        trainable = is_evaluator_parameter if evaluator_mode else grpo_trained
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(trainable(name))
    apply_ac(model)
    dist.barrier()
    model = shard_model(model, param_dtype=config.param_dtype)
    model.train()

    scene_encoder = SceneConditionEncoder(args.scene_weights or config.scene_weights, output_dim=model.config.scene_dim)
    if resume_state is not None:
        scene_encoder.load_state_dict(resume_state["scene_encoder"], strict=True)
    elif init_state is not None:
        scene_encoder.load_state_dict(init_state["scene_encoder"], strict=True)
    del init_state
    scene_module = scene_encoder.to(device)
    if partial:
        scene_encoder = scene_module.requires_grad_(False).eval()
    else:
        scene_encoder = DistributedDataParallel(scene_module, device_ids=[local_rank])
        scene_encoder.train()

    rl = None
    if evaluator_mode:
        rl = dict(lr=args.evaluator_lr, warmup=EVALUATOR_WARMUP_STEPS)
    if grpo:
        rl = dict(
            lr=args.grpo_lr, betas=GRPO_BETAS, weight_decay=GRPO_WEIGHT_DECAY, warmup=GRPO_WARMUP_STEPS,
            warmup_start=1.0 / GRPO_WARMUP_STEPS, evaluator_lr=args.grpo_evaluator_lr, evaluator_warmup=EVALUATOR_WARMUP_STEPS * GRPO_UPDATES,
            simulator_lora_lr=args.grpo_simulator_lora_lr,
        )
    optimizer, scene_optimizer, schedulers = build_optimizers(model, scene_encoder, config, rl)
    if grpo:
        for state in optimizer.state.values():
            state["step"].zero_()
    optimizers = [opt for opt in (optimizer, scene_optimizer) if opt is not None]
    scene_parameters = [parameter for parameter in scene_encoder.parameters() if parameter.requires_grad]
    evaluator_parameters = [parameter for group in optimizer.param_groups if group["name"] == "evaluator" for parameter in group["params"]]
    policy_lora = [parameter for name, parameter in model.named_parameters() if "lora_" in name and is_policy_parameter(name)]
    start_step, epoch, skipped, batch_in_epoch, saved_data = 0, 0, 0, 0, None
    if resume_state is not None:
        set_optimizer_state_dict(
            model, optimizer, optim_state_dict=resume_state["optimizer"],
            options=StateDictOptions(full_state_dict=True),
        )
        if scene_optimizer is not None:
            scene_optimizer.load_state_dict(resume_state["scene_optimizer"])
        for scheduler, state in zip(schedulers, resume_state["lr_schedulers"], strict=True):
            scheduler.load_state_dict(state)
        start_step, epoch = int(resume_state["step"]), int(resume_state.get("epoch", 0))
        batch_in_epoch = int(resume_state.get("batch_in_epoch", 0))
        saved_data = resume_state.get("train_data")
        del resume_state

    vae = load_vae(os.path.join(config.wan22_pretrained_model_name_or_path, "vae"), torch_dtype=config.param_dtype, torch_device=device).eval()
    vae.requires_grad_(False)
    tokenizer = load_tokenizer(os.path.join(config.wan22_pretrained_model_name_or_path, "tokenizer"))
    text_encoder = load_text_encoder(os.path.join(config.wan22_pretrained_model_name_or_path, "text_encoder"), torch_dtype=config.param_dtype, torch_device=device).eval()
    text_encoder.requires_grad_(False)
    prompt_encoder = PromptEncoder(tokenizer, text_encoder, config.text_max_length, config.param_dtype, device)
    prompt_encoder(list(config.command_prompts))
    prompt_encoder.text_encoder = None
    del text_encoder
    torch.cuda.empty_cache()

    action_scheduler = FlowMatchScheduler(num_train_timesteps=1000, shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    video_scheduler = FlowMatchScheduler(num_train_timesteps=1000, shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
    action_inference_scheduler = FlowMatchScheduler(num_inference_steps=config.action_num_inference_steps, shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    video_inference_scheduler = FlowMatchScheduler(num_inference_steps=config.video_num_inference_steps, shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)

    dataset = NavSimEpisodeDataset(config)
    train_data = [str(Path(args.dataset_path).resolve()), len(dataset)]
    if saved_data is not None and saved_data != train_data:
        epoch, batch_in_epoch = 0, 0
        if rank == 0:
            print(f"[driversi-train] resumed on new training data {train_data[0]} ({train_data[1]} samples; was {saved_data[0]}, "
                  f"{saved_data[1]}): from its first epoch", flush=True)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=config.seed)
    loader = DataLoader(
        dataset, batch_size=config.batch_size, sampler=sampler, num_workers=config.load_worker, drop_last=True,
        persistent_workers=config.load_worker > 0,
    )
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(batch_in_epoch):
        next(iterator)
    torch.manual_seed(config.seed + 1000 * (rank + 1) + start_step)
    random.seed(config.seed + start_step)

    def next_batch():
        nonlocal iterator, epoch, batch_in_epoch
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            iterator = iter(loader)
            batch, batch_in_epoch = next(iterator), 0
        batch_in_epoch += 1
        return batch

    def write(path: Path, payload: dict) -> None:
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.name}.partial")
            torch.save(payload, partial)
            os.replace(partial, path)
        dist.barrier()

    def save_checkpoint(path: Path, step: int) -> None:
        options = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=partial)
        model_state = get_model_state_dict(model, options=options)
        optimizer_state = get_optimizer_state_dict(model, optimizer, options=options)
        extra = {}
        if grpo:
            extra = {"train_mode": "grpo", "grpo_base": base, **grpo_args, "batch_in_epoch": batch_in_epoch, "train_data": train_data}
        if evaluator_mode:
            extra = {"train_mode": "evaluator", "evaluator_base": base, **evaluator_args, "batch_in_epoch": batch_in_epoch, "train_data": train_data}
        if scene_optimizer is not None:
            extra["scene_optimizer"] = scene_optimizer.state_dict()
        write(path, {
            "model": model_state,
            "optimizer": optimizer_state,
            "scene_encoder": scene_module.state_dict(),
            "lr_schedulers": [scheduler.state_dict() for scheduler in schedulers],
            "step": step,
            "epoch": epoch,
            "stage": int(config.stage),
            "mode_ratios": dict(router.ratios),
            **extra,
        })

    def export_merged(path: Path, step: int) -> None:

        future_only = grpo and args.grpo_simulator_lora_future_only
        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        keep = simulator_adapter_key if future_only else None
        merged = merge_lora_state_dict(state, GRPO_LORA_ALPHA / GRPO_LORA_RANK, keep) if rank == 0 else {}
        write(path, {
            "model": merged, "scene_encoder": scene_module.state_dict(), "step": step, "stage": int(config.stage),
            "lora_merged": True, **({SIMULATOR_LORA_FUTURE_KEY: True} if future_only else {}),
        })

    export_interval = args.grpo_export_interval if grpo else args.evaluator_export_interval
    rollout, rollout_updates = None, 0
    step = start_step
    while step < args.steps:
        new_batch = not grpo or rollout is None or rollout_updates == GRPO_UPDATES
        if new_batch:
            batch = next_batch()
            observation, future_gt = encode_video_latents(vae, batch["images"].to(device), config.height, config.width)
            action_gt = batch["actions"].to(device)
            conditions = build_conditions(batch, prompt_encoder, scene_encoder, device)
        mode_id = torch.tensor([MODES.index(args.train_mode or router.sample())], device=device)
        dist.broadcast(mode_id, src=0)
        mode = MODES[int(mode_id.item())]
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        logged = {}
        if mode == "wam":
            mode_batch = build_wam_batch(
                action_gt, future_gt, action_scheduler=action_scheduler, video_scheduler=video_scheduler,
                action_shift=config.action_snr_shift, video_shift=config.snr_shift,
            )
            packed = model.forward_atv_packed(
                observation, mode_batch.action.noisy, mode_batch.action_condition, mode_batch.video.noisy,
                mode_batch.action.sigma, mode_batch.video.sigma, conditions,
            )
            logged["loss_policy"] = flow_loss(packed["action_velocity"], mode_batch.action.target, mode_batch.action.weight)
            logged["loss_simulator"] = flow_loss(packed["future_velocity"], mode_batch.video.target, mode_batch.video.weight)
            loss = logged["loss_policy"] + logged["loss_simulator"]
        elif mode == "acwm":
            mode_batch = build_acwm_batch(action_gt, future_gt, video_scheduler=video_scheduler, video_shift=config.snr_shift)
            zeros = torch.zeros(observation.shape[0], device=device)
            pred_future = model.forward_raw(
                {"observation": observation, "action": mode_batch.action_condition, "future": mode_batch.video.noisy},
                {"observation": zeros, "action": zeros, "future": mode_batch.video.sigma}, conditions, "future",
            )
            logged["loss_simulator"] = flow_loss(pred_future, mode_batch.video.target, mode_batch.video.weight)
            loss = logged["loss_simulator"]
        elif mode == "vm":
            if int(config.stage) == 2:
                generated = run_action_then_video(
                    model, observation, conditions, action_inference_scheduler, video_inference_scheduler,
                    action_steps=config.action_num_inference_steps,
                    video_steps=config.video_num_inference_steps,
                    video_shape=tuple(future_gt.shape[1:]), mode="acwm",
                )
                action_condition, video_base = generated["action"], generated["future_video"]
            else:
                action_condition, video_base = action_gt, future_gt
            trajectories = actions_to_trajectory(action_condition, config.norm_stat["q01"], config.norm_stat["q99"])
            labels = torch.stack([
                label_provider(token, trajectory)
                for token, trajectory in zip(batch["scene_token"], trajectories, strict=True)
            ]).to(device)
            mode_batch = build_vm_batch(
                action_condition, video_base, video_scheduler=video_scheduler,
                noisy_video_probability=config.vm_noisy_video_condition_prob, video_shift=config.snr_shift,
            )
            logits = model.forward_score(
                observation, mode_batch.action_condition, mode_batch.video_condition, mode_batch.video_condition_sigma, conditions,
            )
            logged["loss_evaluator"] = evaluator_loss(logits, labels)
            loss = logged["loss_evaluator"]
        elif mode == "evaluator":
            logged = evaluator_step(
                model, observation, conditions, action_inference_scheduler, video_inference_scheduler,
                action_steps=config.action_num_inference_steps, video_steps=config.video_num_inference_steps,
                video_shape=tuple(future_gt.shape[1:]), num_candidates=args.evaluator_candidates, num_sde_steps=args.evaluator_sde_steps,
                eta=args.evaluator_eta, pdm_pool=pdm_pool, scene_tokens=batch["scene_token"],
            )
            loss = logged["loss_evaluator"]
        else:
            roles = sample_roles(batch["sample_path"]).to(device) if args.grpo_routed else None
            simulator_logged = {}
            if grpo_simulator:
                simulator_logged = grpo_simulator_step(
                    model, observation, action_gt, future_gt, conditions, video_scheduler, video_shift=config.snr_shift,
                    scene_mask=None if roles is None else roles[:, 2],
                )
                simulator_logged["loss_simulator"].backward()
                for parameter in policy_lora:
                    parameter.grad = None
            if new_batch:
                rollout, rollout_updates = None, 0
                rollout_eta, rollout_beta = rollout_noise(args.grpo_eta, args.grpo_beta, args.grpo_eta_mix, step, rank)
                rollout = grpo_rollout(
                    model, observation, conditions, action_inference_scheduler, steps=config.action_num_inference_steps,
                    num_sde_steps=args.grpo_sde_steps, eta=rollout_eta, shared_noise=args.grpo_shared_noise,
                    progress_weight=args.grpo_progress_weight,
                    adv_eps=args.grpo_adv_eps, pdm_pool=pdm_pool, scene_tokens=batch["scene_token"], consensus=args.grpo_consensus,
                    train_evaluator=grpo_evaluator, video_scheduler=video_inference_scheduler,
                    video_steps=config.video_num_inference_steps, video_shape=tuple(future_gt.shape[1:]),
                    action_mask=None if roles is None else roles[:, 0],
                )
            logged = grpo_step(model, rollout, beta=rollout_beta, anchor_weights=args.grpo_anchor_weights)
            if args.grpo_eta_mix is not None:
                logged["eta"] = torch.tensor(rollout_eta, device=device)
            loss = logged["loss_grpo"]
            if grpo_evaluator and rollout_updates == 0:
                logged.update(grpo_evaluator_step(model, rollout, scene_mask=None if roles is None else roles[:, 1]))
                loss = loss + logged["loss_evaluator"]
            logged.update(simulator_logged)
        loss.backward()
        norms = {log_name("gn", group["name"]): gradient_norm(group["params"], device) for group in optimizer.param_groups}
        norms["gn_scene"] = gradient_norm(scene_parameters, device)
        if grpo:
            grad_norm = gradient_norm(model.parameters(), device)
            if grpo_evaluator:
                torch.nn.utils.clip_grad_norm_(evaluator_parameters, 2.0)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if hasattr(grad_norm, "full_tensor"):
                grad_norm = grad_norm.full_tensor()
        updated = bool(torch.isfinite(torch.stack(list(norms.values()))).all())
        if updated:
            for opt in optimizers:
                opt.step()
            skipped = 0
        else:
            skipped += 1
            losses = dist_mean(torch.stack([value.detach().float() for value in logged.values()]))
            if rank == 0:
                detail = " ".join(f"{name}={float(v):.4e}" for name, v in (*zip(logged, losses), *norms.items()))
                print(f"[driversi-train] step={step} non-finite gradient, update skipped ({skipped} in a row): {detail}", flush=True)
            if skipped >= _MAX_SKIPPED_UPDATES:
                raise RuntimeError(f"{skipped} consecutive non-finite updates; stopping at step {step}")
        if grpo and not updated:
            rollout = None
            continue
        for scheduler in schedulers:
            scheduler.step()
        if step % args.log_interval == 0:
            values = dist_mean(torch.stack([value.detach().float() for value in logged.values()]))
            if rank == 0:
                parts = " ".join(f"{name}={float(v):.6f}" for name, v in zip(logged, values))
                group_norms = " ".join(f"{name}={float(v):.3f}" for name, v in norms.items())
                lrs = " ".join(f"{log_name('lr', g['name'])}={g['lr']:.2e}" for g in optimizer.param_groups)
                print(f"step={step} stage={config.stage} mode={mode} {parts} grad_norm={float(grad_norm):.3f} {group_norms} {lrs}", flush=True)
        step, rollout_updates = step + 1, rollout_updates + 1
        if partial and step % export_interval == 0 and step < args.steps:
            export_merged(Path(args.output).with_name(f"{Path(args.output).stem}_eval_step_{step}.pt"), step)
        if step % int(args.save_interval or config.save_interval) == 0:
            save_checkpoint(Path(args.output).with_name(f"{Path(args.output).stem}_step_{step}.pt"), step)
    (export_merged if partial else save_checkpoint)(Path(args.output), args.steps)
    if pdm_pool is not None:
        pdm_pool.close()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output", default="driversi.pt")
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=None, help="save a checkpoint every N steps (default: config.save_interval)")
    parser.add_argument("--scene-weights", default=None, help="DINOv2 weights file (default: config.scene_weights)")
    parser.add_argument("--metric-cache-path", default=None)
    parser.add_argument("--init-payload", default=None, help="initialization payload from scripts/build_init_payload.py, for a fresh run")
    parser.add_argument("--resume", default=None, help="training checkpoint to resume, with its step, stage and optimizer state")
    parser.add_argument("--init-from", default=None,
                        help="checkpoint to start from, weights only (new optimizer, learning-rate schedule and step count)")
    parser.add_argument("--stage", type=int, default=None, help="pre-training stage (default: the resumed checkpoint's stage, else config.stage)")
    parser.add_argument("--train-mode", choices=MODES, default=None,
                        help="train a single mode instead of the stage's mixture; grpo: Flow-GRPO on the policy's LoRA with the "
                             "official PDM reward; evaluator: the evaluator alone, on the frozen policy's SDE candidates")
    parser.add_argument("--batch-size", type=int, default=None, help="scenes per GPU (default: config.batch_size)")
    parser.add_argument("--pdm-workers", type=int, default=16, help="grpo / evaluator: PDM scoring processes per GPU")
    parser.add_argument("--grpo-eta", type=float, default=0.3, help="grpo: SDE noise level of the stochastic action steps")
    parser.add_argument("--grpo-beta", type=float, default=100.0, help="grpo: weight of the anchor to the starting policy")
    parser.add_argument("--grpo-eta-mix", type=float, nargs=2, default=None, metavar=("ETA", "SHARE"),
                        help="grpo: a second SDE noise level ETA and the share of rollouts that use it; the anchor weight is "
                             "rescaled to keep beta x eta constant")
    parser.add_argument("--grpo-sde-steps", type=int, default=GRPO_SDE_STEPS,
                        help="grpo: number of final action steps that are stochastic and carry the log-probabilities and the anchor")
    parser.add_argument("--grpo-shared-noise", action=argparse.BooleanOptionalAction, default=True,
                        help="grpo: start all candidates of a scene from the same initial noise, so that they differ only in the stochastic steps")
    parser.add_argument("--grpo-anchor-weights", type=float, nargs=3, default=list(GRPO_ANCHOR_WEIGHTS), metavar=("DX", "DY", "DH"),
                        help="grpo: anchor weights of dx, dy and dheading")
    parser.add_argument("--grpo-progress-weight", type=float, default=GRPO_PROGRESS_WEIGHT,
                        help="grpo: ego-progress weight w in the reward NC*DAC*(w EP + 5 TTC + 2 C)/(7 + w) (5 = official PDMS)")
    parser.add_argument("--grpo-adv-eps", type=float, default=0.02,
                        help="grpo: reward std at or below which the candidates of a scene count as tied (no policy gradient)")
    parser.add_argument("--grpo-consensus", action="store_true",
                        help="grpo: a positive advantage also requires the evaluator to score the candidate, with its imagined "
                             "future, above the group mean")
    parser.add_argument("--grpo-evaluator-lr", type=float, default=0.0,
                        help="grpo: learning rate for training the evaluator jointly, once per rollout on its candidates "
                             "(0 = frozen)")
    parser.add_argument("--grpo-routed", action="store_true",
                        help="grpo: train each sample only for the roles in its name sample_<roles>_<n>.pkl, with roles from "
                             "policy, evaluator and simulator joined by '-' (e.g. sample_policy-evaluator_12.pkl)")
    parser.add_argument("--grpo-simulator-lora-lr", type=float, default=0.0,
                        help="grpo: learning rate of a simulator LoRA trained on the real futures of the logged actions "
                             "(0 = none; with --grpo-routed, only on samples that list the simulator)")
    parser.add_argument("--grpo-simulator-lora-future-only", action="store_true",
                        help="grpo: apply the simulator LoRA to the imagined future only, not to the current frame; exported "
                             "checkpoints keep it unmerged")
    parser.add_argument("--grpo-lr", type=float, default=GRPO_LR,
                        help="grpo: learning rate of the policy's LoRA")
    parser.add_argument("--evaluator-candidates", type=int, default=EVALUATOR_CANDIDATES,
                        help="evaluator: candidates per scene (one deterministic chain plus SDE chains from the same initial noise)")
    parser.add_argument("--evaluator-sde-steps", type=int, default=7, help="evaluator: number of final action steps that are stochastic")
    parser.add_argument("--evaluator-eta", type=float, default=0.5, help="evaluator: SDE noise level of the candidates")
    parser.add_argument("--evaluator-lr", type=float, default=EVALUATOR_LR, help="evaluator: learning rate")
    parser.add_argument("--evaluator-export-interval", type=int, default=1000,
                        help="evaluator: save a full evaluation checkpoint (<output stem>_eval_step_N.pt) every N updates")
    parser.add_argument("--grpo-export-interval", type=int, default=2500,
                        help="grpo: save a merged evaluation checkpoint (<output stem>_eval_step_N.pt) every N updates")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
