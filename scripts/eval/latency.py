import argparse
import gc
import statistics
import time

import numpy as np
import torch


@torch.no_grad()
def best_of(policy, requests: list[dict], n: int, sde: tuple[int, float] = (7, 0.5)) -> np.ndarray:
    from hugsim.policy import SEED
    from src.navsim.stages import rollout_candidates

    observation, conditions = policy._encode(requests)
    torch.manual_seed(SEED)
    candidates = rollout_candidates(
        policy.model, observation, conditions, n, policy.action_scheduler, policy.video_scheduler,
        video_shape=(observation.shape[1], 1, *observation.shape[3:]), seed=SEED, sde=sde,
        action_steps=policy.config.action_num_inference_steps, video_steps=policy.config.video_num_inference_steps,
    )
    chosen = candidates["utility"].argmax(dim=1)
    action = candidates["action"][torch.arange(len(requests), device=chosen.device), chosen]
    return policy._trajectories(action[:, None], (len(requests), 1, 8, 3))[:, 0]


def measure(checkpoint: str, n: int, warm: int, iters: int, hw: tuple) -> dict:
    from hugsim.adapter import Episode
    from hugsim.policy import HugsimPolicy
    from hugsim.wire import CAMERAS

    torch.cuda.reset_peak_memory_stats()
    policy = HugsimPolicy(checkpoint)
    plan = policy.predict_batch if n == 1 else lambda requests: best_of(policy, requests, n)
    params = sum(p.numel() for p in policy.model.parameters())
    rng = np.random.default_rng(0)
    rgb = {name: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for name in CAMERAS.values()}
    episode = Episode(ego_inputs="acc0")
    pre, net = [], []
    for i in range(warm + iters):
        info = {"timestamp": 0.25 * i, "ego_box": [1.25 * i, 0.0, 0.0, 1.9, 4.8, 1.6, 0.0], "ego_velo": 5.0,
                "accelerate": 0.0, "ego_steer": 0.0, "command": 2}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        request = episode.request(rgb, info)
        t1 = time.perf_counter()
        plan([request])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= warm:
            pre.append(1e3 * (t1 - t0))
            net.append(1e3 * (t2 - t1))
    peak = torch.cuda.max_memory_allocated() / 2**30
    del policy
    gc.collect()
    torch.cuda.empty_cache()
    total = [a + b for a, b in zip(pre, net)]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": n, "params": params, "peak_gib": peak, "pre_ms": statistics.mean(pre), "net_ms": statistics.mean(net),
            "total_ms": statistics.mean(total), "p50": q(total, 0.5), "p90": q(total, 0.9)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--hw", type=int, nargs=2, default=(1080, 1920), help="height and width of the raw camera images")
    args = parser.parse_args()
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, {args.checkpoint}")
    rows = [measure(args.checkpoint, n, args.warm, args.iters, tuple(args.hw)) for n in (1, 8)]
    print(f"model parameters (all experts, without VAE / text / scene encoders): {rows[0]['params'] / 1e9:.2f} B")
    print(f"{'':10s} {'preprocess':>10s} {'model':>9s} {'total':>9s} {'p50':>8s} {'p90':>8s} {'peak mem':>9s}  (ms per plan, batch 1)")
    for row, name in zip(rows, ("N=1", "best-of-8")):
        print(f"{name:10s} {row['pre_ms']:10.1f} {row['net_ms']:9.1f} {row['total_ms']:9.1f} {row['p50']:8.1f} {row['p90']:8.1f} "
              f"{row['peak_gib']:7.1f} G")


if __name__ == "__main__":
    main()
