from __future__ import annotations

import argparse
import logging
import os
import socket
import time
import traceback

from . import wire

EGO_INPUTS = ("real", "acc0")


def serve_episode(conn: socket.socket, agent: str, plan_step, healthy=lambda: True) -> None:

    hello = wire.recv(conn)
    if hello.get("agent") != agent:
        wire.send(conn, {"error": f"this server runs {agent}, not {hello.get('agent')}"})
        return
    wire.send(conn, {"ok": True})
    steps, start = 0, time.monotonic()
    while True:
        try:
            rgb, info = wire.recv(conn)
        except (EOFError, OSError):
            break
        try:
            reply = plan_step(rgb, info)
        except Exception:
            reply = {"error": traceback.format_exc()}
            print(f"[driversi-hugsim] {hello.get('episode')} step {steps} raised:\n{reply['error']}", flush=True)
            if not healthy():
                print("[driversi-hugsim] the GPU is unusable: exiting without an answer", flush=True)
                os._exit(1)
        try:
            wire.send(conn, reply)
        except OSError:
            break
        steps += 1
    print(f"[driversi-hugsim] {hello.get('episode')}: {steps} steps, "
          f"{(time.monotonic() - start) / max(steps, 1):.2f} s per step", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help="agent name of the HUGSIM episodes (set by hugsim/run_hugsim.sh)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sockets", required=True, help="directory of the server sockets (named by hugsim/wire.py)")
    parser.add_argument("--slot", type=int, required=True, help="index of this server among the servers on its GPU")
    parser.add_argument("--scene-weights", default=None, help="DINOv2 weights file (default: config.scene_weights)")
    parser.add_argument("--ego-inputs", choices=EGO_INPUTS, default="acc0", help="ego-state inputs of hugsim/adapter.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    import cv2
    import torch

    from .adapter import Episode, to_plan
    from .policy import HugsimPolicy

    policy = HugsimPolicy(args.checkpoint, scene_weights=args.scene_weights)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    def cuda_healthy() -> bool:
        try:
            torch.cuda.synchronize()
        except Exception:
            traceback.print_exc()
            return False
        return True

    path = wire.server_socket(args.sockets, wire.this_gpu(), args.slot)
    if os.path.exists(path):
        os.unlink(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    print(f"[driversi-hugsim] {args.agent} ready on {path}", flush=True)

    def plan_step(episode, rgb, info):
        return to_plan(policy.predict_batch([episode.request(rgb, info)])[0])

    while True:
        conn, _ = listener.accept()
        with conn:
            episode = Episode(ego_inputs=args.ego_inputs)
            try:
                serve_episode(conn, args.agent, lambda rgb, info: plan_step(episode, rgb, info), cuda_healthy)
            except Exception:
                print(f"[driversi-hugsim] connection failed:\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
