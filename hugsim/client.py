import argparse
import fcntl
import glob
import os
import socket
import sys
import time

sys.path.insert(0, os.environ["HUGSIM_GARAGE"])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.client import serve

from hugsim import wire


def claim_server(directory: str, gpu: str, timeout_s: float = 600.0):

    deadline = time.monotonic() + timeout_s
    while True:
        paths = sorted(glob.glob(wire.server_socket(directory, gpu, "*")))
        if not paths:
            raise FileNotFoundError(f"no DriveRSI server for GPU {gpu} in {directory}")
        busy = False
        for path in paths:
            lock = open(path[: -len(".sock")] + ".lock", "w")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                busy = True
                continue
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(path)
            except OSError:
                sock.close()
                lock.close()
                continue
            return sock, lock
        if not busy:
            raise ConnectionRefusedError(f"every DriveRSI server for GPU {gpu} in {directory} is gone")
        if time.monotonic() > deadline:
            raise TimeoutError(f"no free DriveRSI server for GPU {gpu} in {directory}")
        time.sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    agent = os.environ["DRIVERSI_HUGSIM_AGENT"]
    sock, _lock = claim_server(os.environ["DRIVERSI_HUGSIM_SOCKETS"], wire.this_gpu())
    wire.send(sock, {"agent": agent, "episode": args.episode})
    reply = wire.recv(sock)
    if "error" in reply:
        sys.exit(f"[{agent}] {reply['error']}")

    def step(obs, info):
        try:
            wire.send(sock, ({name: obs["rgb"][name] for name in wire.CAMERAS.values()}, {key: info[key] for key in wire.INFO_KEYS}))
            plan = wire.recv(sock)
        except (EOFError, OSError) as error:
            raise SystemExit(f"[{agent}] lost the DriveRSI server: {error!r}")
        if isinstance(plan, dict):
            raise RuntimeError(plan["error"])
        return plan

    serve(args.episode, step, on_done=None, name=agent)


if __name__ == "__main__":
    main()
