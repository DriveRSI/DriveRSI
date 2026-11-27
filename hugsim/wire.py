import os
import pickle
import struct

CAMERAS = {"cam_f0": "CAM_FRONT", "cam_b0": "CAM_BACK", "cam_l0": "CAM_FRONT_LEFT", "cam_r0": "CAM_FRONT_RIGHT"}
INFO_KEYS = ("timestamp", "ego_box", "ego_velo", "accelerate", "ego_steer", "command")
_HEADER = struct.Struct("!Q")


def send(sock, obj) -> None:
    data = pickle.dumps(obj, protocol=5)
    sock.sendall(_HEADER.pack(len(data)) + data)


def _read(sock, size: int) -> bytes:
    chunks = []
    while size:
        chunk = sock.recv(min(size, 1 << 22))
        if not chunk:
            raise EOFError("the peer closed the connection")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def recv(sock):

    (size,) = _HEADER.unpack(_read(sock, _HEADER.size))
    return pickle.loads(_read(sock, size))


def this_gpu() -> str:

    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


def server_socket(directory: str, gpu: str, slot) -> str:

    return os.path.join(directory, f"gpu{gpu}_slot{slot}.sock")
