import argparse
import logging
import multiprocessing as mp
import os
import pickle
import sys
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("OPENSCENE_DATA_ROOT", "./data/navsim_workspace/dataset")
os.environ.setdefault(
    "NUPLAN_MAPS_ROOT", os.path.join(os.environ["OPENSCENE_DATA_ROOT"], "maps")
)
os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")

from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SceneFilter, SensorConfig
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import SemanticMapLayer
from src.modules.scene_encoder.preprocess import CAMERA_ORDER, resize_scene_image
from src.utils.navsim_images import downsample_front_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_WORKER_PROCESSOR = None


def render_bev_map(map_api, ego_pose, radius=80):
    ego_state = StateSE2(ego_pose[0], ego_pose[1], ego_pose[2])

    polyline_layers = [
        SemanticMapLayer.LANE,
        SemanticMapLayer.LANE_CONNECTOR,
    ]

    map_object_dict = map_api.get_proximal_map_objects(
        point=ego_state.point,
        radius=radius,
        layers=polyline_layers,
    )

    bev_lanes = []
    for layer in polyline_layers:
        for map_object in map_object_dict[layer]:
            if hasattr(map_object, "baseline_path"):
                linestring = map_object.baseline_path.linestring
                path = np.array(linestring.coords)

                local_x = path[:, 0] - ego_pose[0]
                local_y = path[:, 1] - ego_pose[1]

                cos_h = np.cos(-ego_pose[2])
                sin_h = np.sin(-ego_pose[2])
                rotated_x = local_x * cos_h - local_y * sin_h
                rotated_y = local_x * sin_h + local_y * cos_h

                bev_lanes.append(np.stack([rotated_x, rotated_y], axis=1))

    return bev_lanes


class NavSimDataProcessor:

    def __init__(
        self,
        navsim_log_path: str,
        sensor_blobs_path: str,
        output_path: str,
        scene_filter_config_path: Optional[str] = None,
        num_history_frames: int = 4,
        num_future_frames: int = 10,
        synthetic_scenes_path: Optional[str] = None,
        synthetic_sensor_blobs_path: Optional[str] = None,
        image_paths: bool = False,
    ):
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.sensor_blobs_path = Path(sensor_blobs_path)
        self.image_paths = image_paths
        self.synthetic_scenes_path = Path(synthetic_scenes_path) if synthetic_scenes_path else None
        self.synthetic_sensor_blobs_path = Path(synthetic_sensor_blobs_path) if synthetic_sensor_blobs_path else None

        log_names = None
        tokens = None
        frame_interval = 1
        has_route = True
        include_synthetic_scenes = False
        synthetic_scene_tokens = None
        reactive_synthetic_initial_tokens = None
        non_reactive_synthetic_initial_tokens = None

        if scene_filter_config_path:
            with open(scene_filter_config_path, "r") as f:
                config = yaml.safe_load(f)
                log_names = config.get("log_names", None)
                tokens = config.get("tokens", None)
                frame_interval = config.get("frame_interval", 1)
                has_route = config.get("has_route", True)
                include_synthetic_scenes = config.get("include_synthetic_scenes", False)
                synthetic_scene_tokens = config.get("synthetic_scene_tokens", None)
                reactive_synthetic_initial_tokens = config.get("reactive_synthetic_initial_tokens", None)
                non_reactive_synthetic_initial_tokens = config.get("non_reactive_synthetic_initial_tokens", None)

                num_history_frames = config.get(
                    "num_history_frames", num_history_frames
                )
                num_future_frames = config.get("num_future_frames", num_future_frames)
                logger.info(
                    "Loaded scene filter: %d log_names, %d tokens",
                    len(log_names) if log_names else 0,
                    len(tokens) if tokens else 0,
                )

        if include_synthetic_scenes:
            if self.synthetic_scenes_path is None:
                raise ValueError("scene_filter requires synthetic scenes, but synthetic_scenes_path is None")
            if self.synthetic_sensor_blobs_path is None:
                raise ValueError("scene_filter requires synthetic scenes, but synthetic_sensor_blobs_path is None")

        current_frame_ids = [num_history_frames - 1]
        sensor_config = SensorConfig.build_no_sensors() if image_paths else SensorConfig(
            cam_f0=True,
            cam_l0=current_frame_ids,
            cam_l1=False,
            cam_l2=False,
            cam_r0=current_frame_ids,
            cam_r1=False,
            cam_r2=False,
            cam_b0=current_frame_ids,
            lidar_pc=False,
        )

        scene_filter = SceneFilter(
            num_history_frames=num_history_frames,
            num_future_frames=num_future_frames,
            frame_interval=frame_interval,
            has_route=has_route,
            log_names=log_names,
            tokens=tokens,
            include_synthetic_scenes=include_synthetic_scenes,
            synthetic_scene_tokens=synthetic_scene_tokens,
            reactive_synthetic_initial_tokens=reactive_synthetic_initial_tokens,
            non_reactive_synthetic_initial_tokens=non_reactive_synthetic_initial_tokens,
        )

        self.scene_loader = SceneLoader(
            data_path=Path(navsim_log_path),
            original_sensor_path=self.sensor_blobs_path,
            synthetic_sensor_path=self.synthetic_sensor_blobs_path,
            synthetic_scenes_path=self.synthetic_scenes_path,
            scene_filter=scene_filter,
            sensor_config=sensor_config,
        )

        logger.info("Loaded %d scenes", len(self.scene_loader))

        self.num_history_frames = num_history_frames
        self.num_future_frames = num_future_frames

    def process_scene(self, token: str) -> Dict:
        scene = self.scene_loader.get_scene_from_token(token)
        current_idx = self.num_history_frames - 1

        scene_metadata = scene.scene_metadata
        is_synthetic = (
            getattr(scene_metadata, "num_future_frames", self.num_future_frames) == 0
            or getattr(scene_metadata, "corresponding_original_scene", None) is not None
            or len(str(token)) == 17
        )

        front_ids = [
            frame_idx
            for frame_idx in range(current_idx, current_idx + 1 + self.num_future_frames)
            if frame_idx < len(scene.frames)
        ]
        if len(front_ids) == 0:
            raise ValueError(f"No camera images found for scene token {token}")
        front_ids += [front_ids[-1]] * (1 + self.num_future_frames - len(front_ids))

        history_traj = scene.get_history_trajectory()
        history_poses = history_traj.poses

        current_frame = scene.frames[current_idx]
        if self.image_paths:
            if token in self.scene_loader.synthetic_scenes:
                with open(self.scene_loader.synthetic_scenes[token][0], "rb") as f:
                    frame_cams = [frame["camera_dict"] for frame in pickle.load(f)["frames"]]
                sensor_root, key = self.synthetic_sensor_blobs_path, str.lower
            else:
                frame_cams = [frame["cams"] for frame in self.scene_loader.scene_frames_dicts[token]]
                sensor_root, key = self.sensor_blobs_path, str.upper
            current_cams = frame_cams[current_idx]
            image_fields = {
                "image_paths": [str(frame_cams[frame_idx][key("cam_f0")]["data_path"]) for frame_idx in front_ids],
                "scene_image_paths": [str(current_cams[key(camera_name)]["data_path"]) for camera_name in CAMERA_ORDER],
                "sensor_blobs_path": str(sensor_root),
            }
            camera_params = {
                "intrinsics": current_cams[key("cam_f0")]["cam_intrinsic"],
                "sensor2lidar_rotation": current_cams[key("cam_f0")]["sensor2lidar_rotation"],
                "sensor2lidar_translation": current_cams[key("cam_f0")]["sensor2lidar_translation"],
            }
        else:
            scene_images = []
            for camera_name in CAMERA_ORDER:
                camera = getattr(current_frame.cameras, camera_name)
                if camera is None or camera.image is None:
                    raise ValueError(f"Missing {camera_name} image for scene token {token}")
                scene_images.append(resize_scene_image(camera.image))
            image_fields = {
                "images": np.stack(
                    [downsample_front_image(scene.frames[frame_idx].cameras.cam_f0.image) for frame_idx in front_ids]
                ),
                "scene_images": np.stack(scene_images, axis=0),
            }
            cam_f0 = current_frame.cameras.cam_f0
            camera_params = {
                "intrinsics": cam_f0.intrinsics,
                "sensor2lidar_rotation": cam_f0.sensor2lidar_rotation,
                "sensor2lidar_translation": cam_f0.sensor2lidar_translation,
            }
        current_ego = current_frame.ego_status
        ego_status = {
            "pose": current_ego.ego_pose,
            "velocity": current_ego.ego_velocity,
            "acceleration": current_ego.ego_acceleration,
            "driving_command": current_ego.driving_command,
        }

        future_ego_data = []

        if is_synthetic:
            zero_pose = np.zeros(3, dtype=np.float32)
            zero_velocity = np.zeros(2, dtype=np.float32)
            zero_acceleration = np.zeros(2, dtype=np.float32)

            for _ in range(self.num_future_frames):
                future_ego_data.append(
                    {
                        "pose": zero_pose.copy(),
                        "velocity": zero_velocity.copy(),
                        "acceleration": zero_acceleration.copy(),
                    }
                )
        else:
            future_traj = scene.get_future_trajectory()
            future_poses = future_traj.poses

            for i, frame_idx in enumerate(
                range(current_idx + 1, current_idx + 1 + self.num_future_frames)
            ):
                if frame_idx < len(scene.frames):
                    frame = scene.frames[frame_idx]
                    ego = frame.ego_status
                    future_ego_data.append(
                        {
                            "pose": future_poses[i],
                            "velocity": ego.ego_velocity,
                            "acceleration": ego.ego_acceleration,
                        }
                    )

        annotations = current_frame.annotations
        agent_boxes = {
            "boxes": annotations.boxes,
            "names": annotations.names,
            "velocity_3d": annotations.velocity_3d,
        }

        bev_map = render_bev_map(scene.map_api, ego_status["pose"], radius=80)

        return {
            **image_fields,
            "history_poses": history_poses,
            "ego_status": ego_status,
            "future_trajectory": future_ego_data,
            "agent_boxes": agent_boxes,
            "bev_map": bev_map,
            "camera_params": camera_params,
            "map_name": scene.scene_metadata.map_name,
            "metadata": {
                "scene_token": token,
                "log_name": scene.scene_metadata.log_name,
                "map_name": scene.scene_metadata.map_name,
            },
            "prompt": "autonomous driving",
        }

    def process_and_save(self, sample_idx: int, token: str) -> Path:
        sample = self.process_scene(token)
        sample_file = self.output_path / f"sample_{sample_idx:06d}.pkl"
        with open(sample_file, "wb") as f:
            pickle.dump(sample, f)
        return sample_file


def _init_worker(
    navsim_log_path: str,
    sensor_blobs_path: str,
    output_path: str,
    scene_filter_config_path: Optional[str],
    num_history_frames: int,
    num_future_frames: int,
    synthetic_scenes_path: Optional[str],
    synthetic_sensor_blobs_path: Optional[str],
    image_paths: bool,
):
    global _WORKER_PROCESSOR
    _WORKER_PROCESSOR = NavSimDataProcessor(
        navsim_log_path=navsim_log_path,
        sensor_blobs_path=sensor_blobs_path,
        output_path=output_path,
        scene_filter_config_path=scene_filter_config_path,
        num_history_frames=num_history_frames,
        num_future_frames=num_future_frames,
        synthetic_scenes_path=synthetic_scenes_path,
        synthetic_sensor_blobs_path=synthetic_sensor_blobs_path,
        image_paths=image_paths,
    )


def _process_one(task: Tuple[int, str]):
    global _WORKER_PROCESSOR
    sample_idx, token = task
    try:
        sample_file = _WORKER_PROCESSOR.process_and_save(sample_idx, token)
        return {
            "ok": True,
            "sample_idx": sample_idx,
            "token": token,
            "sample_file": str(sample_file),
        }
    except Exception as exc:
        return {
            "ok": False,
            "sample_idx": sample_idx,
            "token": token,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def process_all_parallel(
    navsim_log_path: str,
    sensor_blobs_path: str,
    output_path: str,
    max_scenes: Optional[int] = None,
    scene_filter_config_path: Optional[str] = None,
    num_history_frames: int = 4,
    num_future_frames: int = 10,
    num_workers: Optional[int] = None,
    chunksize: int = 1,
    synthetic_scenes_path: Optional[str] = None,
    synthetic_sensor_blobs_path: Optional[str] = None,
    image_paths: bool = False,
):
    processor = NavSimDataProcessor(
        navsim_log_path=navsim_log_path,
        sensor_blobs_path=sensor_blobs_path,
        output_path=output_path,
        scene_filter_config_path=scene_filter_config_path,
        num_history_frames=num_history_frames,
        num_future_frames=num_future_frames,
        synthetic_scenes_path=synthetic_scenes_path,
        synthetic_sensor_blobs_path=synthetic_sensor_blobs_path,
        image_paths=image_paths,
    )

    tokens = (
        processor.scene_loader.tokens[:max_scenes]
        if max_scenes
        else processor.scene_loader.tokens
    )
    tasks = list(enumerate(tokens))

    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    num_workers = max(1, num_workers)
    chunksize = max(1, chunksize)

    logger.info(
        "Start multiprocessing with %d workers for %d scenes",
        num_workers,
        len(tasks),
    )

    num_processed = 0
    num_failed = 0
    failed_tokens = []

    if num_workers == 1:
        logger.info("num_workers=1, falling back to single-process execution")
        for sample_idx, token in tqdm(tasks, total=len(tasks), desc="Processing scenes"):
            try:
                processor.process_and_save(sample_idx, token)
                num_processed += 1
            except Exception as exc:
                num_failed += 1
                failed_tokens.append(token)
                logger.error(
                    "Failed to process token %s (sample_%06d): %s",
                    token,
                    sample_idx,
                    str(exc),
                )
                logger.error(traceback.format_exc())
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=num_workers,
            initializer=_init_worker,
            initargs=(
                navsim_log_path,
                sensor_blobs_path,
                output_path,
                scene_filter_config_path,
                num_history_frames,
                num_future_frames,
                synthetic_scenes_path,
                synthetic_sensor_blobs_path,
                image_paths,
            ),
        ) as pool:
            for result in tqdm(
                pool.imap_unordered(_process_one, tasks, chunksize=chunksize),
                total=len(tasks),
                desc="Processing scenes",
            ):
                if result["ok"]:
                    num_processed += 1
                else:
                    num_failed += 1
                    failed_tokens.append(result["token"])
                    logger.error(
                        "Failed to process token %s (sample_%06d): %s",
                        result["token"],
                        result["sample_idx"],
                        result["error"],
                    )
                    logger.error(result["traceback"])

    logger.info("Finished: %d processed, %d failed", num_processed, num_failed)

    output_dir = Path(output_path)
    metadata_file = output_dir / "metadata.txt"
    with open(metadata_file, "w") as f:
        f.write(f"Total samples: {num_processed}\n")
        f.write(f"Failed samples: {num_failed}\n")
        f.write(f"Num history frames: {processor.num_history_frames}\n")
        f.write(f"Num future frames: {processor.num_future_frames}\n")
        f.write(f"Num workers: {num_workers}\n")
        f.write(f"Chunksize: {chunksize}\n")
        f.write(f"Image paths: {image_paths}\n")

    if failed_tokens:
        failed_file = output_dir / "failed_tokens.txt"
        with open(failed_file, "w") as f:
            for token in failed_tokens:
                f.write(f"{token}\n")


def main():
    data_root = os.environ["OPENSCENE_DATA_ROOT"]
    scene_filter_dir = os.path.join(
        REPO_ROOT,
        "navsim/planning/script/config/common/train_test_split/scene_filter",
    )

    parser = argparse.ArgumentParser(
        description="Extract per-scene pkl samples from the raw NavSim dataset"
    )
    parser.add_argument(
        "--navsim-log-path",
        type=str,
        default=os.path.join(data_root, "navsim_logs/trainval"),
        help="NAVSIM log folder",
    )
    parser.add_argument(
        "--sensor-blobs-path",
        type=str,
        default=os.path.join(data_root, "sensor_blobs/trainval"),
        help="sensor blob folder",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="./data/navsim/trainval",
        help="output folder for the processed samples",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="maximum number of scenes to process (for debugging)",
    )
    parser.add_argument(
        "--scene-filter-config",
        type=str,
        default=os.path.join(scene_filter_dir, "navtrain.yaml"),
        help="scene filter yaml (navtest.yaml for the test split)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="number of worker processes (default: cpu_count() - 1)",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=1,
        help="chunk size for pool.imap_unordered",
    )
    parser.add_argument(
        "--synthetic-scenes-path",
        type=str,
        default=None,
        help="folder of synthetic scene pickles (navhard, SimScale)",
    )
    parser.add_argument(
        "--synthetic-sensor-blobs-path",
        type=str,
        default=None,
        help="folder of synthetic sensor blobs (navhard, SimScale)",
    )
    parser.add_argument(
        "--image-paths",
        action="store_true",
        help="store image paths instead of pixels (also for synthetic scenes); the dataset decodes them on the fly",
    )
    args = parser.parse_args()

    process_all_parallel(
        navsim_log_path=args.navsim_log_path,
        sensor_blobs_path=args.sensor_blobs_path,
        output_path=args.output_path,
        max_scenes=args.max_scenes,
        scene_filter_config_path=args.scene_filter_config,
        num_workers=args.num_workers,
        chunksize=args.chunksize,
        synthetic_scenes_path=args.synthetic_scenes_path,
        synthetic_sensor_blobs_path=args.synthetic_sensor_blobs_path,
        image_paths=args.image_paths,
    )


if __name__ == "__main__":
    main()
