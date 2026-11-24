"""Extract one NPZ per video or frame directory. Run from the repository root."""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
MODEL_DIR = "./checkpoints/sam-3d-body-dinov3"
WILOR_DIR = "./third_party/WiLoR-mini"
WILOR_ASSETS = os.path.abspath(os.path.join(WILOR_DIR, "wilor_mini", "pretrained_models"))
CV_TO_GL = np.diag([1, -1, -1]).astype(np.float32)


def load_models(args, work_dir):
    import torch
    import yaml

    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.abspath(WILOR_DIR))
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from scripts.extract_wilor_hand_pose import WiLorHandPose3dEstimationPipeline
    from tools.build_detector import HumanDetector

    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device="cuda", mhr_path=args.mhr_path)
    detector = HumanDetector(name="vitdet", device="cuda", path=args.detector_path)
    estimator = SAM3DBodyEstimator(model, model_cfg, human_detector=detector)

    hand_options = {}
    if args.hand_model == "anyhand":
        # WiLoR-mini expects fixed filenames. Point a private model directory
        # at the AnyHand checkpoint and reuse the existing detector and MANO.
        model_dir = os.path.join(work_dir, "pretrained_models")
        os.makedirs(model_dir)
        for name in ("detector.pt", "MANO_RIGHT.pkl", "mano_mean_params.npz"):
            os.symlink(os.path.join(WILOR_ASSETS, name), os.path.join(model_dir, name))
        checkpoint = os.path.join(WILOR_ASSETS, "anyhand", "anyhand_wilor.ckpt")
        os.symlink(checkpoint, os.path.join(model_dir, "wilor_final.ckpt"))
        config_path = os.path.join(WILOR_ASSETS, "anyhand", "model_config_wilor.yaml")
        with open(config_path) as f:
            hand_options["focal_length"] = yaml.safe_load(f)["EXTRA"]["FOCAL_LENGTH"]
        hand_options["wilor_pretrained_dir"] = work_dir

    pipe = WiLorHandPose3dEstimationPipeline(
        device=torch.device("cuda"), dtype=torch.float16, verbose=False, **hand_options
    )
    return estimator, pipe


def collect_sequences(args):
    sequences = {}
    input_folder = args.image_folder or args.video_folder
    extensions = IMAGE_EXTENSIONS if args.image_folder else VIDEO_EXTENSIONS
    for folder, _, files in os.walk(input_folder):
        names = sorted(name for name in files if os.path.splitext(name)[1].lower() in extensions)
        if not names:
            continue
        rel_dir = os.path.relpath(folder, input_folder)
        if args.image_folder:
            video_name = os.path.basename(os.path.abspath(folder)) if rel_dir == "." else rel_dir
            if video_name in sequences:
                raise ValueError(f"Duplicate sequence name: {video_name}")
            sequences[video_name] = (folder, names)
        else:
            for name in names:
                video_path = os.path.join(folder, name)
                video_name = os.path.splitext(os.path.relpath(video_path, input_folder))[0]
                if video_name in sequences:
                    raise ValueError(f"Duplicate sequence name: {video_name}")
                sequences[video_name] = (video_path, [])
    return sorted(sequences.items())


def read_frames(path, image_names):
    if image_names:
        for frame_idx, name in enumerate(image_names):
            yield frame_idx, name, cv2.imread(os.path.join(path, name))
        return

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video: {path}")
        frame_idx = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            yield frame_idx, str(frame_idx), image
            frame_idx += 1
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected > 0 and frame_idx != expected:
            raise OSError(f"{path}: decoded {frame_idx} of {expected} reported frames")
    finally:
        cap.release()


def prefetch_frames(frames, reader):
    future = reader.submit(next, frames, None)
    try:
        frame = future.result()
        while frame is not None:
            future = reader.submit(next, frames, None)
            yield frame
            frame = future.result()
    finally:
        if not future.cancel():
            future.result()
        frames.close()


def process_video(path, image_names, output_path, signature, estimator, pipe, reader, args):
    bodies, hands = [], []
    stream = prefetch_frames(read_frames(path, image_names), reader)
    try:
        for index, name, image in stream:
            if image is None:
                raise OSError(f"Cannot read frame {name} from {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            try:
                people = estimator.process_one_image(
                    image, bbox_thr=args.bbox_thresh, nms_thr=args.nms_thresh,
                    use_mask=False, inference_type="full",
                )
                detections = pipe.predict(image)
                if args.hand_coords == "opengl":
                    for hand in detections:
                        pred = hand["wilor_preds"]
                        wrist = pred["global_orient"]
                        rotation = CV_TO_GL @ R.from_rotvec(wrist.reshape(3)).as_matrix()
                        pred["global_orient"] = R.from_matrix(rotation).as_rotvec().reshape(wrist.shape).astype(wrist.dtype)
            except Exception as e:
                raise RuntimeError(f"Frame {index} ({name}): {e}") from e
            bodies.append(people[0] if people else None)
            hands.append(detections)
    finally:
        stream.close()
    if not bodies:
        raise ValueError(f"No frames in {path}")

    metadata = {"hand_model": args.hand_model, "wrist_coords": args.hand_coords, "signature": signature}
    if image_names:
        metadata["frame_names"] = image_names
    # Each element is one frame, even when every frame has the same number of hands.
    hand_frames = np.empty(len(hands), dtype=object)
    for index, detections in enumerate(hands):
        hand_frames[index] = detections

    parent = os.path.dirname(output_path)
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        tmp_output = os.path.join(tmp, "result.npz")
        np.savez(tmp_output, sam_3d_body=np.asarray(bodies, dtype=object),
                 wilor=hand_frames, metadata=json.dumps(metadata, ensure_ascii=False))
        os.replace(tmp_output, output_path)


def file_signature(paths):
    digest = hashlib.sha256()
    for path in paths:
        stat = os.stat(path)
        digest.update(json.dumps([os.path.abspath(path), stat.st_size, stat.st_mtime_ns]).encode())
    return digest.hexdigest()


def extraction_settings(args):
    paths = [
        args.checkpoint_path, os.path.join(os.path.dirname(args.checkpoint_path), "model_config.yaml"),
        args.mhr_path, os.path.join(args.detector_path, "model_final_f05665.pkl"),
        os.path.join(WILOR_ASSETS, "detector.pt"), os.path.join(WILOR_ASSETS, "MANO_RIGHT.pkl"),
        os.path.join(WILOR_ASSETS, "mano_mean_params.npz"),
    ]
    if args.hand_model == "anyhand":
        paths += [os.path.join(WILOR_ASSETS, "anyhand", name)
                  for name in ("anyhand_wilor.ckpt", "model_config_wilor.yaml")]
    else:
        paths.append(os.path.join(WILOR_ASSETS, "wilor_final.ckpt"))
    with open(__file__, "rb") as f:
        code_hash = hashlib.sha256(f.read()).hexdigest()
    return {
        "weights": file_signature(paths), "code": code_hash, "hand_model": args.hand_model,
        "hand_coords": args.hand_coords, "bbox_thresh": args.bbox_thresh, "nms_thresh": args.nms_thresh,
        "momentum_env": os.environ.get("MOMENTUM_ENABLED"),
    }


def run_shard(args, sequences, settings, gpu):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    cv2.setNumThreads(1)
    models = None
    num_done = num_skipped = num_failed = 0
    with tempfile.TemporaryDirectory() as work_dir, ThreadPoolExecutor(max_workers=1) as reader:
        for video_name, (path, image_names) in tqdm(sequences, desc=f"GPU {gpu or 'visible'}"):
            output_path = os.path.join(args.output_folder, video_name + ".npz")
            try:
                paths = (os.path.join(path, name) for name in image_names) if image_names else [path]
                signature = hashlib.sha256(json.dumps([settings, file_signature(paths)]).encode()).hexdigest()
                if os.path.exists(output_path):
                    with np.load(output_path) as data:
                        if json.loads(data["metadata"].item())["signature"] == signature:
                            num_skipped += 1
                            continue
                    raise ValueError("Input or settings changed. Select a new output folder.")
            except Exception as e:
                print(f"Failed to check {video_name}: {e}", file=sys.stderr)
                num_failed += 1
                continue
            if models is None:
                models = load_models(args, work_dir)
            try:
                process_video(path, image_names, output_path, signature, *models, reader, args)
                num_done += 1
            except Exception as e:
                print(f"Failed to extract {video_name}: {e}", file=sys.stderr)
                num_failed += 1
    print(f"Done: {num_done} sequences, skipped: {num_skipped}, failed: {num_failed}.")
    if num_failed:
        raise SystemExit(1)


def main(args):
    args.output_folder = os.path.abspath(args.output_folder)
    input_folder = os.path.abspath(args.image_folder or args.video_folder)
    if not os.path.isdir(input_folder) or os.path.commonpath([args.output_folder, input_folder]) == input_folder:
        raise ValueError("Use an existing input folder and place output outside it.")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard ID or shard count.")

    sequences = collect_sequences(args)
    if not sequences:
        raise ValueError(f"No input sequences in {input_folder}")
    total = len(sequences)
    shard_size = (total + args.num_shards - 1) // args.num_shards
    start = shard_size * args.shard_id
    sequences = sequences[start:start + shard_size]
    print(f"Processing part {args.shard_id + 1}/{args.num_shards}: {len(sequences)} of {total} sequences.")
    if not sequences:
        return
    settings = extraction_settings(args)
    if not args.gpus:
        run_shard(args, sequences, settings, None)
        return

    gpu_ids = [int(item) for item in args.gpus.split(",")]
    if min(gpu_ids) < 0 or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpus must contain distinct nonnegative indices.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_devices = visible.split(",") if visible is not None else None
    processes = []
    ctx = multiprocessing.get_context("spawn")
    for idx, gpu_id in enumerate(gpu_ids[:len(sequences)]):
        gpu = str(gpu_id) if gpu_devices is None else gpu_devices[gpu_id]
        process = ctx.Process(target=run_shard, args=(args, sequences[idx::len(gpu_ids)], settings, gpu))
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
    if any(process.exitcode != 0 for process in processes):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract SAM 3D Body and WiLoR hand parameters")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image_folder", type=str, help="Root of the extracted frame directories")
    inputs.add_argument("--video_folder", type=str, help="Root of the input videos")
    parser.add_argument("--output_folder", required=True, type=str, help="Output directory")
    parser.add_argument("--checkpoint_path", default=os.path.join(MODEL_DIR, "model.ckpt"))
    parser.add_argument("--mhr_path", default=os.path.join(MODEL_DIR, "assets", "mhr_model.pt"))
    parser.add_argument("--detector_path", default="./checkpoints/ViTDet")
    parser.add_argument("--bbox_thresh", type=float, default=0.8)
    parser.add_argument("--nms_thresh", type=float, default=0.3)
    parser.add_argument("--hand_model", choices=["wilor", "anyhand"], default="wilor")
    parser.add_argument("--hand_coords", choices=["opengl", "opencv"], default="opengl",
                        help="Coordinate system of the global wrist rotation")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--gpus", type=str, default="", help="Optional visible GPU indices, e.g. 0,1,2,3")
    args = parser.parse_args()
    main(args)
