"""Convert v2 extraction results to one SMPL-X parameter archive per video."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
CONVERSION_DIR = ROOT / "tools" / "mhr_smpl_conversion"
sys.path.insert(0, str(ROOT))
from scripts.fuse_sam3d_body_wilor_hand_pose import compute_global_rotation

CV_TO_GL = np.diag([1, -1, -1]).astype(np.float32)
PARAM_DIMS = {
    "global_orient": 3, "transl": 3, "body_pose": 63, "betas": 10,
    "left_hand_pose": 45, "right_hand_pose": 45, "expression": 10,
    "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3,
}


def load_models(args):
    import torch
    import smplx

    sys.path.insert(0, str(CONVERSION_DIR))
    from conversion import Conversion
    from mhr.mhr import MHR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smplx.SMPLX(model_path=str(args.smplx), gender="neutral", use_pca=False,
                        flat_hand_mean=True).to(device)
    converter = Conversion(mhr_model=MHR.from_files(lod=1, device=device), smpl_model=model,
                           method="pytorch", batch_size=args.batch_size)
    # Rest pelvis as a function of betas, equivalent to joint 0 of the neutral pose.
    weights = model.J_regressor[0]
    pelvis = (weights @ model.v_template).detach().cpu().numpy()
    pelvis_dirs = torch.einsum("v,vck->kc", weights, model.shapedirs).detach().cpu().numpy()
    return converter, pelvis, pelvis_dirs


def select_hand(detections, is_right, body):
    candidates = [hand for hand in detections if bool(hand["is_right"]) == is_right]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None

    box = body["rhand_bbox" if is_right else "lhand_bbox"]
    boxes = np.asarray([hand["hand_bbox"] for hand in candidates])
    overlap = np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])
    intersection = np.maximum(overlap, 0).prod(axis=1)
    if not intersection.any():
        return None
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    iou = intersection / (area + (box[2:] - box[:2]).prod() - intersection)
    return candidates[iou.argmax()]


def fuse_hands(params, bodies, hands, valid, wrist_coords, coords):
    for i in np.flatnonzero(valid):
        body_pose = params["body_pose"][i].reshape(21, 3)
        pose = np.vstack([params["global_orient"][i], body_pose])
        for side, elbow, wrist in (("left", 18, 19), ("right", 19, 20)):
            hand = select_hand(hands[i], side == "right", bodies[i])
            if hand is None:
                continue
            pred = hand["wilor_preds"]
            wrist_rot = R.from_rotvec(pred["global_orient"].reshape(3)).as_matrix()
            if wrist_coords != coords:
                wrist_rot = CV_TO_GL @ wrist_rot
            elbow_rot = compute_global_rotation(pose, elbow)
            body_pose[wrist] = R.from_matrix(elbow_rot.T @ wrist_rot).as_rotvec()
            params[f"{side}_hand_pose"][i] = pred["hand_pose"].reshape(45)


def convert_video(data, metadata, models, args):
    bodies = data["sam_3d_body"]
    valid = np.array([body is not None for body in bodies], dtype=bool)
    n = len(valid)
    names = metadata.get("frame_names")
    frame_names = np.asarray(names) if names is not None else np.arange(n).astype(str)
    params = {key: np.full((n, dim), np.nan, dtype=np.float32) for key, dim in PARAM_DIMS.items()}
    if valid.any():
        converter, pelvis, pelvis_dirs = models
        result = converter.convert_sam3d_output_to_smpl(
            sam3d_outputs=bodies[valid].tolist(), is_tracking=args.is_tracking,
            return_smpl_meshes=False, return_smpl_vertices=False,
            return_smpl_parameters=True, return_fitting_errors=False, batch_size=args.batch_size,
        )
        for key, tensor in result.result_parameters.items():
            params[key][valid] = tensor.detach().cpu().numpy().reshape(valid.sum(), PARAM_DIMS[key])
        # The fitter uses neutral jaw and eyes when these parameters are absent.
        for key in ("jaw_pose", "leye_pose", "reye_pose"):
            if key not in result.result_parameters:
                params[key][valid] = 0
        if args.coords == "opengl":
            root = pelvis + params["betas"][valid] @ pelvis_dirs
            rotations = R.from_rotvec(params["global_orient"][valid]).as_matrix()
            params["global_orient"][valid] = R.from_matrix(CV_TO_GL @ rotations).as_rotvec()
            params["transl"][valid] = (params["transl"][valid] + root) * CV_TO_GL.diagonal() - root
        if not args.body_only:
            fuse_hands(params, bodies, data["wilor"], valid, metadata["wrist_coords"], args.coords)
    return dict(frame_names=frame_names, valid=valid, **params)


def main(args):
    input_dir = Path(args.input_folder).resolve()
    output_dir = Path(args.output_folder).resolve()
    args.smplx = Path(args.smplx).resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Place the output folder outside the input folder.")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard ID or shard count.")
    paths = sorted(input_dir.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No input NPZ files in {input_dir}")
    size = (len(paths) + args.num_shards - 1) // args.num_shards
    paths = paths[args.shard_id * size:(args.shard_id + 1) * size]
    print(f"Shard {args.shard_id}/{args.num_shards}: {len(paths)} videos")

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps([args.coords, args.body_only, args.is_tracking, args.batch_size]).encode())
    for path in (args.smplx, CONVERSION_DIR / "conversion.py", CONVERSION_DIR / "pytorch_fitting.py",
                 CONVERSION_DIR / "assets/mhr2smplx_mapping.npz",
                 ROOT / "scripts/fuse_sam3d_body_wilor_hand_pose.py"):
        stat = path.stat()
        digest.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode())

    # The existing converter opens its mapping assets relative to the working directory.
    models = None
    done = skipped = failed = 0
    cwd = os.getcwd()
    os.chdir(CONVERSION_DIR)
    try:
        for path in tqdm(paths, desc="Convert"):
            output = output_dir / path.relative_to(input_dir)
            try:
                with np.load(path) as data:
                    metadata = json.loads(data["metadata"].item())
                signature = digest.copy()
                signature.update(metadata["signature"].encode())
                signature = signature.hexdigest()
                if output.exists():
                    with np.load(output) as saved:
                        if json.loads(saved["metadata"].item())["signature"] == signature:
                            skipped += 1
                            continue
                    raise ValueError("Input or settings changed. Select a new output folder.")
            except Exception as e:
                print(f"Failed to check {path}: {e}", file=sys.stderr)
                failed += 1
                continue
            if models is None:
                models = load_models(args)
            try:
                with np.load(path, allow_pickle=True) as data:
                    params = convert_video(data, metadata, models, args)
                params["metadata"] = json.dumps({
                    "coords": args.coords, "hand_source": "sam" if args.body_only else metadata["hand_model"],
                    "signature": signature,
                })
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                    tmp_path = Path(tmp) / "result.npz"
                    np.savez_compressed(tmp_path, **params)
                    os.replace(tmp_path, output)
                done += 1
            except Exception as e:
                print(f"Failed to convert {path}: {e}", file=sys.stderr)
                failed += 1
    finally:
        os.chdir(cwd)
    print(f"Done: {done} videos, skipped: {skipped}, failed: {failed}.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert v2 SAM 3D Body and hand results to SMPL-X")
    parser.add_argument("--input_folder", "--input_dir", required=True)
    parser.add_argument("--output_folder", "--output_dir", required=True)
    parser.add_argument("--smplx", default=CONVERSION_DIR / "assets/smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--coords", choices=["opengl", "opencv"], default="opengl")
    parser.add_argument("--body_only", action="store_true", help="Keep the hands fitted from the SAM mesh")
    parser.add_argument("--is_tracking", action="store_true")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    main(parser.parse_args())
