import argparse
import os
from glob import glob

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline

import inspect
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

_numpy_aliases = {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "unicode": str,
}
for name, value in _numpy_aliases.items():
    if not hasattr(np, name):
        setattr(np, name, value)

_original_torch_load = torch.load
def torch_load_compat(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = torch_load_compat

IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]


def main(args):
    if args.output_folder == "":
        output_folder = os.path.join("./output", os.path.basename(args.image_folder))
    else:
        output_folder = args.output_folder

    os.makedirs(output_folder, exist_ok=True)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.float16
    pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype)

    rotation = np.diag([1, -1, -1]).astype(np.float32)

    images_list = sorted(
        [
            image
            for ext in IMAGE_EXTENSIONS
            for image in glob(os.path.join(args.image_folder, "**", ext), recursive=True)
        ]
    )

    # Split the files list into shards
    shard_size = np.ceil(len(images_list) / args.num_shards).astype(int)
    start = args.shard_id * shard_size
    end = min(start + shard_size, len(images_list))
    split_images_list = images_list[start:end]
    print(f"Processing part {args.shard_id + 1}/{args.num_shards}, {start}:{end} out of {len(images_list)}.")

    for image_path in tqdm(split_images_list):
        rel_path = os.path.relpath(image_path, args.image_folder)
        rel_dir = os.path.dirname(rel_path)
        image_name = os.path.splitext(os.path.basename(image_path))[0]

        output_dir = os.path.join(output_folder, rel_dir)
        os.makedirs(output_dir, exist_ok=True)
        output_npz_path = os.path.join(output_dir, f"{image_name}.npz")

        if os.path.exists(output_npz_path):
            if args.fast_skip:
                continue

            skip = False
            try:
                with np.load(output_npz_path, allow_pickle=True) as data:
                    data.files
                skip = True
            except Exception as e:
                print(f"Error loading {output_npz_path}, not skip. Error: {e}")
                os.remove(output_npz_path)

            if skip:
                print(f"Skipping {image_path} as output already exists.")
                continue

        try:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            outputs = pipe.predict(image)
            if len(outputs) == 0:
                print(f"No hand detected in {image_path}.")
                continue

            if args.to_opengl:
                for hand_params in outputs:
                    original_global_orient = hand_params["wilor_preds"]["global_orient"].copy()
                    global_orient = hand_params["wilor_preds"]["global_orient"].reshape(3).copy()
                    hand_params["wilor_preds"]["global_orient"] = R.from_matrix(
                        rotation @ R.from_rotvec(global_orient).as_matrix()
                    ).as_rotvec().reshape(original_global_orient.shape).astype(original_global_orient.dtype, copy=False)

        except Exception as e:
            print(f"Extraction failed for {image_path} with error: {e}")
            continue

        try:
            tmp_npz_path = f"{output_npz_path}.tmp"
            with open(tmp_npz_path, "wb") as f:
                np.savez(f, np.array(outputs, dtype=object))
            os.replace(tmp_npz_path, output_npz_path)
        except Exception as e:
            print(f"Failed to save {output_npz_path} with error: {e}")
            if os.path.exists(tmp_npz_path):
                os.remove(tmp_npz_path)

    print(f"Done processing part {args.shard_id + 1}/{args.num_shards}, {start}:{end} out of {len(images_list)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract WiLor Hand Pose",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                Examples:
                python extract_wilor_hand_pose.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt
                """,
    )
    parser.add_argument(
        "--image_folder",
        required=True,
        type=str,
        help="Path to folder containing input images",
    )
    parser.add_argument(
        "--output_folder",
        default="",
        type=str,
        help="Path to output folder (default: ./output/<image_folder_name>)",
    )
    parser.add_argument(
        "--fast_skip",
        default=False,
        action="store_true",
        help="Fast skip if output already exists.",
    )
    parser.add_argument(
        "--to_opengl",
        default=False,
        action="store_true",
        help="Convert output SMPL-X params from OpenCV coords to OpenGL coords.",
    )
    parser.add_argument(
        "--num_shards",
        default=1,
        type=int,
        help="Number of shards to split the input into (default: 1)",
    )
    parser.add_argument(
        "--shard_id",
        default=0,
        type=int,
        help="Shard ID (default: 0)",
    )
    args = parser.parse_args()

    main(args)
