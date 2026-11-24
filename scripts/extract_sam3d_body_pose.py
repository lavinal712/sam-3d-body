# Copyright (c) Meta Platforms, Inc. and affiliates.
import argparse
import os
from glob import glob

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

import cv2
import numpy as np
import torch
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.vis_utils import visualize_sample, visualize_sample_together
from tqdm import tqdm

IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]


def main(args):
    if args.output_folder == "":
        output_folder = os.path.join("./output", os.path.basename(args.image_folder))
    else:
        output_folder = args.output_folder

    os.makedirs(output_folder, exist_ok=True)

    # Use command-line args or environment variables
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    # Initialize sam-3d-body model and other optional modules
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path, device=device, mhr_path=mhr_path
    )

    human_detector, human_segmentor, fov_estimator = None, None, None
    if args.detector_name:
        from tools.build_detector import HumanDetector

        human_detector = HumanDetector(
            name=args.detector_name, device=device, path=detector_path
        )

    if args.use_mask:
        if (args.segmentor_name == "sam2" and len(segmentor_path)) or args.segmentor_name != "sam2":
            from tools.build_sam import HumanSegmentor

            human_segmentor = HumanSegmentor(
                name=args.segmentor_name, device=device, path=segmentor_path
            )
    if args.fov_name:
        from tools.build_fov_estimator import FOVEstimator

        fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=fov_path)

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )

    images_list = sorted(
        [
            image
            for ext in IMAGE_EXTENSIONS
            for image in glob(os.path.join(args.image_folder, "**", ext), recursive=True)
        ]
    )

    # Split the files list into shards (by video in video mode)
    if args.video_mode:
        video_dirs = sorted(
            {
                os.path.dirname(os.path.relpath(path, args.image_folder))
                for path in images_list
            }
        )
        shard_size = np.ceil(len(video_dirs) / args.num_shards).astype(int)
        start = args.shard_id * shard_size
        end = min(start + shard_size, len(video_dirs))
        split_video_dirs = set(video_dirs[start:end])
        split_images_list = [
            path for path in images_list
            if os.path.dirname(os.path.relpath(path, args.image_folder)) in split_video_dirs
        ]
    else:
        shard_size = np.ceil(len(images_list) / args.num_shards).astype(int)
        start = args.shard_id * shard_size
        end = min(start + shard_size, len(images_list))
        split_images_list = images_list[start:end]
    video_outputs, skipped_videos = {}, set()
    total_items = len(video_dirs) if args.video_mode else len(images_list)
    print(f"Processing part {args.shard_id + 1}/{args.num_shards}, {start}:{end} out of {total_items}.")

    for image_path in tqdm(split_images_list):
        rel_path = os.path.relpath(image_path, args.image_folder)
        rel_dir = os.path.dirname(rel_path)
        image_name = os.path.splitext(os.path.basename(image_path))[0]

        if args.video_mode:
            if rel_dir in skipped_videos:
                continue
            video_name = rel_dir or os.path.basename(os.path.normpath(args.image_folder))
            output_npz_path = os.path.join(output_folder, f"{video_name}.npz")
            output_dir = os.path.dirname(output_npz_path)
        else:
            output_dir = os.path.join(output_folder, rel_dir)
            output_npz_path = os.path.join(output_dir, f"{image_name}.npz")
        os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(output_npz_path):
            if args.fast_skip:
                if args.video_mode:
                    skipped_videos.add(rel_dir)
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
                if args.video_mode:
                    skipped_videos.add(rel_dir)
                print(f"Skipping {image_path} as output already exists.")
                continue

        try:
            outputs = estimator.process_one_image(
                image_path,
                bbox_thr=args.bbox_thresh,
                nms_thr=args.nms_thresh,
                use_mask=args.use_mask,
                inference_type=args.inference_type,
            )
            if len(outputs) == 0:
                print(f"No person detected in {image_path}.")
                if args.video_mode:
                    video_outputs.setdefault(rel_dir, []).append((image_name, None))
                continue

        except Exception as e:
            print(f"Extraction failed for {image_path} with error: {e}")
            if args.video_mode:
                video_outputs.setdefault(rel_dir, []).append((image_name, None))
            continue

        try:
            output_params = outputs[0]
            if args.video_mode:
                video_outputs.setdefault(rel_dir, []).append((image_name, output_params))
                continue
            tmp_npz_path = f"{output_npz_path}.tmp"
            with open(tmp_npz_path, "wb") as f:
                np.savez(f, **output_params)
            os.replace(tmp_npz_path, output_npz_path)
        except Exception as e:
            print(f"Failed to save {output_npz_path} with error: {e}")
            if os.path.exists(tmp_npz_path):
                os.remove(tmp_npz_path)

    if args.video_mode:
        for rel_dir, frames in video_outputs.items():
            video_name = rel_dir or os.path.basename(os.path.normpath(args.image_folder))
            output_npz_path = os.path.join(output_folder, f"{video_name}.npz")
            valid = np.asarray([params is not None for _, params in frames])
            valid_frames = [params for _, params in frames if params is not None]
            output_params = {
                "frame_names": np.asarray([name for name, _ in frames]),
                "valid": valid,
            }
            if valid_frames:
                for key in valid_frames[0]:
                    values = [params[key] for params in valid_frames]
                    if all(value is not None for value in values):
                        stacked = np.stack(values)
                        fill_value = (
                            np.nan
                            if np.issubdtype(stacked.dtype, np.floating)
                            else 0
                        )
                        output_params[key] = np.full(
                            (len(frames), *stacked.shape[1:]),
                            fill_value,
                            dtype=stacked.dtype,
                        )
                        output_params[key][valid] = stacked

            tmp_npz_path = f"{output_npz_path}.tmp"
            try:
                with open(tmp_npz_path, "wb") as f:
                    np.savez_compressed(f, **output_params)
                os.replace(tmp_npz_path, output_npz_path)
            except Exception as e:
                print(f"Failed to save {output_npz_path} with error: {e}")
                if os.path.exists(tmp_npz_path):
                    os.remove(tmp_npz_path)

    print(f"Done processing part {args.shard_id + 1}/{args.num_shards}, {start}:{end} out of {total_items}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract SAM 3D Body Pose",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                Examples:
                python extract_sam3d_body_pose.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt

                Environment Variables:
                SAM3D_MHR_PATH: Path to MHR asset
                SAM3D_DETECTOR_PATH: Path to human detection model folder
                SAM3D_SEGMENTOR_PATH: Path to human segmentation model folder
                SAM3D_FOV_PATH: Path to fov estimation model folder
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
        "--checkpoint_path",
        required=True,
        type=str,
        help="Path to SAM 3D Body model checkpoint",
    )
    parser.add_argument(
        "--detector_name",
        default="vitdet",
        type=str,
        help="Human detection model for demo (Default `vitdet`, add your favorite detector if needed).",
    )
    parser.add_argument(
        "--segmentor_name",
        default="sam2",
        type=str,
        help="Human segmentation model for demo (Default `sam2`, add your favorite segmentor if needed).",
    )
    parser.add_argument(
        "--fov_name",
        default="",
        type=str,
        help="FOV estimation model for demo (Default ``, add your favorite fov estimator if needed).",
    )
    parser.add_argument(
        "--detector_path",
        default="",
        type=str,
        help="Path to human detection model folder (or set SAM3D_DETECTOR_PATH)",
    )
    parser.add_argument(
        "--segmentor_path",
        default="",
        type=str,
        help="Path to human segmentation model folder (or set SAM3D_SEGMENTOR_PATH)",
    )
    parser.add_argument(
        "--fov_path",
        default="",
        type=str,
        help="Path to fov estimation model folder (or set SAM3D_FOV_PATH)",
    )
    parser.add_argument(
        "--mhr_path",
        default="",
        type=str,
        help="Path to MoHR/assets folder (or set SAM3D_mhr_path)",
    )
    parser.add_argument(
        "--bbox_thresh",
        default=0.8,
        type=float,
        help="Bounding box detection threshold",
    )
    parser.add_argument(
        "--nms_thresh",
        default=0.3,
        type=float,
        help="NMS threshold (default: 0.3)",
    )
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
        help="Use mask-conditioned prediction (segmentation mask is automatically generated from bbox)",
    )
    parser.add_argument(
        "--inference_type",
        default="full",
        type=str,
        choices=["full", "body"],
        help="Inference type (default: full, options: full, body)",
    )
    parser.add_argument(
        "--fast_skip",
        action="store_true",
        default=False,
        help="Fast skip if the image is already processed",
    )
    parser.add_argument(
        "--video_mode",
        action="store_true",
        default=False,
        help="Save one NPZ file per image subdirectory",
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
