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
ROOT = str(root)

import sys
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools/mhr_smpl_conversion"))

import numpy as np
import smplx
import torch
import trimesh
from mhr.mhr import MHR
from conversion import Conversion
from scipy.spatial.transform import Rotation
from tqdm import tqdm


def _parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert SMPL(X) parameters/meshes into MHR format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--smpl",
        type=str,
        required=False,
        default="./tools/mhr_smpl_conversion/assets/smpl/SMPL_NEUTRAL.npz",
        help="Path to the SMPL model file. If not specified, SMPL related conversion will be skipped.",
    )

    parser.add_argument(
        "--smplx",
        type=str,
        required=True,
        default="./tools/mhr_smpl_conversion/assets/smplx/SMPLX_NEUTRAL.npz",
        help="Path to the SMPL-X model file. If not specified, SMPL-X related conversion will be skipped.",
    )

    parser.add_argument(
        "-i",
        "--input_dir",
        type=str,
        required=True,
        help="Path to the input directory containing SAM3D output files.",
    )

    parser.add_argument(
        "-o",
        "--output_dir",
        type=str,
        required=True,
        help="Path to the output directory where results will be saved.",
    )

    parser.add_argument(
        "--batch_size",
        required=False,
        default=256,
        type=int,
        help="Batch size for conversion (default: 256)",
    )

    parser.add_argument(
        "--fast_skip",
        action="store_true",
        default=False,
        help="Fast skip existing conversion results",
    )

    parser.add_argument(
        "--is_tracking",
        required=False,
        default=False,
        action="store_true",
        help="Is tracking (default: False)",
    )

    parser.add_argument(
        "--to_opengl",
        default=False,
        action="store_true",
        help="Convert output SMPL-X params from OpenCV coords to OpenGL coords.",
    )

    parser.add_argument(
        "--video_mode",
        action="store_true",
        default=False,
        help="Read and save one NPZ file per video.",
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

    return parser.parse_args()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smplx_model = smplx.SMPLX(
        model_path=args.smplx,
        gender="neutral",
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)
    mhr_model = MHR.from_files(lod=1, device=device)

    rotation = np.diag([1, -1, -1]).astype(np.float32)

    old_cwd = os.getcwd()
    os.chdir(os.path.join(ROOT, "tools/mhr_smpl_conversion"))
    try:
        converter = Conversion(
            mhr_model=mhr_model, smpl_model=smplx_model, method="pytorch", batch_size=args.batch_size
        )
    finally:
        os.chdir(old_cwd)

    if args.video_mode:
        video_paths = sorted(
            glob(os.path.join(args.input_dir, "**", "*.npz"), recursive=True)
        )
        total_videos = len(video_paths)
        shard_size = np.ceil(len(video_paths) / args.num_shards).astype(int)
        start = args.shard_id * shard_size
        end = min(start + shard_size, len(video_paths))
        video_paths = video_paths[start:end]
        print(
            f"Processing part {args.shard_id + 1}/{args.num_shards}, "
            f"{start}:{end} out of {total_videos} videos."
        )

        num_converted = 0
        num_skipped = 0
        num_failed = 0
        for file_path in tqdm(video_paths, desc="Videos"):
            rel_path = os.path.relpath(file_path, args.input_dir)
            output_path = os.path.join(args.output_dir, rel_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            try:
                with np.load(file_path, allow_pickle=True) as data:
                    frame_names = data["frame_names"].copy()
                    valid = data["valid"].astype(bool)
                    values = {
                        key: data[key].copy()
                        for key in data.files
                        if key not in {"frame_names", "valid"}
                    }
                    sam3d_outputs = [
                        {key: value[idx] for key, value in values.items()}
                        for idx in np.flatnonzero(valid)
                    ]
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                num_failed += 1
                continue

            if os.path.exists(output_path):
                if args.fast_skip:
                    num_skipped += int(valid.sum())
                    continue
                try:
                    with np.load(output_path) as data:
                        data.files
                    num_skipped += int(valid.sum())
                    continue
                except Exception as e:
                    print(f"Error loading {output_path}: {e}. Removing file.")
                    os.remove(output_path)

            output_params = {
                "frame_names": frame_names,
                "valid": valid,
            }
            if sam3d_outputs:
                try:
                    os.chdir(os.path.join(ROOT, "tools/mhr_smpl_conversion"))
                    try:
                        conversion_results = converter.convert_sam3d_output_to_smpl(
                            sam3d_outputs=sam3d_outputs,
                            is_tracking=args.is_tracking,
                            return_smpl_meshes=False,
                            return_smpl_parameters=True,
                            return_smpl_vertices=False,
                            return_fitting_errors=True,
                            batch_size=args.batch_size,
                        )
                    finally:
                        os.chdir(old_cwd)

                    params = {}
                    for key, value in conversion_results.result_parameters.items():
                        if isinstance(value, torch.Tensor):
                            params[key] = value.detach().cpu().numpy()
                        else:
                            params[key] = np.asarray(value)

                    if args.to_opengl:
                        global_orient = params["global_orient"]
                        transl = params["transl"]
                        with torch.no_grad():
                            betas = torch.from_numpy(params["betas"]).to(
                                device=device, dtype=torch.float32
                            )
                            root_joint = smplx_model(
                                betas=betas,
                                body_pose=torch.zeros((betas.shape[0], 63), device=device),
                                global_orient=torch.zeros((betas.shape[0], 3), device=device),
                                transl=torch.zeros((betas.shape[0], 3), device=device),
                                left_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                                right_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                                expression=torch.zeros((betas.shape[0], 10), device=device),
                                jaw_pose=torch.zeros((betas.shape[0], 3), device=device),
                                leye_pose=torch.zeros((betas.shape[0], 3), device=device),
                                reye_pose=torch.zeros((betas.shape[0], 3), device=device),
                                return_verts=False,
                            ).joints[:, 0].detach().cpu().numpy()
                        params["global_orient"] = Rotation.from_matrix(
                            rotation @ Rotation.from_rotvec(global_orient).as_matrix()
                        ).as_rotvec().reshape(global_orient.shape).astype(global_orient.dtype, copy=False)
                        params["transl"] = (
                            transl * rotation.diagonal()
                            + root_joint * rotation.diagonal()
                            - root_joint
                        ).astype(transl.dtype, copy=False)

                    for key, value in params.items():
                        fill_value = (
                            np.nan
                            if np.issubdtype(value.dtype, np.floating)
                            else 0
                        )
                        output_params[key] = np.full(
                            (len(valid), *value.shape[1:]),
                            fill_value,
                            dtype=value.dtype,
                        )
                        output_params[key][valid] = value
                    num_converted += int(valid.sum())
                except Exception as e:
                    print(f"Error converting video {file_path}: {e}")
                    num_failed += int(valid.sum())
                    continue

            tmp_path = f"{output_path}.tmp"
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **output_params)
            os.replace(tmp_path, output_path)

        print(f"Converted {num_converted} SAM3D outputs.")
        print(f"Skipped {num_skipped} SAM3D outputs.")
        print(f"Failed to convert {num_failed} SAM3D outputs.")
        return

    video_dirs = []
    for root, _, files in os.walk(args.input_dir):
        has_npz = any(file.endswith(".npz") for file in files)
        if has_npz:
            video_dirs.append(root)
    video_dirs = sorted(video_dirs)
    print(f"Found {len(video_dirs)} video directories.")

    shard_size = np.ceil(len(video_dirs) / args.num_shards).astype(int)
    start = args.shard_id * shard_size
    end = min(start + shard_size, len(video_dirs))
    split_video_dirs = video_dirs[start:end]
    print(f"Processing part {args.shard_id + 1}/{args.num_shards}, {start}:{end} out of {len(video_dirs)}.")

    num_converted = 0
    num_skipped = 0
    num_failed = 0

    for video_dir in tqdm(split_video_dirs, desc="Videos"):
        file_paths = sorted(glob(os.path.join(video_dir, "*.npz")))

        batch_sam3d_outputs = []
        batch_output_paths = []

        for file_path in tqdm(file_paths, desc=os.path.relpath(video_dir, args.input_dir), leave=False):
            rel_path = os.path.relpath(file_path, args.input_dir)
            output_path = os.path.join(args.output_dir, rel_path)
            output_dir = os.path.dirname(output_path)
            os.makedirs(output_dir, exist_ok=True)

            if os.path.exists(output_path):
                if args.fast_skip:
                    num_skipped += 1
                    continue

                try:
                    with np.load(output_path) as data:
                        data.files
                    num_skipped += 1
                    continue
                except Exception as e:
                    print(f"Error loading {output_path}: {e}. Removing file.")
                    os.remove(output_path)

            try:
                with np.load(file_path, allow_pickle=True) as data:
                    data.files
                    sam3d_output = {k: data[k] for k in data.files}
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                num_failed += 1
                continue

            batch_sam3d_outputs.append(sam3d_output)
            batch_output_paths.append(output_path)

            if len(batch_sam3d_outputs) < args.batch_size:
                continue

            try:
                os.chdir(os.path.join(ROOT, "tools/mhr_smpl_conversion"))
                try:
                    conversion_results = converter.convert_sam3d_output_to_smpl(
                        sam3d_outputs=batch_sam3d_outputs,
                        is_tracking=args.is_tracking,
                        return_smpl_meshes=False,
                        return_smpl_parameters=True,
                        return_smpl_vertices=False,
                        return_fitting_errors=True,
                        batch_size=args.batch_size,
                    )
                finally:
                    os.chdir(old_cwd)

                params = {}
                for key, value in conversion_results.result_parameters.items():
                    if isinstance(value, torch.Tensor):
                        params[key] = value.detach().cpu().numpy()
                    else:
                        params[key] = np.array(value)
                
                if args.to_opengl:
                    global_orient = params["global_orient"]
                    transl = params["transl"]

                    with torch.no_grad():
                        betas = torch.from_numpy(params["betas"]).to(device=device, dtype=torch.float32)
                        root_joint = smplx_model(
                            betas=betas,
                            body_pose=torch.zeros((betas.shape[0], 63), device=device),
                            global_orient=torch.zeros((betas.shape[0], 3), device=device),
                            transl=torch.zeros((betas.shape[0], 3), device=device),
                            left_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                            right_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                            expression=torch.zeros((betas.shape[0], 10), device=device),
                            jaw_pose=torch.zeros((betas.shape[0], 3), device=device),
                            leye_pose=torch.zeros((betas.shape[0], 3), device=device),
                            reye_pose=torch.zeros((betas.shape[0], 3), device=device),
                            return_verts=False,
                        ).joints[:, 0].detach().cpu().numpy()

                    params["global_orient"] = Rotation.from_matrix(
                        rotation @ Rotation.from_rotvec(global_orient).as_matrix()
                    ).as_rotvec().reshape(global_orient.shape).astype(global_orient.dtype, copy=False)
                    params["transl"] = (
                        transl * rotation.diagonal() + root_joint * rotation.diagonal() - root_joint
                    ).astype(transl.dtype, copy=False)

                for i, output_path in enumerate(batch_output_paths):
                    output_params = {k: v[i] for k, v in params.items()}
                    tmp_path = f"{output_path}.tmp"
                    with open(tmp_path, "wb") as f:
                        np.savez(f, **output_params)
                    os.replace(tmp_path, output_path)

                num_converted += len(batch_sam3d_outputs)

            except Exception as e:
                print(f"Error converting batch of {len(batch_sam3d_outputs)} SAM3D outputs: {e}")
                num_failed += len(batch_sam3d_outputs)

            batch_sam3d_outputs = []
            batch_output_paths = []

        if len(batch_sam3d_outputs) > 0:
            try:
                os.chdir(os.path.join(ROOT, "tools/mhr_smpl_conversion"))
                try:
                    conversion_results = converter.convert_sam3d_output_to_smpl(
                        sam3d_outputs=batch_sam3d_outputs,
                        is_tracking=args.is_tracking,
                        return_smpl_meshes=False,
                        return_smpl_parameters=True,
                        return_smpl_vertices=False,
                        return_fitting_errors=True,
                        batch_size=args.batch_size,
                    )
                finally:
                    os.chdir(old_cwd)

                params = {}
                for key, value in conversion_results.result_parameters.items():
                    if isinstance(value, torch.Tensor):
                        params[key] = value.detach().cpu().numpy()
                    else:
                        params[key] = np.array(value)

                if args.to_opengl:
                    global_orient = params["global_orient"]
                    transl = params["transl"]

                    with torch.no_grad():
                        betas = torch.from_numpy(params["betas"]).to(device=device, dtype=torch.float32)
                        root_joint = smplx_model(
                            betas=betas,
                            body_pose=torch.zeros((betas.shape[0], 63), device=device),
                            global_orient=torch.zeros((betas.shape[0], 3), device=device),
                            transl=torch.zeros((betas.shape[0], 3), device=device),
                            left_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                            right_hand_pose=torch.zeros((betas.shape[0], 45), device=device),
                            expression=torch.zeros((betas.shape[0], 10), device=device),
                            jaw_pose=torch.zeros((betas.shape[0], 3), device=device),
                            leye_pose=torch.zeros((betas.shape[0], 3), device=device),
                            reye_pose=torch.zeros((betas.shape[0], 3), device=device),
                            return_verts=False,
                        ).joints[:, 0].detach().cpu().numpy()

                    params["global_orient"] = Rotation.from_matrix(
                        rotation @ Rotation.from_rotvec(global_orient).as_matrix()
                    ).as_rotvec().reshape(global_orient.shape).astype(global_orient.dtype, copy=False)
                    params["transl"] = (
                        transl * rotation.diagonal() + root_joint * rotation.diagonal() - root_joint
                    ).astype(transl.dtype, copy=False)

                for i, output_path in enumerate(batch_output_paths):
                    output_params = {k: v[i] for k, v in params.items()}
                    tmp_path = f"{output_path}.tmp"
                    with open(tmp_path, "wb") as f:
                        np.savez(f, **output_params)
                    os.replace(tmp_path, output_path)

                num_converted += len(batch_sam3d_outputs)

            except Exception as e:
                print(f"Error converting batch of {len(batch_sam3d_outputs)} SAM3D outputs: {e}")
                num_failed += len(batch_sam3d_outputs)
                continue

    print(f"[Done]!")
    print(f"Converted {num_converted} SAM3D outputs.")
    print(f"Skipped {num_skipped} SAM3D outputs.")
    print(f"Failed to convert {num_failed} SAM3D outputs.")


if __name__ == "__main__":
    args = _parse_arguments()
    main(args)
