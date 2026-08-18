import argparse
import os
from glob import glob

import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


def compute_global_rotation(pose_axis_anges, joint_idx):
    """
    calculating joints' global rotation
    Args:
        pose_axis_anges (np.array): SMPLX's local pose (22,3)
    Returns:
        np.array: (3, 3)
    """
    global_rotation = np.eye(3)
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    while joint_idx != -1:
        joint_rotation = R.from_rotvec(pose_axis_anges[joint_idx]).as_matrix()
        global_rotation = joint_rotation @ global_rotation
        joint_idx = parents[joint_idx]

    return global_rotation


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    video_dirs = []
    for root, _, files in os.walk(args.smplx_dir):
        has_npz = any(file.endswith(".npz") for file in files)
        if has_npz:
            video_dirs.append(root)
    video_dirs = sorted(video_dirs)
    print(f"Found {len(video_dirs)} video directories.")

    for video_dir in tqdm(video_dirs):
        file_paths = sorted(glob(os.path.join(video_dir, "*.npz")))

        for file_path in file_paths:
            rel_path = os.path.relpath(file_path, args.smplx_dir)
            hands_path = os.path.join(args.hands_dir, rel_path)
            output_path = os.path.join(args.output_dir, rel_path)
            output_dir = os.path.dirname(output_path)
            os.makedirs(output_dir, exist_ok=True)

            with np.load(file_path, allow_pickle=True) as data:
                smplx_params = {k: v for k, v in data.items()}

            global_orient = smplx_params["global_orient"].reshape(1, 3).copy()
            body_pose = smplx_params["body_pose"].reshape(21, 3).copy()
            left_hand_pose = smplx_params["left_hand_pose"].reshape(15, 3).copy()
            right_hand_pose = smplx_params["right_hand_pose"].reshape(15, 3).copy()

            full_body_pose = np.concatenate([global_orient, body_pose], axis=0)
            left_elbow_global_rotation = compute_global_rotation(full_body_pose, 18)
            right_elbow_global_rotation = compute_global_rotation(full_body_pose, 19)

            if os.path.exists(hands_path):
                with np.load(hands_path, allow_pickle=True) as data:
                    hands_params = {k: v for k, v in data.items()}["arr_0"]
            else:
                print(f"No hands params found for {hands_path}")
                np.savez(output_path, **smplx_params)
                continue

            for hand_params in hands_params:
                is_right = bool(hand_params["is_right"])
                wilor_preds = hand_params["wilor_preds"]

                wrist_global_rotation = R.from_rotvec(
                    wilor_preds["global_orient"].reshape(-1, 3)[0]
                ).as_matrix()
                hand_pose = wilor_preds["hand_pose"].reshape(15, 3).copy()

                if is_right:
                    right_wrist_pose = np.linalg.inv(right_elbow_global_rotation) @ wrist_global_rotation
                    body_pose[20] = R.from_matrix(right_wrist_pose).as_rotvec()
                    right_hand_pose = hand_pose.reshape(45)
                else:
                    left_wrist_pose = np.linalg.inv(left_elbow_global_rotation) @ wrist_global_rotation
                    body_pose[19] = R.from_matrix(left_wrist_pose).as_rotvec()
                    left_hand_pose = hand_pose.reshape(45)

            smplx_params["body_pose"] = body_pose.reshape(smplx_params["body_pose"].shape)
            smplx_params["left_hand_pose"] = left_hand_pose.reshape(smplx_params["left_hand_pose"].shape)
            smplx_params["right_hand_pose"] = right_hand_pose.reshape(smplx_params["right_hand_pose"].shape)

            np.savez(output_path, **smplx_params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_dir",
        required=True,
        type=str,
        help="Path to the SMPL-X directory",
    )
    parser.add_argument(
        "--hands_dir",
        required=True,
        type=str,
        help="Path to the WiLoR hands params directory",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
        help="Path to the output directory",
    )
    args = parser.parse_args()

    main(args)
