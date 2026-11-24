import argparse
import json
import os
import shutil
from glob import glob
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from tqdm import tqdm

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
HAND_SPECS = [
    ("left_hand_pose", 19),
    ("right_hand_pose", 20),
]


def find_image_path(image_dir, rel_path):
    stem = os.path.splitext(rel_path)[0]
    for extension in IMAGE_EXTENSIONS:
        image_path = os.path.join(image_dir, stem + extension)
        if os.path.exists(image_path):
            return image_path
    return None


def load_npz(npz_path):
    with np.load(npz_path, allow_pickle=True) as data:
        return {key: data[key].copy() for key in data.files}


def compute_hand_observations(args, rel_paths):
    """Compute hand blur scores and WiLoR detection counts."""
    blur_scores = np.full((len(rel_paths), 2), np.nan, dtype=np.float32)
    hand_counts = np.full((len(rel_paths), 2), -1, dtype=np.int16)

    for frame_idx, rel_path in enumerate(rel_paths):
        wilor_path = os.path.join(args.wilor_dir, rel_path)
        if not os.path.exists(wilor_path):
            continue

        try:
            hands = load_npz(wilor_path).get("arr_0")
        except (OSError, ValueError):
            continue

        if hands is None:
            continue

        hand_counts[frame_idx] = 0
        image_path = find_image_path(args.image_dir, rel_path)
        image = (
            cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image_path is not None
            else None
        )

        for hand in hands:
            if not isinstance(hand, dict):
                continue

            hand_idx = int(bool(hand.get("is_right", False)))
            hand_counts[frame_idx, hand_idx] += 1

            if image is None or "hand_bbox" not in hand:
                continue

            bbox = np.asarray(hand["hand_bbox"], dtype=np.float32).reshape(-1)
            if bbox.size != 4 or not np.all(np.isfinite(bbox)):
                continue

            height, width = image.shape
            x1, y1, x2, y2 = np.rint(bbox).astype(int)
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]
            if min(crop.shape) < 8:
                continue

            # The fusion script keeps the last detection for each hand side.
            blur_scores[frame_idx, hand_idx] = cv2.Laplacian(
                crop,
                cv2.CV_64F,
            ).var()

    return blur_scores, hand_counts


def load_video_params(args, file_paths, rel_paths):
    """Load original/fused parameters and validate the fusion result."""
    original_params = []
    fused_params = []
    fused_paths = []
    fused_valid = np.zeros(len(file_paths), dtype=bool)
    merge_integrity_bad = np.zeros(len(file_paths), dtype=bool)

    allowed_changed_fields = {
        "body_pose",
        "left_hand_pose",
        "right_hand_pose",
    }

    for frame_idx, (file_path, rel_path) in enumerate(
        zip(file_paths, rel_paths)
    ):
        original = load_npz(file_path)
        fused_path = os.path.join(args.smplx_wilor_dir, rel_path)

        original_params.append(original)
        fused_paths.append(fused_path)

        try:
            fused = load_npz(fused_path)
            valid = (
                set(fused) == set(original)
                and all(
                    fused[key].shape == original[key].shape
                    for key in original
                )
                and all(
                    np.all(np.isfinite(value))
                    for value in fused.values()
                    if np.issubdtype(value.dtype, np.number)
                )
            )
        except (OSError, ValueError, KeyError):
            fused = original
            valid = False

        if not valid:
            fused_params.append(original)
            continue

        fused_valid[frame_idx] = True
        fused_params.append(fused)

        for key in original:
            if key in allowed_changed_fields:
                continue
            if not np.allclose(
                original[key],
                fused[key],
                rtol=1e-6,
                atol=1e-6,
            ):
                merge_integrity_bad[frame_idx] = True

        original_body = original["body_pose"].reshape(21, 3)
        fused_body = fused["body_pose"].reshape(21, 3)

        # Only body_pose[19] and body_pose[20] are hand wrists.
        if not np.allclose(
            original_body[:19],
            fused_body[:19],
            rtol=1e-6,
            atol=1e-6,
        ):
            merge_integrity_bad[frame_idx] = True

    return (
        original_params,
        fused_params,
        fused_paths,
        fused_valid,
        merge_integrity_bad,
    )


def extract_hand_poses(params_list):
    """Return wrist and finger rotations with shape (N, 2, 16, 3)."""
    poses = np.empty((len(params_list), 2, 16, 3), dtype=np.float32)

    for frame_idx, params in enumerate(params_list):
        body_pose = params["body_pose"].reshape(21, 3)
        for hand_idx, (hand_key, wrist_idx) in enumerate(HAND_SPECS):
            poses[frame_idx, hand_idx] = np.concatenate(
                [
                    body_pose[wrist_idx : wrist_idx + 1],
                    params[hand_key].reshape(15, 3),
                ],
                axis=0,
            )

    return poses


def compute_pose_metrics(poses, frame_ids):
    """Compute local deviation and adjacent-frame hand motion in degrees."""
    local_scores = np.full(poses.shape[:2], np.nan, dtype=np.float32)
    mean_motion = np.full(poses.shape[:2], np.nan, dtype=np.float32)
    max_motion = np.full(poses.shape[:2], np.nan, dtype=np.float32)

    for frame_idx in range(1, len(poses)):
        if frame_ids[frame_idx] - frame_ids[frame_idx - 1] != 1:
            continue

        for hand_idx in range(2):
            previous = R.from_rotvec(poses[frame_idx - 1, hand_idx])
            current = R.from_rotvec(poses[frame_idx, hand_idx])
            angles = np.degrees((previous.inv() * current).magnitude())
            mean_motion[frame_idx, hand_idx] = angles.mean()
            max_motion[frame_idx, hand_idx] = angles.max()

    for frame_idx in range(1, len(poses) - 1):
        if (
            frame_ids[frame_idx] - frame_ids[frame_idx - 1] != 1
            or frame_ids[frame_idx + 1] - frame_ids[frame_idx] != 1
        ):
            continue

        for hand_idx in range(2):
            previous = R.from_rotvec(poses[frame_idx - 1, hand_idx])
            current = R.from_rotvec(poses[frame_idx, hand_idx])
            following = R.from_rotvec(poses[frame_idx + 1, hand_idx])
            previous_current = np.degrees(
                (previous.inv() * current).magnitude()
            )
            current_following = np.degrees(
                (current.inv() * following).magnitude()
            )
            previous_following = np.degrees(
                (previous.inv() * following).magnitude()
            )
            local_scores[frame_idx, hand_idx] = np.maximum(
                previous_current + current_following - previous_following,
                0.0,
            ).mean()

    return local_scores, mean_motion, max_motion


def robust_thresholds(values, minimum, mad_scale):
    thresholds = np.full(2, minimum, dtype=np.float32)
    for hand_idx in range(2):
        valid = values[:, hand_idx]
        valid = valid[np.isfinite(valid)]
        if not valid.size:
            continue

        median = np.median(valid)
        mad = np.median(np.abs(valid - median))
        thresholds[hand_idx] = max(
            minimum,
            median + mad_scale * 1.4826 * mad,
        )
    return thresholds


def transition_mask_to_frames(transition_mask):
    frame_mask = transition_mask.copy()
    frame_mask[:-1] |= transition_mask[1:]
    return frame_mask


def select_hand_sources(
    original_poses,
    fused_poses,
    problem_mask,
    force_original,
    frame_ids,
    selection_margin,
    initial_selection=None,
):
    """Select original/fused poses per hand using segment boundary costs."""
    if initial_selection is None:
        selection = np.zeros(problem_mask.shape, dtype=np.int8)
    else:
        selection = initial_selection.copy()

    selection[force_original] = 1
    current = np.where(
        selection[:, :, None, None].astype(bool),
        original_poses,
        fused_poses,
    )

    def segment_cost(path, hand_idx, start, end):
        cost = 0.0
        for target_idx in range(max(1, start), min(len(path), end + 2)):
            if frame_ids[target_idx] - frame_ids[target_idx - 1] != 1:
                continue
            previous = R.from_rotvec(path[target_idx - 1, hand_idx])
            current_rotation = R.from_rotvec(path[target_idx, hand_idx])
            angles = np.degrees(
                (previous.inv() * current_rotation).magnitude()
            )
            cost += angles.mean() + 0.25 * angles.max()
        return cost

    for hand_idx in range(2):
        optional = problem_mask[:, hand_idx] & ~force_original
        frame_idx = 0
        while frame_idx < len(optional):
            if not optional[frame_idx]:
                frame_idx += 1
                continue

            start = frame_idx
            while frame_idx + 1 < len(optional) and optional[frame_idx + 1]:
                frame_idx += 1
            end = frame_idx

            original_path = current.copy()
            fused_path = current.copy()
            original_path[start : end + 1, hand_idx] = original_poses[
                start : end + 1, hand_idx
            ]
            fused_path[start : end + 1, hand_idx] = fused_poses[
                start : end + 1, hand_idx
            ]
            original_cost = segment_cost(
                original_path, hand_idx, start, end
            )
            fused_cost = segment_cost(fused_path, hand_idx, start, end)

            use_original = (
                original_cost + selection_margin < fused_cost
            )
            selection[start : end + 1, hand_idx] = int(use_original)
            current[start : end + 1, hand_idx] = (
                original_poses[start : end + 1, hand_idx]
                if use_original
                else fused_poses[start : end + 1, hand_idx]
            )
            frame_idx += 1

    return selection


def combine_params(original_params, fused_params, selection, hard_bad):
    """Build full SMPL-X frames while choosing each hand independently."""
    combined = []

    for frame_idx in range(len(original_params)):
        base = (
            original_params[frame_idx]
            if hard_bad[frame_idx]
            else fused_params[frame_idx]
        )
        params = {key: value.copy() for key, value in base.items()}
        body_pose = params["body_pose"].reshape(21, 3).copy()

        for hand_idx, (hand_key, wrist_idx) in enumerate(HAND_SPECS):
            source = (
                original_params[frame_idx]
                if selection[frame_idx, hand_idx]
                else fused_params[frame_idx]
            )
            source_body = source["body_pose"].reshape(21, 3)
            body_pose[wrist_idx] = source_body[wrist_idx]
            params[hand_key] = source[hand_key].copy()

        params["body_pose"] = body_pose.reshape(
            params["body_pose"].shape
        ).astype(params["body_pose"].dtype, copy=False)
        combined.append(params)

    return combined


def detect_review_problems(
    final_metrics,
    original_metrics,
    fused_metrics,
    thresholds,
    temporal_margin,
    motion_margin,
):
    """Detect output artifacts relative to the better source trajectory."""
    final_local, final_mean, final_max = final_metrics
    original_local, original_mean, original_max = original_metrics
    fused_local, fused_mean, fused_max = fused_metrics
    local_thresholds, mean_thresholds, max_thresholds = thresholds

    best_local = np.fmin(original_local, fused_local)
    best_mean = np.fmin(original_mean, fused_mean)
    best_max = np.fmin(original_max, fused_max)
    local_bad = (
        np.isfinite(final_local)
        & (final_local >= local_thresholds[None, :])
        & (final_local >= best_local + temporal_margin)
    )
    transition_bad = (
        (
            np.isfinite(final_mean)
            & (final_mean >= mean_thresholds[None, :])
            & (final_mean >= best_mean + motion_margin)
        )
        | (
            np.isfinite(final_max)
            & (final_max >= max_thresholds[None, :])
            & (final_max >= best_max + motion_margin)
        )
    )
    return local_bad | transition_mask_to_frames(transition_bad)


def interpolate_bad_segments(
    params_list,
    interpolate_mask,
    frame_ids,
    max_gap,
):
    """SLERP short bad segments independently for each hand."""
    poses = extract_hand_poses(params_list)
    interpolated = np.zeros_like(interpolate_mask)

    for hand_idx, (hand_key, wrist_idx) in enumerate(HAND_SPECS):
        frame_idx = 0
        while frame_idx < len(params_list):
            if not interpolate_mask[frame_idx, hand_idx]:
                frame_idx += 1
                continue

            start = frame_idx
            while (
                frame_idx + 1 < len(params_list)
                and interpolate_mask[frame_idx + 1, hand_idx]
            ):
                frame_idx += 1
            end = frame_idx
            left = start - 1
            right = end + 1
            can_interpolate = (
                left >= 0
                and right < len(params_list)
                and end - start + 1 <= max_gap
                and np.all(np.diff(frame_ids[left : right + 1]) == 1)
            )
            if not can_interpolate:
                frame_idx += 1
                continue

            key_times = np.asarray(
                [frame_ids[left], frame_ids[right]], dtype=np.float64
            )
            query_times = np.asarray(
                frame_ids[start : end + 1], dtype=np.float64
            )
            interpolated_poses = np.empty(
                (end - start + 1, 16, 3), dtype=np.float32
            )

            for joint_idx in range(16):
                key_rotations = R.from_rotvec(
                    np.stack(
                        [
                            poses[left, hand_idx, joint_idx],
                            poses[right, hand_idx, joint_idx],
                        ]
                    )
                )
                interpolated_poses[:, joint_idx] = Slerp(
                    key_times, key_rotations
                )(query_times).as_rotvec()

            for offset, target_idx in enumerate(range(start, end + 1)):
                params = params_list[target_idx]
                body_pose = params["body_pose"].reshape(21, 3).copy()
                body_pose[wrist_idx] = interpolated_poses[offset, 0]
                params["body_pose"] = body_pose.reshape(
                    params["body_pose"].shape
                ).astype(params["body_pose"].dtype, copy=False)
                params[hand_key] = interpolated_poses[offset, 1:].reshape(
                    params[hand_key].shape
                ).astype(params[hand_key].dtype, copy=False)
                interpolated[target_idx, hand_idx] = True

            frame_idx += 1

    return interpolated


def process_video(args, video_dir):
    file_paths = sorted(glob(os.path.join(video_dir, "*.npz")))
    action_names = ["fused", "original", "mixed", "interpolated"]
    if not file_paths:
        return 0, [], {name: 0 for name in action_names}

    rel_paths = [
        os.path.relpath(file_path, args.smplx_dir)
        for file_path in file_paths
    ]
    frame_ids = []
    for fallback_id, file_path in enumerate(file_paths):
        stem = os.path.splitext(os.path.basename(file_path))[0]
        frame_ids.append(int(stem) if stem.isdigit() else fallback_id)
    frame_ids = np.asarray(frame_ids)

    (
        original_params,
        fused_params,
        fused_paths,
        fused_valid,
        merge_integrity_bad,
    ) = load_video_params(args, file_paths, rel_paths)
    hard_bad = ~fused_valid | merge_integrity_bad
    original_poses = extract_hand_poses(original_params)
    fused_poses = extract_hand_poses(fused_params)
    original_metrics = compute_pose_metrics(original_poses, frame_ids)
    fused_metrics = compute_pose_metrics(fused_poses, frame_ids)
    original_local, original_mean, original_max = original_metrics
    fused_local, fused_mean, fused_max = fused_metrics

    thresholds = (
        robust_thresholds(
            fused_local, args.temporal_threshold, args.mad_scale
        ),
        robust_thresholds(
            fused_mean, args.motion_mean_threshold, args.mad_scale
        ),
        robust_thresholds(
            fused_max, args.motion_max_threshold, args.mad_scale
        ),
    )
    local_thresholds, mean_thresholds, max_thresholds = thresholds
    temporal_bad = (
        np.isfinite(fused_local)
        & (fused_local >= local_thresholds[None, :])
        & (
            ~np.isfinite(original_local)
            | (fused_local >= original_local + args.temporal_margin)
        )
    )
    motion_transition_bad = (
        (
            np.isfinite(fused_mean)
            & (fused_mean >= mean_thresholds[None, :])
            & (fused_mean >= original_mean + args.motion_margin)
        )
        | (
            np.isfinite(fused_max)
            & (fused_max >= max_thresholds[None, :])
            & (fused_max >= original_max + args.motion_margin)
        )
    )
    motion_bad = transition_mask_to_frames(motion_transition_bad)

    blur_scores, hand_counts = compute_hand_observations(args, rel_paths)
    blur_bad = np.isfinite(blur_scores) & (
        blur_scores <= args.blur_threshold
    )
    detection_bad = hand_counts != 1
    low_confidence = (
        blur_bad
        | detection_bad
        | temporal_bad
        | motion_bad
        | hard_bad[:, None]
    )

    selection = select_hand_sources(
        original_poses,
        fused_poses,
        low_confidence,
        hard_bad,
        frame_ids,
        args.selection_margin,
    )

    for _ in range(args.selection_passes):
        selected_params = combine_params(
            original_params, fused_params, selection, hard_bad
        )
        selected_metrics = compute_pose_metrics(
            extract_hand_poses(selected_params), frame_ids
        )
        review_problem = detect_review_problems(
            selected_metrics,
            original_metrics,
            fused_metrics,
            thresholds,
            args.temporal_margin,
            args.motion_margin,
        )
        if not np.any(review_problem):
            break

        reviewed_selection = select_hand_sources(
            original_poses,
            fused_poses,
            review_problem,
            hard_bad,
            frame_ids,
            args.selection_margin,
            selection,
        )
        if np.array_equal(reviewed_selection, selection):
            break
        selection = reviewed_selection

    final_params = combine_params(
        original_params, fused_params, selection, hard_bad
    )
    final_metrics = compute_pose_metrics(
        extract_hand_poses(final_params), frame_ids
    )
    remaining_bad = detect_review_problems(
        final_metrics,
        original_metrics,
        fused_metrics,
        thresholds,
        args.temporal_margin,
        args.motion_margin,
    )

    interpolated = np.zeros_like(remaining_bad)
    for _ in range(args.interpolation_passes):
        pass_interpolated = interpolate_bad_segments(
            final_params,
            remaining_bad,
            frame_ids,
            args.max_interpolation_gap,
        )
        if not np.any(pass_interpolated):
            break
        interpolated |= pass_interpolated
        final_metrics = compute_pose_metrics(
            extract_hand_poses(final_params), frame_ids
        )
        remaining_bad = detect_review_problems(
            final_metrics,
            original_metrics,
            fused_metrics,
            thresholds,
            args.temporal_margin,
            args.motion_margin,
        )

    records = []
    action_counts = {name: 0 for name in action_names}
    for frame_idx, rel_path in enumerate(rel_paths):
        reasons = []
        if not fused_valid[frame_idx]:
            reasons.append("missing_or_invalid_fused_params")
        if merge_integrity_bad[frame_idx]:
            reasons.append("merge_integrity")
        if np.any(hand_counts[frame_idx] < 0):
            reasons.append("missing_or_invalid_wilor")
        elif np.any(hand_counts[frame_idx] == 0):
            reasons.append("missing_hand_detection")
        elif np.any(hand_counts[frame_idx] > 1):
            reasons.append("duplicate_hand_detection")
        if np.any(blur_bad[frame_idx]):
            reasons.append("blur")
        if np.any(temporal_bad[frame_idx]):
            reasons.append("temporal_jump")
        if np.any(motion_bad[frame_idx]):
            reasons.append("adjacent_motion_jump")
        if np.any(remaining_bad[frame_idx]):
            reasons.append("unresolved_after_review")

        original_hands = [
            HAND_SPECS[idx][0].replace("_hand_pose", "")
            for idx in np.flatnonzero(selection[frame_idx])
        ]
        interpolated_hands = [
            HAND_SPECS[idx][0].replace("_hand_pose", "")
            for idx in np.flatnonzero(interpolated[frame_idx])
        ]
        if interpolated_hands:
            action = "interpolated"
        elif len(original_hands) == 2:
            action = "original"
        elif len(original_hands) == 1:
            action = "mixed"
        else:
            action = "fused"

        output_path = os.path.join(args.output_dir, rel_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if action == "fused":
            shutil.copy2(fused_paths[frame_idx], output_path)
        elif action == "original":
            shutil.copy2(file_paths[frame_idx], output_path)
        else:
            temporary_path = output_path + ".tmp"
            with open(temporary_path, "wb") as file:
                np.savez(file, **final_params[frame_idx])
            os.replace(temporary_path, output_path)

        action_counts[action] += 1
        if reasons or action != "fused":
            records.append(
                {
                    "frame": rel_path,
                    "reasons": reasons,
                    "action": action,
                    "original_hands": original_hands,
                    "interpolated_hands": interpolated_hands,
                }
            )

    return len(file_paths), records, action_counts


def main(args):
    output_dir = os.path.abspath(args.output_dir)
    input_dirs = [
        os.path.abspath(args.smplx_dir),
        os.path.abspath(args.smplx_wilor_dir),
        os.path.abspath(args.image_dir),
        os.path.abspath(args.wilor_dir),
    ]
    for input_dir in input_dirs:
        if os.path.commonpath([output_dir, input_dir]) == input_dir:
            raise ValueError(
                "output_dir must not be inside an input directory: "
                f"{input_dir}"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    if args.video_mode:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_args = argparse.Namespace(**vars(args))
            source_roots = {
                "smplx_dir": args.smplx_dir,
                "smplx_wilor_dir": args.smplx_wilor_dir,
                "wilor_dir": args.wilor_dir,
            }

            for arg_name, source_root in source_roots.items():
                temp_root = os.path.join(temp_dir, arg_name)
                setattr(temp_args, arg_name, temp_root)
                video_paths = sorted(
                    glob(os.path.join(source_root, "**", "*.npz"), recursive=True)
                )
                for video_path in video_paths:
                    rel_path = os.path.relpath(video_path, source_root)
                    frame_dir = os.path.join(
                        temp_root, os.path.splitext(rel_path)[0]
                    )
                    os.makedirs(frame_dir, exist_ok=True)
                    with np.load(video_path, allow_pickle=True) as data:
                        frame_names = data["frame_names"].astype(str)
                        valid = data["valid"].astype(bool)
                        values = {
                            key: data[key].copy()
                            for key in data.files
                            if key not in {"frame_names", "valid"}
                        }
                        for frame_idx in np.flatnonzero(valid):
                            frame_path = os.path.join(
                                frame_dir, f"{frame_names[frame_idx]}.npz"
                            )
                            if arg_name == "wilor_dir":
                                np.savez(frame_path, values["arr_0"][frame_idx])
                            else:
                                np.savez(
                                    frame_path,
                                    **{
                                        key: value[frame_idx]
                                        for key, value in values.items()
                                    },
                                )

            temp_args.output_dir = os.path.join(temp_dir, "output")
            temp_args.video_mode = False
            main(temp_args)

            input_video_paths = sorted(
                glob(
                    os.path.join(args.smplx_dir, "**", "*.npz"),
                    recursive=True,
                )
            )
            for video_path in input_video_paths:
                rel_path = os.path.relpath(video_path, args.smplx_dir)
                frame_dir = os.path.join(
                    temp_args.output_dir, os.path.splitext(rel_path)[0]
                )
                with np.load(video_path, allow_pickle=True) as data:
                    frame_names = data["frame_names"].astype(str)

                frames = []
                for frame_name in frame_names:
                    frame_path = os.path.join(frame_dir, f"{frame_name}.npz")
                    frames.append(
                        load_npz(frame_path)
                        if os.path.exists(frame_path)
                        else None
                    )

                valid = np.asarray(
                    [params is not None for params in frames], dtype=bool
                )
                valid_frames = [
                    params for params in frames if params is not None
                ]
                output_params = {
                    "frame_names": frame_names,
                    "valid": valid,
                }
                if valid_frames:
                    for key in valid_frames[0]:
                        values = [params[key] for params in valid_frames]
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

                output_path = os.path.join(args.output_dir, rel_path)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                temporary_path = output_path + ".tmp"
                with open(temporary_path, "wb") as file:
                    np.savez_compressed(file, **output_params)
                os.replace(temporary_path, output_path)

            shutil.copy2(
                os.path.join(temp_args.output_dir, "_bad_hand_frames.json"),
                os.path.join(args.output_dir, "_bad_hand_frames.json"),
            )
        return

    video_dirs = sorted(
        root
        for root, _, files in os.walk(args.smplx_dir)
        if any(filename.endswith(".npz") for filename in files)
    )
    print(f"Found {len(video_dirs)} video directories.")

    action_names = ["fused", "original", "mixed", "interpolated"]
    total_frames = 0
    records = []
    action_counts = {name: 0 for name in action_names}
    for video_dir in tqdm(video_dirs, desc="Videos"):
        frame_count, video_records, video_actions = process_video(
            args, video_dir
        )
        total_frames += frame_count
        records.extend(video_records)
        for action, count in video_actions.items():
            action_counts[action] += count

    reason_counts = {}
    for record in records:
        for reason in record["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    report = {
        "total_frames": total_frames,
        "reviewed_frames": len(records),
        "action_counts": action_counts,
        "reason_counts": reason_counts,
        "frames": records,
    }
    report_path = os.path.join(args.output_dir, "_bad_hand_frames.json")
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"Done. Processed {total_frames} frames.")
    print(f"Final actions: {action_counts}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Review WiLoR-fused SMPL-X hands, select each hand source "
            "independently, and interpolate short unresolved segments."
        )
    )
    parser.add_argument("--smplx_dir", required=True)
    parser.add_argument("--video_mode", action="store_true", default=False)
    parser.add_argument("--smplx_wilor_dir", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--wilor_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--blur_threshold", type=float, default=100.0)
    parser.add_argument("--temporal_threshold", type=float, default=10.0)
    parser.add_argument("--temporal_margin", type=float, default=5.0)
    parser.add_argument("--motion_mean_threshold", type=float, default=12.0)
    parser.add_argument("--motion_max_threshold", type=float, default=30.0)
    parser.add_argument("--motion_margin", type=float, default=5.0)
    parser.add_argument("--selection_margin", type=float, default=3.0)
    parser.add_argument("--mad_scale", type=float, default=6.0)
    parser.add_argument("--selection_passes", type=int, default=2)
    parser.add_argument("--max_interpolation_gap", type=int, default=5)
    parser.add_argument("--interpolation_passes", type=int, default=2)
    args = parser.parse_args()
    main(args)
