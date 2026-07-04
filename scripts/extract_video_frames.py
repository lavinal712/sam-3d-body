import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob

import numpy as np
from decord import VideoReader, cpu
from PIL import Image
from tqdm import tqdm


VIDEO_EXTENSIONS = ["*.mp4", "*.mov", "*.mkv", "*.MP4", "*.MOV", "*.MKV"]


def process_video(video_path, video_folder, output_folder, args):
    rel_path = os.path.relpath(video_path, video_folder)
    rel_stem = os.path.splitext(rel_path)[0]
    output_folder = os.path.join(output_folder, rel_stem)
    os.makedirs(output_folder, exist_ok=True)

    try:
        video_reader = VideoReader(video_path, ctx=cpu(0), num_threads=args.num_threads)
    except Exception as e:
        print(f"Error reading video {video_path}: {e}")
        return video_path, e

    num_frames = len(video_reader)
    frame_indices = list(np.arange(0, num_frames, args.stride))

    if not args.overwrite:
        frame_indices = [
            idx for idx in frame_indices
            if not os.path.exists(os.path.join(output_folder, f"{idx:08d}.{args.extension}"))
        ]
    
    for start_idx in range(0, len(frame_indices), args.batch_size):
        batch_indices = frame_indices[start_idx: start_idx + args.batch_size]
        
        try:
            batch_frames = video_reader.get_batch(batch_indices).asnumpy()
        except Exception as e:
            print(f"Error getting batch of frames for {video_path}: {e}")
            return video_path, e

        for frame_idx, frame in zip(batch_indices, batch_frames):
            frame_path = os.path.join(output_folder, f"{frame_idx:08d}.{args.extension}")

            try:
                frame = Image.fromarray(frame.astype(np.uint8))
                if args.extension in ["jpg", "jpeg"]:
                    frame.save(frame_path, quality=args.quality)
                else:
                    frame.save(frame_path)
            except Exception as e:
                print(f"Error saving frame {frame_path}: {e}")
                return video_path, e

    return video_path, None


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)

    video_list = sorted([
        video
        for ext in VIDEO_EXTENSIONS
        for video in glob(os.path.join(args.video_folder, "**", ext), recursive=True)
    ])

    with ThreadPoolExecutor(max_workers=args.num_processes) as executor:
        futures = [
            executor.submit(process_video, video_path, args.video_folder, args.output_folder, args)
            for video_path in video_list
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing videos"):
            video_path, error = future.result()
            if error is not None:
                print(f"Error processing video {video_path}: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_folder",
        required=True,
        type=str,
        help="Path to video folder",
    )
    parser.add_argument(
        "--output_folder",
        required=True,
        type=str,
        help="Path to output folder",
    )
    parser.add_argument(
        "--num_processes",
        default=4,
        type=int,
        help="Number of processes used for multiprocessing (default: 4)",
    )
    parser.add_argument(
        "--num_threads",
        default=4,
        type=int,
        help="Number of decoding threads used by decord (default: 4)",
    )
    parser.add_argument(
        "--stride",
        default=1,
        type=int,
        help="Stride of the video frames (default: 1)",
    )
    parser.add_argument(
        "--batch_size",
        default=64,
        type=int,
        help="Number of frames decoded per batch for each video",
    )
    parser.add_argument(
        "--extension",
        default="jpg",
        type=str,
        choices=["jpg", "jpeg", "png"],
        help="Extension of the output frames (default: jpg)",
    )
    parser.add_argument(
        "--quality",
        default=95,
        type=int,
        help="Quality of the output frames (default: 95)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing frames",
    )
    args = parser.parse_args()

    main(args)
