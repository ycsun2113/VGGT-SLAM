"""
Merge VGGT-SLAM per-frame .npz point clouds into a single downsampled .ply file.

Usage:
    python scripts/merge_pointcloud.py \
        --npz_dir outputs/scan_03_sub60_all_poses_logs \
        --image_folder /path/to/images \
        --output output_map.ply \
        --voxel_size 0.01
"""

import argparse
import os
import glob
import re

import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d is required. Install: pip install open3d")
    exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow is required. Install: pip install Pillow")
    exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Merge VGGT-SLAM .npz point clouds into a .ply file")
    parser.add_argument("--npz_dir", required=True, type=str,
                        help="Directory containing per-frame .npz files from VGGT-SLAM")
    parser.add_argument("--image_folder", type=str, default=None,
                        help="Path to original image folder (for point colors). "
                             "If not provided, points will have no color.")
    parser.add_argument("--output", "-o", type=str, default="merged_pointcloud.ply",
                        help="Output .ply file path (default: merged_pointcloud.ply)")
    parser.add_argument("--voxel_size", type=float, default=0.005,
                        help="Voxel size for downsampling in meters (default: 0.005 = 5mm). "
                             "Increase for smaller file, decrease for more detail.")
    parser.add_argument("--remove_outliers", action="store_true",
                        help="Remove statistical outlier points")
    parser.add_argument("--max_frames", type=int, default=-1,
                        help="Maximum number of frames to process (-1 = all)")
    return parser.parse_args()


def extract_frame_id(filename):
    """Extract numeric frame ID from filename like '0.0.npz' -> 0"""
    match = re.search(r'(\d+(?:\.\d+)?)', os.path.basename(filename))
    if match:
        return float(match.group(1))
    return None


def find_image_for_frame(image_folder, frame_id):
    """Find the image file corresponding to a frame ID."""
    frame_int = int(frame_id)
    for ext in ['.png', '.jpg', '.jpeg', '.JPG', '.PNG']:
        # Try various naming patterns
        for pattern in [f"{frame_int}{ext}", f"frame_{frame_int:04d}{ext}",
                        f"frame_{frame_int:05d}{ext}", f"{frame_int:04d}{ext}",
                        f"{frame_int:06d}{ext}"]:
            path = os.path.join(image_folder, pattern)
            if os.path.exists(path):
                return path
    return None


def main():
    args = parse_args()

    # Find all npz files
    npz_files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    if not npz_files:
        print(f"ERROR: No .npz files found in {args.npz_dir}")
        return

    if args.max_frames > 0:
        npz_files = npz_files[:args.max_frames]

    print(f"Found {len(npz_files)} .npz files")

    all_points = []
    all_colors = []
    has_colors = args.image_folder is not None

    for i, npz_path in enumerate(npz_files):
        data = np.load(npz_path)
        pointcloud = data['pointcloud']  # (H, W, 3)
        mask = data['mask']  # (H, W) bool

        H, W = pointcloud.shape[:2]

        # Apply confidence mask
        points_masked = pointcloud[mask]  # (N, 3)

        # Filter out invalid points (NaN, inf, extreme values)
        valid = np.isfinite(points_masked).all(axis=1)
        norms = np.linalg.norm(points_masked, axis=1)
        valid &= norms < 100.0  # Remove points too far from origin
        points_masked = points_masked[valid]

        if len(points_masked) == 0:
            continue

        all_points.append(points_masked)

        # Get colors from corresponding image
        if has_colors:
            frame_id = extract_frame_id(npz_path)
            img_path = find_image_for_frame(args.image_folder, frame_id)
            if img_path is not None:
                img = np.array(Image.open(img_path).convert("RGB"))
                # Resize to match pointcloud resolution
                img_resized = np.array(Image.fromarray(img).resize((W, H), Image.BILINEAR))
                colors_masked = img_resized[mask][valid]
                all_colors.append(colors_masked)
            else:
                # No image found, use gray
                all_colors.append(np.full((len(points_masked), 3), 128, dtype=np.uint8))

        if (i + 1) % 50 == 0 or i == len(npz_files) - 1:
            print(f"  Processed {i+1}/{len(npz_files)} frames, "
                  f"total points so far: {sum(len(p) for p in all_points):,}")

    if not all_points:
        print("ERROR: No valid points found")
        return

    # Combine all points
    all_points = np.concatenate(all_points, axis=0)
    print(f"\nTotal points before downsampling: {len(all_points):,}")

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points.astype(np.float64))

    if has_colors and all_colors:
        all_colors = np.concatenate(all_colors, axis=0)
        if all_colors.max() > 1.0:
            all_colors = all_colors.astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(all_colors)

    # Voxel downsampling
    if args.voxel_size > 0:
        print(f"Downsampling with voxel size {args.voxel_size}m...")
        pcd = pcd.voxel_down_sample(voxel_size=args.voxel_size)
        print(f"Points after downsampling: {len(pcd.points):,}")

    # Remove outliers
    if args.remove_outliers:
        print("Removing outliers...")
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"Points after outlier removal: {len(pcd.points):,}")

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    o3d.io.write_point_cloud(args.output, pcd)
    file_size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSaved to: {args.output} ({file_size_mb:.1f} MB)")
    print(f"Final point count: {len(pcd.points):,}")


if __name__ == "__main__":
    main()
