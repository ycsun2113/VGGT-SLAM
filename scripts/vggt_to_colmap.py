"""
Convert VGGT-SLAM outputs to COLMAP format for use with 3D Gaussian Splatting.

Creates a COLMAP-compatible directory structure:
    output_dir/
    ├── images/           (symlinks to original images)
    ├── sparse/0/
    │   ├── cameras.txt   (camera intrinsics)
    │   ├── images.txt    (camera poses)
    │   └── points3D.txt  (sparse 3D points from npz files)

Usage:
    python scripts/vggt_to_colmap.py \
        --poses_file outputs/scan_03_sub60_all_poses.txt \
        --image_folder /path/to/rgb/images \
        --output colmap_output \
        --fx 1344.35 --fy 1344.35 --cx 957.94 --cy 707.85 \
        --image_width 1920 --image_height 1440

    Then run 3DGS:
        python train.py -s colmap_output
"""

import argparse
import os
import re
import glob
import struct
import shutil

import numpy as np
from scipy.spatial.transform import Rotation as R


def parse_args():
    parser = argparse.ArgumentParser(description="Convert VGGT-SLAM outputs to COLMAP format")
    parser.add_argument("--poses_file", required=True, type=str,
                        help="Path to VGGT-SLAM poses .txt file")
    parser.add_argument("--image_folder", required=True, type=str,
                        help="Path to original image folder")
    parser.add_argument("--npz_dir", type=str, default=None,
                        help="Directory with per-frame .npz point clouds (for sparse points). "
                             "If not provided, creates an empty points3D.")
    parser.add_argument("--output", "-o", type=str, default="colmap_output",
                        help="Output directory (default: colmap_output)")

    # Camera intrinsics (required for COLMAP)
    parser.add_argument("--fx", type=float, default=None, help="Focal length x")
    parser.add_argument("--fy", type=float, default=None, help="Focal length y")
    parser.add_argument("--cx", type=float, default=None, help="Principal point x")
    parser.add_argument("--cy", type=float, default=None, help="Principal point y")
    parser.add_argument("--image_width", type=int, default=None, help="Image width")
    parser.add_argument("--image_height", type=int, default=None, help="Image height")

    # Point cloud options
    parser.add_argument("--max_points", type=int, default=100000,
                        help="Maximum number of 3D points to include (default: 100000)")
    parser.add_argument("--voxel_size", type=float, default=0.01,
                        help="Voxel size for downsampling sparse points (default: 0.01)")

    # Image handling
    parser.add_argument("--copy_images", action="store_true",
                        help="Copy images instead of creating symlinks")
    
    # Format
    parser.add_argument("--binary", action="store_true",
                        help="Output COLMAP binary format instead of text")

    return parser.parse_args()


def read_poses(poses_file):
    """
    Read VGGT-SLAM poses file.
    Format: frame_id tx ty tz qx qy qz qw
    
    Note from decompose_camera in VGGT-SLAM:
        R = inv(R_rq), t = -R @ inv(K) @ P[:,3]
    The decomposition extracts the camera extrinsic [R|t] from the projection
    matrix P = K[R|t]. So R rotates world-to-camera and t is the translation.
    The output quaternion encodes this R, and (tx,ty,tz) = t.
    """
    poses = []
    with open(poses_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            values = [float(v) for v in line.split()]
            if len(values) != 8:
                continue
            frame_id, tx, ty, tz, qx, qy, qz, qw = values
            poses.append({
                'frame_id': int(frame_id),
                'tx': tx, 'ty': ty, 'tz': tz,
                'qx': qx, 'qy': qy, 'qz': qz, 'qw': qw,
            })
    return poses


def find_image_for_frame(image_folder, frame_id):
    """Find the image file corresponding to a frame ID."""
    for ext in ['.png', '.jpg', '.jpeg', '.JPG', '.PNG']:
        for pattern in [f"{frame_id}{ext}", f"frame_{frame_id:04d}{ext}",
                        f"frame_{frame_id:05d}{ext}", f"{frame_id:04d}{ext}",
                        f"{frame_id:06d}{ext}"]:
            path = os.path.join(image_folder, pattern)
            if os.path.exists(path):
                return path, os.path.basename(path)
    return None, None


def detect_image_size(image_folder):
    """Detect image dimensions from the first image in the folder."""
    from PIL import Image
    exts = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG')
    for ext in exts:
        images = glob.glob(os.path.join(image_folder, ext))
        if images:
            img = Image.open(images[0])
            return img.size  # (width, height)
    return None


def estimate_intrinsics(width, height):
    """Estimate reasonable camera intrinsics if not provided."""
    # Common heuristic: focal length ≈ max(width, height)
    f = max(width, height)
    fx = fy = float(f)
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def create_sparse_points(npz_dir, image_folder, max_points=100000, voxel_size=0.01):
    """Create a sparse 3D point cloud from VGGT-SLAM .npz files."""
    try:
        import open3d as o3d
    except ImportError:
        print("WARNING: open3d not available, creating empty points3D")
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

    npz_files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not npz_files:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

    # Sample a subset of frames for efficiency
    step = max(1, len(npz_files) // 50)  # Use ~50 frames max
    npz_files = npz_files[::step]

    all_points = []
    all_colors = []

    for npz_path in npz_files:
        data = np.load(npz_path)
        pointcloud = data['pointcloud']
        mask = data['mask']
        H, W = pointcloud.shape[:2]

        points = pointcloud[mask]
        valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) < 100.0)
        points = points[valid]

        # Get colors from image
        frame_match = re.search(r'(\d+(?:\.\d+)?)', os.path.basename(npz_path))
        if frame_match and image_folder:
            frame_id = int(float(frame_match.group(1)))
            img_path, _ = find_image_for_frame(image_folder, frame_id)
            if img_path:
                from PIL import Image
                img = np.array(Image.open(img_path).convert("RGB").resize((W, H)))
                colors = img[mask][valid]
                all_colors.append(colors)
            else:
                all_colors.append(np.full((len(points), 3), 128, dtype=np.uint8))
        else:
            all_colors.append(np.full((len(points), 3), 128, dtype=np.uint8))

        all_points.append(points)

    if not all_points:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

    all_points = np.concatenate(all_points, axis=0)
    all_colors = np.concatenate(all_colors, axis=0)

    # Voxel downsample
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points.astype(np.float64))
    if all_colors.max() > 1.0:
        pcd.colors = o3d.utility.Vector3dVector(all_colors.astype(np.float64) / 255.0)
    else:
        pcd.colors = o3d.utility.Vector3dVector(all_colors.astype(np.float64))

    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    # Remove outliers
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    points = np.asarray(pcd.points)
    colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)

    # Limit total points
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]
        colors = colors[idx]

    return points, colors


def write_cameras_txt(path, camera_id, model, width, height, params):
    """Write COLMAP cameras.txt file."""
    with open(path, 'w') as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: 1\n")
        params_str = " ".join(f"{p:.10f}" for p in params)
        f.write(f"{camera_id} {model} {width} {height} {params_str}\n")


def write_images_txt(path, images_data):
    """
    Write COLMAP images.txt file.
    Format: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
    Followed by a line of 2D points (empty for us).
    """
    with open(path, 'w') as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(images_data)}\n")
        for img in images_data:
            f.write(f"{img['id']} {img['qw']:.10f} {img['qx']:.10f} {img['qy']:.10f} "
                    f"{img['qz']:.10f} {img['tx']:.10f} {img['ty']:.10f} {img['tz']:.10f} "
                    f"{img['camera_id']} {img['name']}\n")
            f.write("\n")  # Empty 2D points line


def write_points3d_txt(path, points, colors):
    """Write COLMAP points3D.txt file."""
    with open(path, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(points)}\n")
        for i in range(len(points)):
            x, y, z = points[i]
            r, g, b = colors[i]
            # error=0.0, empty track
            f.write(f"{i+1} {x:.10f} {y:.10f} {z:.10f} {int(r)} {int(g)} {int(b)} 0.0\n")


def write_cameras_bin(path, camera_id, model_id, width, height, params):
    """Write COLMAP cameras.bin file."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', 1))  # num cameras
        f.write(struct.pack('<I', camera_id))
        f.write(struct.pack('<i', model_id))  # PINHOLE=1
        f.write(struct.pack('<QQ', width, height))
        for p in params:
            f.write(struct.pack('<d', p))


def write_images_bin(path, images_data):
    """Write COLMAP images.bin file."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(images_data)))
        for img in images_data:
            f.write(struct.pack('<I', img['id']))
            f.write(struct.pack('<dddd', img['qw'], img['qx'], img['qy'], img['qz']))
            f.write(struct.pack('<ddd', img['tx'], img['ty'], img['tz']))
            f.write(struct.pack('<I', img['camera_id']))
            name_bytes = img['name'].encode('utf-8') + b'\x00'
            f.write(name_bytes)
            f.write(struct.pack('<Q', 0))  # num 2D points = 0


def write_points3d_bin(path, points, colors):
    """Write COLMAP points3D.bin file."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(points)))
        for i in range(len(points)):
            x, y, z = points[i]
            r, g, b = colors[i]
            f.write(struct.pack('<Q', i + 1))  # point3D_id
            f.write(struct.pack('<ddd', x, y, z))
            f.write(struct.pack('<BBB', int(r), int(g), int(b)))
            f.write(struct.pack('<d', 0.0))  # error
            f.write(struct.pack('<Q', 0))  # track length = 0


def main():
    args = parse_args()

    # Read poses
    poses = read_poses(args.poses_file)
    print(f"Read {len(poses)} poses from {args.poses_file}")

    # Detect image size if not provided
    if args.image_width is None or args.image_height is None:
        size = detect_image_size(args.image_folder)
        if size:
            args.image_width, args.image_height = size
            print(f"Detected image size: {args.image_width}x{args.image_height}")
        else:
            print("ERROR: Could not detect image size. Provide --image_width and --image_height")
            return

    # Estimate intrinsics if not provided
    if args.fx is None:
        args.fx, args.fy, args.cx, args.cy = estimate_intrinsics(args.image_width, args.image_height)
        print(f"Using estimated intrinsics: fx={args.fx:.2f}, fy={args.fy:.2f}, "
              f"cx={args.cx:.2f}, cy={args.cy:.2f}")
        print("  (For better results, provide actual intrinsics with --fx --fy --cx --cy)")
    else:
        if args.fy is None:
            args.fy = args.fx
        if args.cx is None:
            args.cx = args.image_width / 2.0
        if args.cy is None:
            args.cy = args.image_height / 2.0
        print(f"Using provided intrinsics: fx={args.fx:.2f}, fy={args.fy:.2f}, "
              f"cx={args.cx:.2f}, cy={args.cy:.2f}")

    # Create output directories
    images_dir = os.path.join(args.output, "images")
    sparse_dir = os.path.join(args.output, "sparse", "0")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    # Match poses to images and create image list
    images_data = []
    missing_count = 0
    for i, pose in enumerate(poses):
        frame_id = pose['frame_id']
        img_path, img_name = find_image_for_frame(args.image_folder, frame_id)

        if img_path is None:
            missing_count += 1
            continue

        # Copy or symlink image
        dst_path = os.path.join(images_dir, img_name)
        if not os.path.exists(dst_path):
            if args.copy_images:
                shutil.copy2(img_path, dst_path)
            else:
                os.symlink(os.path.abspath(img_path), dst_path)

        # COLMAP convention: qw, qx, qy, qz (world-to-camera rotation)
        # VGGT-SLAM output: qx, qy, qz, qw (from decompose_camera which gives world-to-camera)
        images_data.append({
            'id': i + 1,  # COLMAP uses 1-based IDs
            'qw': pose['qw'],
            'qx': pose['qx'],
            'qy': pose['qy'],
            'qz': pose['qz'],
            'tx': pose['tx'],
            'ty': pose['ty'],
            'tz': pose['tz'],
            'camera_id': 1,
            'name': img_name,
        })

    if missing_count > 0:
        print(f"WARNING: {missing_count} poses had no matching image (skipped)")
    print(f"Matched {len(images_data)} poses to images")

    # Create sparse 3D points
    if args.npz_dir and os.path.isdir(args.npz_dir):
        print(f"Creating sparse point cloud from {args.npz_dir}...")
        points3d, colors3d = create_sparse_points(
            args.npz_dir, args.image_folder,
            max_points=args.max_points, voxel_size=args.voxel_size
        )
        print(f"  Sparse points: {len(points3d):,}")
    else:
        print("No npz_dir provided, creating empty points3D")
        points3d = np.zeros((0, 3))
        colors3d = np.zeros((0, 3), dtype=np.uint8)

    # Write COLMAP files
    ext = "bin" if args.binary else "txt"
    params = [args.fx, args.fy, args.cx, args.cy]

    if args.binary:
        write_cameras_bin(os.path.join(sparse_dir, f"cameras.{ext}"), 1, 1,
                          args.image_width, args.image_height, params)
        write_images_bin(os.path.join(sparse_dir, f"images.{ext}"), images_data)
        write_points3d_bin(os.path.join(sparse_dir, f"points3D.{ext}"), points3d, colors3d)
    else:
        write_cameras_txt(os.path.join(sparse_dir, f"cameras.{ext}"), 1, "PINHOLE",
                          args.image_width, args.image_height, params)
        write_images_txt(os.path.join(sparse_dir, f"images.{ext}"), images_data)
        write_points3d_txt(os.path.join(sparse_dir, f"points3D.{ext}"), points3d, colors3d)

    print(f"\nCOLMAP output saved to: {args.output}/")
    print(f"  cameras.{ext}: 1 camera (PINHOLE {args.image_width}x{args.image_height})")
    print(f"  images.{ext}: {len(images_data)} images")
    print(f"  points3D.{ext}: {len(points3d):,} points")
    print(f"  images/: {len(images_data)} {'copied' if args.copy_images else 'symlinked'} images")
    print(f"\nTo run 3D Gaussian Splatting:")
    print(f"  python train.py -s {args.output}")


if __name__ == "__main__":
    main()
