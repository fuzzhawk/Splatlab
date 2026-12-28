"""Second opinion on camera positions with COLMAP, for photos our own solver could not place. Usage: poses.py <folder with images/>"""
import json, sys
from pathlib import Path
import pycolmap

root = Path(sys.argv[1]); db = root / "db.db"
ext = pycolmap.FeatureExtractionOptions(); ext.max_image_size = 1600
pycolmap.extract_features(db, root / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=pycolmap.ImageReaderOptions(camera_model="RADIAL"), extraction_options=ext)
pycolmap.match_exhaustive(db)
maps = pycolmap.incremental_mapping(db, root / "images", root)
if not maps:
    sys.exit("COLMAP found no reconstruction")
rec = max(maps.values(), key=lambda m: m.num_reg_images())
rec.update_point_3d_errors(); cam = next(iter(rec.cameras.values())); f, cx, cy, k1, k2 = cam.params
n = len(list((root / "images").iterdir())); cams = [None] * n
for im in rec.images.values():
    if im.has_pose:
        m = im.cam_from_world().matrix(); cams[int(Path(im.name).stem)] = {"R": [float(v) for v in m[:, :3].reshape(-1)], "t": [float(v) for v in m[:, 3]]}
pts = [{"p": [float(v) for v in p.xyz], "c": [float(v) / 255 for v in p.color]} for p in rec.points3D.values() if p.track.length() >= 3 and p.error < 2]
json.dump({"w": cam.width, "h": cam.height, "K": {"f": f, "k1": k1, "k2": k2}, "cams": cams, "points": pts, "registered": sum(c is not None for c in cams), "medianError": rec.compute_mean_reprojection_error()}, open(root / "poses.json", "w"))
