import io
import tarfile
import cv2
import numpy as np

def load_tum_from_tgz(tgz_path: str, step: int=15):
    with tarfile.open(tgz_path, "r:gz") as tar:
        members = {m.name.split("/", 1)[1]: m for m in tar.getmembers() if "/" in m.name}

        def read_lines(rel_path: str):
            raw = tar.extractfile(members[rel_path]).read().decode("utf-8")
            return [line.strip().split() for line in raw.splitlines() if not line.startswith("#") and line.strip()]

        rgb_rows = read_lines("rgb.txt")
        depth_rows = [(float(r[0]), r[1]) for r in read_lines("depth.txt")]
        gt_rows = [(float(r[0]), np.array(r[1:4], dtype=np.float32), np.array(r[4:8], dtype=np.float32))
                  for r in read_lines("groundtruth.txt")]

        for ts_str, rgb_rel in rgb_rows[::step]:
            ts = float(ts_str)

            _, depth_rel = min(depth_rows, key=lambda d: abs(d[0] - ts))
            _, xyz, quat = min(gt_rows, key=lambda g: abs(g[0] - ts))

            rgb_bytes = np.frombuffer(tar.extractfile(members[rgb_rel]).read(), np.uint8)
            bgr_img = cv2.imdecode(rgb_bytes, cv2.IMREAD_COLOR)

            depth_bytes = np.frombuffer(tar.extractfile(members[depth_rel]).read(), np.uint8)
            depth_raw = cv2.imdecode(depth_bytes, cv2.IMREAD_UNCHANGED)
            depth_m = depth_raw.astype(np.float32) / 5000.0

            yield ts, bgr_img, depth_m, xyz, quat