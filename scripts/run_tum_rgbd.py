import os
import sys
import tarfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.scene_graph import SceneGraph
from core.perception import OpenVocabPerception
from core.router import TwoTierRouter
from core.accessibility import AccessibilitySolver
from scripts.load_tum_from_tgz import load_tum_from_tgz


FR1_INTRINSICS = (517.3, 516.5, 318.6, 255.3)

test_queries = [
    "Take me to the computer monitor",
    "Go to the office chair next to the desk",
    "Where can I throw away trash?",
]


def update_2d_occupancy(
        grid: np.ndarray,
        depth_m: np.ndarray,
        cam_xyz: np.ndarray,
        cam_quat: np.ndarray,
        intrinsics: tuple,
        res: float = 0.05,
        origin_xy: tuple = (-5.0,-5.0),
):
    fx, fy, cx, cy = intrinsics
    rot = Rotation.from_quat(cam_quat).as_matrix()

    v_idx, u_idx = np.where((depth_m[::8, ::8] > 0.3) & (depth_m[::8, ::8] < 4.0))
    v_idx, u_idx = v_idx * 8, u_idx * 8
    z = depth_m[v_idx, u_idx]

    x = (u_idx - cx) * z / fx
    y = (v_idx - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=0)
    pts_map = (rot @ pts_cam).T + cam_xyz

    obstacles = pts_map[(pts_map[:, 2] > 0.2) & (pts_map[:,2] <1.4)]
    cols = ((obstacles[:, 0] - origin_xy[0]) / res).astype(int)
    rows = ((obstacles[:, 1] - origin_xy[1]) / res).astype(int)

    valid = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
    grid[rows[valid], cols[valid]] = 100



def main():
    tgz_path = os.path.join(os.path.dirname(__file__), "..", "sample_input", "rgbd_dataset_freiburg1_desk.tgz")
    if not os.path.exists(tgz_path):
        print(f"Dataset not found at {tgz_path}. Place your TUM .tgz file in data/ first.")
        return

    print("Loading OpenVocabPerception (YOLO-World + MobileCLIP)")
    perception = OpenVocabPerception()
    sg = SceneGraph(merge_distance=0.50, edge_distance=1.5)
    router = TwoTierRouter(tau_sim=0.25, tau_margin=1.12, decay_lambda=0.002)
    solver = AccessibilitySolver()

    occupancy_grid = np.zeros((200,200), dtype=np.uint8)
    last_ts = 0.0

    print("\nBuilding 3D Scene Graph directly from .tgz")
    for frame_idx, (ts, bgr, depth_m, xyz, quat) in enumerate(load_tum_from_tgz(tgz_path, step=20)):
        last_ts = ts
        update_2d_occupancy(occupancy_grid, depth_m, xyz, quat, FR1_INTRINSICS)

        detections = perception.process_rgbd_frame(bgr, depth_m, xyz, quat, FR1_INTRINSICS)
        seen_ids = []
        for det in detections:
            nid = sg.add_or_merge_detection(
                label=det["label"],
                xyz=det["xyz"],
                bbox_size=det["bbox_size"],
                embedding=det["embedding"],
                timestamp=ts,
                confidence=det["confidence"],
            )
            seen_ids.append(nid)

        yaw = Rotation.from_quat(quat).as_euler("xyz")[2]
        sg.update_frustum_staleness((float(xyz[0]), float(xyz[1])), yaw, seen_ids)

        if frame_idx % 5 == 0:
            print(f"\tProcessed {frame_idx + 1} keyframes\tScene Graph Nodes: {len(sg.nodes)}")

    print()
    print("="*20)
    print("\nBuilt 3D Scene Graph Nodes")
    for nid, node in sg.nodes.items():
        print(
            f"\tNode #{nid}: {node.label:14s} | xyz={np.round(node.xyz, 2)} "
            f"| obs={node.observation_count} | stale={node.stale}"
        )

    print()
    print("="*20)
    print("End to end Query")
    for q in test_queries:
        q_emb = perception.encode_text(q)
        decision = router.query(q, q_emb, sg, current_time=last_ts + 10.0)
        print(f"\nQuery: '{q}'")
        print(f"\tRouter Decision: {decision}")

        if decision.target_node_id is not None:
            target_node = sg.nodes[decision.target_node_id]
            nav_goal = solver.solve_goal(
                target_node=target_node,
                needs_reobservation=decision.needs_reobservation,
                intent=decision.intent,
                occupancy_grid=occupancy_grid,
            )
            print(f"  Wheelchair Goal: {nav_goal}")


if __name__ == "__main__":
    main()