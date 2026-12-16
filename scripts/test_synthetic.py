import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from core.scene_graph import SceneGraph
from core.router import TwoTierRouter

def make_unit_vec(seed: int, dim: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)

def main():
    sg = SceneGraph()
    router = TwoTierRouter(tau_sim=0.35, tau_margin=1.15, decay_lambda=0.002)

    emb_fridge = make_unit_vec(10)
    emb_desk = make_unit_vec(20)
    emb_chair_desk = make_unit_vec(30)
    emb_chair_hall = make_unit_vec(40)

    id_fridge = sg.add_or_merge_detection(
        "refrigerator", [4.0, 1.0, 0.9], [0.8, 0.8, 1.8], emb_fridge, timestamp=0.0, confidence=0.95 
    )

    id_desk = sg.add_or_merge_detection(
        "desk", [1.5, 2.0, 0.75], [1.4, 0.7, 0.75], emb_desk, timestamp=0.0, confidence=0.92
    )

    id_chair_desk = sg.add_or_merge_detection(
        "office chair", [1.5, 1.3, 0.5], [0.6, 0.6, 0.9], emb_chair_desk, timestamp=0.0, confidence=0.89
    )

    id_chair_hall = sg.add_or_merge_detection(
        "office chair", [0.0, -2.0, 0.5], [0.6, 0.6, 0.9], emb_chair_hall, timestamp=0.0, confidence=0.88
    )

    print("[TEST 1] DIRECT STATIC OBJECT (TIER 1)")
    res1 = router.query("Take me to the fridge", emb_fridge, sg, current_time=120.0)
    print(res1, "\n")

    print("="*20)

    emb_generic_chair = 0.5 * emb_chair_desk + 0.5 * emb_chair_hall
    print("[TEST 2] AMBIGUOUS RELATIONAL QUERY (TIER 2)")
    res2 = router.query("Go to the chair next to the desk", emb_generic_chair, sg, current_time=15.0)
    print(res2, "\n")

    print("="*20)

    print("[TEST 3] MOVED CHAIR / FRUSTRUM STALENESS + WORSE CASE FLAG")
    print("Wheelchair drives past (0,0); Looking south (-pi/2) toward Chair #4, and sees Nothing")
    stale_ids = sg.update_frustum_staleness(
        camera_xy=(0.0, 0.0), camera_yaw=-1.57, detected_ids_this_frame=[]
    )

    print("="*20)

    print(f"Newly marked stale nodes: {stale_ids}")
    print("Query specifically for a chair near the hallway (or slightly perturbed chair query)")
    res3 = router.query("Park by the hallway chair", emb_chair_hall, sg, current_time=30.0)
    print(res3)


if __name__ == "__main__":
    main()
