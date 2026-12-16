from dataclasses import dataclass, field, asdict
import json
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

DYNAMIC_CLASSES = {
    "chair", "office chair", "armchair", "stool", "box", "backpack", "trash can", "cart", "person", "door"
}

@dataclass
class ObjectNode:
    node_id: int
    label: str
    xyz: np.ndarray
    bbox_size: np.ndarray
    embedding: np.ndarray
    last_seen: float
    confidence: float
    is_dynamic: bool
    stale: bool = False
    observation_count: int = 1


    def to_compact_dict(self, neighbor_labels: List[str]) -> dict:
        return {
            "id": self.node_id,
            "label": self.label,
            "xyz": [round(float(v), 2) for v in self.xyz],
            "dynamic": self.is_dynamic,
            "stale": self.stale,
            "near": neighbor_labels,
        }

class SceneGraph:
    def __init__(self, 
                 merge_distance: float = 0.45, 
                 edge_distance: float = 1.5):
        self.nodes: Dict[int, ObjectNode] = {}
        self.edges: Dict[int, List[int]] = {}
        self.merge_distance = merge_distance
        self.edge_distance = edge_distance
        self._next_id = 1

    def add_or_merge_detection(
            self,
            label: str,
            xyz: np.ndarray,
            bbox_size: np.ndarray,
            embedding: np.ndarray,
            timestamp: float,
            confidence: float,
    ) -> int:
        xyz = np.asarray(xyz, dtype=np.float32)
        bbox_size = np.asarray(bbox_size, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        emb = embedding / (norm + 1e-8)

        best_id = None
        best_dist = float("inf")

        for nid, node in self.nodes.items():
            if node.label.lower() == label.lower():
                dist = float(np.linalg.norm(node.xyz - xyz))

                if dist < self.merge_distance and dist < best_dist:
                    best_dist = dist
                    best_id = nid

        if best_id is not None:
            node = self.nodes[best_id]
            n = node.observation_count
            node.xyz = (node.xyz * n + xyz) / (n + 1)
            node.bbox_size = (node.bbox_size * n + bbox_size) / (n + 1)
            blended_emb = node.embedding * n + emb
            node.embedding = blended_emb / (np.linalg.norm(blended_emb) + 1e-8)
            node.last_seen = timestamp
            node.confidence = max(node.confidence, confidence)
            node.stale = False
            node.observation_count += 1
            self._rebuild_edges()
            return best_id

        nid = self._next_id
        self._next_id += 1
        is_dyn = label.lower() in DYNAMIC_CLASSES
        self.nodes[nid] = ObjectNode(
            node_id=nid,
            label=label,
            xyz=xyz,
            bbox_size=bbox_size,
            embedding=emb,
            last_seen=timestamp,
            confidence=confidence,
            is_dynamic=is_dyn,
            stale=False,
        )
        self._rebuild_edges()
        return nid

    def update_frustum_staleness(self,
                                  camera_xy: Tuple[float, float],
                                  camera_yaw: float,
                                  detected_ids_this_frame: List[int],
                                  hfov_deg: float = 90.0,
                                  max_range: float = 3.5,
                                  ) -> List[int]:

        newly_stale = []
        cx, cy = camera_xy
        half_fov = math.radians(hfov_deg / 2.0)
        detected_set = set(detected_ids_this_frame)

        for nid, node in self.nodes.items():
            if not node.is_dynamic or nid in detected_set:
                continue

            dx = float(node.xyz[0]) - cx
            dy = float(node.xyz[1]) - cy
            dist = math.hypot(dx, dy)
            if dist > max_range or dist < 0.25:
                continue

            angle_to_node = math.atan2(dy, dx)
            angle_diff = (angle_to_node - camera_yaw + math.pi) % (2 * math.pi)

            if abs(angle_diff) <= half_fov and not node.stale:
                node.stale = True
                newly_stale.append(nid)

        return newly_stale

    def _rebuild_edges(self) -> None:
        self.edges = {nid: [] for nid in self.nodes}
        ids = list(self.nodes.keys())

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                u, v = ids[i], ids[j]
                dist = float(np.linalg.norm(self.nodes[u].xyz - self.nodes[v].xyz))

                if dist <= self.edge_distance:
                    self.edges[u].append(v)
                    self.edges[v].append(u)

    def get_subgraph_context(self, candidate_ids: List[int]) -> str:
        items = []

        for nid in candidate_ids:
            if nid not in self.nodes:
                continue
            
            neighbor_labels = [
                f"{self.nodes[nb].label}" for nb in self.edges.get(nid, []) if nb in self.nodes
            ]

            items.append(self.nodes[nid].to_compact_dict(neighbor_labels))

        return json.dumps(items, indent=2)

