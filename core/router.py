from dataclasses import dataclass
import json
import math
import time
from typing import Callable, List, Optional
import numpy as np
from core.scene_graph import ObjectNode, SceneGraph


@dataclass
class RetrievalDecision:
    target_node_id: Optional[int]
    tier_used: str
    effective_score: float
    needs_reobservation: bool
    intent: str
    latency_ms: float
    reasoning: str


class TwoTierRouter:
    def __init__(
            self,
            tau_sim: float = 0.28,
            tau_margin: float = 1.15,
            decay_lambda: float = 0.002,
            top_k: int = 5,
            slm_callback: Optional[Callable[[str, str], dict]] = None
    ):
        self.tau_sim = tau_sim
        self.tau_margin = tau_margin
        self.decay_lambda = decay_lambda
        self.top_k = top_k
        self.slm_callback = slm_callback or self._default_mock_slm

    def query(self,
              text_query: str,
              query_embedding: np.ndarray,
              graph: SceneGraph,
              current_time: float) -> RetrievalDecision:
        t_start = time.perf_counter()

        if not graph.nodes:
            return RetrievalDecision(
                target_node_id=None,
                tier_used="TIER_1_FAST",
                effective_score=0.0,
                needs_reobservation=True,
                intent="explore",
                latency_ms=0.0,
                reasoning="Scene graph is empty.",
            )

        q_emb = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

        scored: List[tuple[float, float, ObjectNode]] = []
        for node in graph.nodes.values():
            raw_sim = float(np.dot(q_emb, node.embedding))
            dt = max(0.0, current_time - node.last_seen)
            decay = math.exp(-self.decay_lambda * dt) if node.is_dynamic else 1.0
            eff_score = raw_sim * decay
            scored.append((eff_score, raw_sim, node))

        scored.sort(key=lambda x: x[0], reverse=True)
        top1_eff, top1_raw, top1_node = scored[0]
        top2_eff = scored[1][0] if len(scored) > 1 else 1e-6
        margin_ratio = top1_eff / max(top2_eff, 1e-6)

        passes_sim = top1_eff >= self.tau_sim
        passes_margin = margin_ratio >= self.tau_margin
        is_fresh = not top1_node.stale

        if passes_sim and passes_margin and is_fresh:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return RetrievalDecision(
                target_node_id=top1_node.node_id,
                tier_used="TIER_1_FAST",
                effective_score=round(top1_eff, 4),
                needs_reobservation=False,
                intent="approach_front",
                latency_ms=round(elapsed_ms, 3),
                reasoning=(
                    f"High confidence match '{top1_node.label}#{top1_node.node_id}'"
                    f"(eff={top1_eff:.3f}, margin={margin_ratio:.2f}x)."
                ),
            )

        reasons = []
        if not passes_sim:
            reasons.append(f"low_score({top1_eff:.2f}<{self.tau_sim})")
        if not passes_margin:
            reasons.append(f"ambiguous_margin({margin_ratio:.2f}<{self.tau_margin})")
        if not is_fresh:
            reasons.append(f"node#{top1_node.node_id}_marked_stale")

        top_k_ids = [item[2].node_id for item in scored[: self.top_k]]
        subgraph_json = graph.get_subgraph_context(top_k_ids)

        slm_result = self.slm_callback(text_query, subgraph_json)
        chosen_id = slm_result.get("target_id", top1_node.node_id)
        chosen_node = graph.nodes.get(chosen_id, top1_node)

        require_reobs = bool(
            slm_result.get("needs_reobservation", False) or chosen_node.stale or top1_eff < self.tau_sim
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.
        return RetrievalDecision(
            target_node_id=chosen_node.node_id,
            tier_used="TIER_2_SLOW",
            effective_score=round(top1_eff, 4),
            needs_reobservation=require_reobs,
            intent=slm_result.get("intent", "approach_front"),
            latency_ms=round(elapsed_ms, 3),
            reasoning=f"Escalated due to {', '.join(reasons)}. {slm_result.get('reason', '')}",
        )

    @staticmethod
    def _default_mock_slm(text_query: str, subgraph_json: str) -> dict:
        candidates = json.loads(subgraph_json)
        q_lower = text_query.lower()

        for item in candidates:
            for neighbor in item.get("near", []):
                neighbor_word = neighbor.split("#")[0].lower()

                if neighbor_word in q_lower:
                    return {
                        "target_id": item["id"],
                        "intent": "dock_under" if "table" in item["label"] else "approach_front",
                        "needs_reobservation": item["stale"],
                        "reason": f"Selected #{item['id']} because it is near {neighbor}.",
                    }

        top = candidates[0]
        return {
            "target_id": top["id"],
            "intent": "approach_front",
            "needs_reobservation": top["stale"],
            "reason": "Fallback to top semantic candidate after inspecting subgraph.",
        }