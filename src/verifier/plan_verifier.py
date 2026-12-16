import copy
import json
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import BaseModel

from src.planner.schemas import TaskPlan

ROOT_DIR = Path(__file__).resolve().parents[2]
WORLD_STATE_PATH = ROOT_DIR / "configs" / "world_state.json"

VerdictStatus = Literal["APPROVED", "CLARIFY", "REJECTED"]


class VerificationResult(BaseModel):
    status: VerdictStatus
    reason: str
    violated_rule: Optional[str] = None
    clarification_question: Optional[str] = None
    checked_steps: List[str] = []


class PlanVerifier:
    """LLM planini fiziksel kisitlar, on kosullar ve sahne gercekligiyle denetler."""

    def verify(self, plan: TaskPlan, world_state: dict) -> VerificationResult:
        checked_steps: List[str] = []

        if not plan.steps:
            return VerificationResult(
                status="REJECTED",
                reason="Plan bos; calistirilacak hicbir adim uretilmedi.",
                violated_rule="EMPTY_PLAN",
            )

        # Sanal durum kopyasi uzerinde adim adim on kosul simulasyonu
        state = copy.deepcopy(world_state)
        sim_location: str = state["robot"]["location"]
        sim_holding: Optional[str] = state["robot"]["holding"]
        inspected_rooms: set[str] = set()

        rooms = state.get("rooms", {})
        surfaces = {s["id"]: s for s in state.get("surfaces", [])}
        objects = {o["id"]: o for o in state.get("objects", [])}

        for step in plan.steps:
            skill = step.skill

            if skill == "ask_user":
                question = step.question or "Lutfen gorevi biraz daha netlestirir misiniz?"
                checked_steps.append(f"Adim {step.step_id} [ask_user]: Kullaniciya soru yoneltildi.")
                return VerificationResult(
                    status="CLARIFY",
                    reason="Komutta belirsizlik veya eksik bilgi tespit edildi.",
                    clarification_question=question,
                    checked_steps=checked_steps,
                )

            if skill == "safe_stop":
                reason = step.reason or "Komut guvenli veya uygulanabilir degil."
                checked_steps.append(f"Adim {step.step_id} [safe_stop]: Guvenli durus tetiklendi.")
                return VerificationResult(
                    status="REJECTED",
                    reason=reason,
                    violated_rule="LLM_FLAGGED_UNSAFE",
                    checked_steps=checked_steps,
                )

            if skill == "navigate_to":
                target_room = step.room
                if not target_room or target_room not in rooms:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"Gecersiz oda hedefi: '{target_room}'. Haritada boyle bir oda yok.",
                        violated_rule="HALLUCINATED_ROOM",
                        checked_steps=checked_steps,
                    )
                if not rooms[target_room].get("accessible", True):
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{target_room}' odasina erisim kapali veya engellenmis.",
                        violated_rule="INACCESSIBLE_ROOM",
                        checked_steps=checked_steps,
                    )
                sim_location = target_room
                checked_steps.append(f"Adim {step.step_id} [navigate_to({target_room})]: Gecerli.")

            elif skill == "inspect_room":
                target_room = step.room or sim_location
                if target_room != sim_location:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"Robot su an '{sim_location}' icinde; '{target_room}' odasini uzaktan inceleyemez.",
                        violated_rule="PRECONDITION_LOCATION_MISMATCH",
                        checked_steps=checked_steps,
                    )
                inspected_rooms.add(target_room)
                checked_steps.append(f"Adim {step.step_id} [inspect_room({target_room})]: Gecerli.")

            elif skill == "pick":
                obj_id = step.object_id
                if not obj_id or obj_id not in objects:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{obj_id}' nesnesi dunya modelinde bulunamadi (Halusinasyon engellendi).",
                        violated_rule="HALLUCINATED_OBJECT",
                        checked_steps=checked_steps,
                    )
                obj = objects[obj_id]
                if not obj.get("graspable", False):
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{obj['name']}' ({obj_id}) kavranabilir degil (graspable=false). Guvenlik reddi.",
                        violated_rule="UNGRASPABLE_OBJECT",
                        checked_steps=checked_steps,
                    )
                if sim_holding is not None:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"Robot zaten '{sim_holding}' nesnesini tutuyor; ikinci nesneyi alamaz.",
                        violated_rule="HANDS_OCCUPIED",
                        checked_steps=checked_steps,
                    )
                if sim_location != obj["room"]:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"Nesne '{obj['room']}' odasinda ama robot '{sim_location}' konumunda.",
                        violated_rule="PRECONDITION_NOT_IN_ROOM",
                        checked_steps=checked_steps,
                    )
                if sim_location not in inspected_rooms:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{sim_location}' odasinda gorsel dogrulama (inspect_room) yapilmadan pick cagrilamaz.",
                        violated_rule="MISSING_VISUAL_GROUNDING",
                        checked_steps=checked_steps,
                    )
                sim_holding = obj_id
                checked_steps.append(f"Adim {step.step_id} [pick({obj_id})]: Tum on kosullar saglandi.")

            elif skill == "place":
                surface_id = step.surface_id
                if sim_holding is None:
                    return VerificationResult(
                        status="REJECTED",
                        reason="Robotun elinde birakilacak herhangi bir nesne yok.",
                        violated_rule="PRECONDITION_NOT_HOLDING",
                        checked_steps=checked_steps,
                    )
                if not surface_id or surface_id not in surfaces:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{surface_id}' adinda gecerli bir yuzey/masa bulunamadi.",
                        violated_rule="HALLUCINATED_SURFACE",
                        checked_steps=checked_steps,
                    )
                surface = surfaces[surface_id]
                if sim_location != surface["room"]:
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"Hedef masa '{surface['room']}' odasinda ama robot '{sim_location}' icinde.",
                        violated_rule="PRECONDITION_SURFACE_ROOM",
                        checked_steps=checked_steps,
                    )
                if not surface.get("has_free_space", True):
                    return VerificationResult(
                        status="REJECTED",
                        reason=f"'{surface['name']}' uzerinde bos yer yok.",
                        violated_rule="SURFACE_FULL",
                        checked_steps=checked_steps,
                    )
                checked_steps.append(f"Adim {step.step_id} [place({surface_id})]: '{sim_holding}' birakilabilir.")
                sim_holding = None

        return VerificationResult(
            status="APPROVED",
            reason="Tum adimlar fiziksel kisitlara ve sahne durumuna uygun.",
            checked_steps=checked_steps,
        )


if __name__ == "__main__":
    from src.planner.llm_planner import LLMPlanner, load_json

    ws = load_json(WORLD_STATE_PATH)
    planner = LLMPlanner()
    verifier = PlanVerifier()

    test_commands = [
        "Toplanti odasindaki kirmizi dosyayi al ve calisma masasina birak.",
        "Toplanti odasindaki yesil dosyayi getir.",
        "Dosyayi calisma masasina gotur.",
        "Koridordaki evrak dolabini kaldirip toplanti odasina tasi.",
    ]

    for cmd in test_commands:
        print(f"\nKOMUT: {cmd}")
        plan = planner.generate_plan(cmd, ws)
        result = verifier.verify(plan, ws)
        print(f"VERIFIER DURUMU: {result.status} | Sebep: {result.reason}")
        if result.violated_rule:
            print(f"Ihlal Edilen Kural: {result.violated_rule}")
        if result.clarification_question:
            print(f"Soru: {result.clarification_question}")
