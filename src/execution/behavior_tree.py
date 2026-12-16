import copy
import json
from pathlib import Path
from typing import Callable, List, Optional
import py_trees

from src.planner.schemas import PlanStep, TaskPlan
from src.verifier.plan_verifier import PlanVerifier

ROOT_DIR = Path(__file__).resolve().parents[2]
WORLD_STATE_PATH = ROOT_DIR / "configs" / "world_state.json"


class RobotInterface:
    """Simulasyon (Webots) veya Mock yurutmeyi soyutlayan arayuz."""

    def __init__(self, world_state: dict, inspect_callback: Optional[Callable[[str, dict], tuple[dict, List[str]]]] = None):
        self.world_state = copy.deepcopy(world_state)
        self.inspect_callback = inspect_callback
        self.logs: List[str] = []
        self.halted_reason: Optional[str] = None
        self.user_question: Optional[str] = None

    def log(self, message: str):
        self.logs.append(message)
        print(f"[ROBOT] {message}")

    def navigate_to(self, room: str) -> bool:
        rooms = self.world_state.get("rooms", {})
        if room not in rooms or not rooms[room].get("accessible", True):
            self.halted_reason = f"'{room}' odasina ulasilamiyor."
            return False
        self.world_state["robot"]["location"] = room
        self.world_state["robot"]["position"] = rooms[room]["center"]
        self.log(f"'{room}' odasina gidildi.")
        return True

    def inspect_room(self, room: str) -> bool:
        if self.inspect_callback is not None:
            updated_ws, discrepancies = self.inspect_callback(room, self.world_state)
            self.world_state = updated_ws
            if discrepancies:
                self.log("Gorsel dogrulama uyarisi: " + " | ".join(discrepancies))
        else:
            for obj in self.world_state.get("objects", []):
                if obj["room"] == room:
                    obj["visually_verified"] = True
                    obj["present"] = True
        self.log(f"'{room}' odasi kamerayla incelendi ve sahne guncellendi.")
        return True

    def pick(self, object_id: str) -> bool:
        for obj in self.world_state.get("objects", []):
            if obj["id"] == object_id:
                if not obj.get("present", True) or not obj.get("visually_verified", False):
                    self.halted_reason = (
                        f"Gorsel dogrulama basarisiz: '{obj['name']}' ({object_id}) odada gorunmuyor!"
                    )
                    self.log(f"DURDURULDU: {self.halted_reason}")
                    return False
                self.world_state["robot"]["holding"] = object_id
                obj["room"] = "robot_hand"
                self.log(f"'{obj['name']}' ({object_id}) alindi.")
                return True
        self.halted_reason = f"'{object_id}' bulunamadi."
        return False

    def place(self, surface_id: str) -> bool:
        holding_id = self.world_state["robot"]["holding"]
        if not holding_id:
            self.halted_reason = "Birakilacak nesne yok."
            return False
        target_surface = next((s for s in self.world_state["surfaces"] if s["id"] == surface_id), None)
        if not target_surface:
            self.halted_reason = f"'{surface_id}' yuzeyi bulunamadi."
            return False
        for obj in self.world_state["objects"]:
            if obj["id"] == holding_id:
                obj["room"] = target_surface["room"]
                obj["surface_id"] = surface_id
        self.world_state["robot"]["holding"] = None
        self.log(f"'{holding_id}' nesnesi '{target_surface['name']}' uzerine birakildi.")
        return True


class StepActionNode(py_trees.behaviour.Behaviour):
    def __init__(self, step: PlanStep, robot_if: RobotInterface):
        super().__init__(name=f"Step_{step.step_id}_{step.skill}")
        self.step = step
        self.robot_if = robot_if

    def update(self) -> py_trees.common.Status:
        s = self.step
        if s.skill == "navigate_to":
            ok = self.robot_if.navigate_to(s.room)
        elif s.skill == "inspect_room":
            ok = self.robot_if.inspect_room(s.room or self.robot_if.world_state["robot"]["location"])
        elif s.skill == "pick":
            ok = self.robot_if.pick(s.object_id)
        elif s.skill == "place":
            ok = self.robot_if.place(s.surface_id)
        elif s.skill == "ask_user":
            self.robot_if.user_question = s.question
            self.robot_if.log(f"KULLANICIYA SORU: {s.question}")
            ok = True
        elif s.skill == "safe_stop":
            self.robot_if.halted_reason = s.reason
            self.robot_if.log(f"GUVENLI DURUS: {s.reason}")
            ok = False
        else:
            ok = False

        return py_trees.common.Status.SUCCESS if ok else py_trees.common.Status.FAILURE


class GroundedTaskExecutor:
    def __init__(self):
        self.verifier = PlanVerifier()

    def build_tree(self, plan: TaskPlan, robot_if: RobotInterface) -> py_trees.trees.BehaviourTree:
        root = py_trees.composites.Sequence(name="GroundedServiceRobotBT", memory=True)
        for step in plan.steps:
            root.add_child(StepActionNode(step=step, robot_if=robot_if))
        return py_trees.trees.BehaviourTree(root=root)

    def run(self, plan: TaskPlan, robot_if: RobotInterface) -> dict:
        verdict = self.verifier.verify(plan, robot_if.world_state)
        if verdict.status == "REJECTED":
            robot_if.halted_reason = verdict.reason
            return {
                "execution_status": "REJECTED_BY_VERIFIER",
                "reason": verdict.reason,
                "violated_rule": verdict.violated_rule,
                "logs": robot_if.logs,
            }
        if verdict.status == "CLARIFY":
            robot_if.user_question = verdict.clarification_question
            return {
                "execution_status": "NEEDS_CLARIFICATION",
                "question": verdict.clarification_question,
                "logs": robot_if.logs,
            }

        tree = self.build_tree(plan, robot_if)
        print("\n--- BEHAVIOR TREE YAPISI ---")
        print(py_trees.display.ascii_tree(tree.root))

        # Her adimda agaci tick et
        max_ticks = len(plan.steps) + 2
        for _ in range(max_ticks):
            tree.tick()
            if tree.root.status in (py_trees.common.Status.SUCCESS, py_trees.common.Status.FAILURE):
                break

        if tree.root.status == py_trees.common.Status.SUCCESS:
            return {
                "execution_status": "COMPLETED",
                "final_world_state": robot_if.world_state,
                "logs": robot_if.logs,
            }

        return {
            "execution_status": "HALTED_SAFELY",
            "reason": robot_if.halted_reason or "Yurutme sirasinda on kosul bozuldu.",
            "logs": robot_if.logs,
        }


if __name__ == "__main__":
    from src.planner.llm_planner import LLMPlanner

    with open(WORLD_STATE_PATH, "r", encoding="utf-8") as f:
        ws = json.load(f)

    planner = LLMPlanner()
    executor = GroundedTaskExecutor()

    cmd = "Toplanti odasindaki kirmizi dosyayi al ve calisma masasina birak."
    print(f"TEST KOMUTU: {cmd}")
    plan = planner.generate_plan(cmd, ws)
    robot_if = RobotInterface(ws)
    outcome = executor.run(plan, robot_if)

    print("\n--- YURUTME SONUCU ---")
    print("Durum:", outcome["execution_status"])
