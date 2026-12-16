import json
import os
import time
import uuid
from pathlib import Path

from src.execution.behavior_tree import RobotInterface
from src.perception.vlm_observer import VLMObserver

ROOT_DIR = Path(__file__).resolve().parents[2]
IPC_DIR = ROOT_DIR / "data" / "ipc"
IPC_DIR.mkdir(parents=True, exist_ok=True)

CMD_FILE = IPC_DIR / "action_cmd.json"
RESULT_FILE = IPC_DIR / "action_result.json"


def atomic_write_json(path: Path, payload: dict):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


class WebotsRobotInterface(RobotInterface):
    """Behavior Tree adimlarini canli Webots simulasyonuna ve VLM'e baglar."""

    def __init__(self, world_state: dict, vlm_observer: VLMObserver, timeout_sec: float = 35.0):
        super().__init__(world_state=world_state)
        self.vlm = vlm_observer
        self.timeout_sec = timeout_sec
        self.last_observation = None
        self.last_discrepancies: list[str] = []

    def _send_webots_command(self, action: str, params: dict) -> dict:
        cmd_id = str(uuid.uuid4())[:8]
        atomic_write_json(CMD_FILE, {
            "cmd_id": cmd_id,
            "action": action,
            "params": params,
        })
        start_time = time.time()
        while time.time() - start_time < self.timeout_sec:
            if RESULT_FILE.exists():
                try:
                    with open(RESULT_FILE, "r", encoding="utf-8") as f:
                        res = json.load(f)
                    if res.get("cmd_id") == cmd_id:
                        return res
                except Exception:
                    pass
            time.sleep(0.15)

        return {
            "cmd_id": cmd_id,
            "status": "FAILED",
            "message": "Webots zaman asimi! Simulasyonun Play (oynat) modunda oldugundan emin ol.",
        }

    def navigate_to(self, room: str) -> bool:
        self.log(f"Webots: '{room}' odasina rota baslatiliyor...")
        res = self._send_webots_command("navigate_to", {"room": room})
        if res.get("status") != "SUCCESS":
            self.halted_reason = res.get("message", "Navigasyon basarisiz.")
            self.log(f"HATA: {self.halted_reason}")
            return False

        self.world_state["robot"]["location"] = room
        if "position" in res:
            self.world_state["robot"]["position"] = res["position"]
        self.log(res.get("message", f"'{room}' odasina ulasildi."))
        return True

    def inspect_room(self, room: str) -> bool:
        self.log(f"Webots: '{room}' odasinda kamera goruntusu aliniyor...")
        res = self._send_webots_command("inspect_room", {"room": room})
        if res.get("status") != "SUCCESS":
            self.halted_reason = res.get("message", "Kamera goruntusu alinamadi.")
            return False

        frame_path = Path(res["frame_path"])
        self.log("VLM: Kamera goruntusu analiz ediliyor...")
        obs = self.vlm.analyze_frame(frame_path)
        self.last_observation = obs
        updated_ws, discrepancies = self.vlm.ground_world_state(self.world_state, room, obs)
        self.world_state = updated_ws
        self.last_discrepancies = discrepancies

        if discrepancies:
            self.log("VLM UYARI: " + " | ".join(discrepancies))
        else:
            self.log(f"VLM TEYIT: {obs.scene_summary}")
        return True

    def pick(self, object_id: str) -> bool:
        # Once VLM gorsel dogrulamasi gecti mi kontrol et
        for obj in self.world_state.get("objects", []):
            if obj["id"] == object_id:
                if not obj.get("present", True) or not obj.get("visually_verified", False):
                    self.halted_reason = (
                        f"Gorsel dogrulama basarisiz: '{obj['name']}' ({object_id}) masada gorunmuyor!"
                    )
                    self.log(f"DURDURULDU: {self.halted_reason}")
                    return False

        res = self._send_webots_command("pick", {"object_id": object_id})
        if res.get("status") != "SUCCESS":
            self.halted_reason = res.get("message", "Nesne alinamadi.")
            return False

        self.world_state["robot"]["holding"] = object_id
        for obj in self.world_state["objects"]:
            if obj["id"] == object_id:
                obj["room"] = "robot_hand"
        self.log(res.get("message", f"'{object_id}' alindi."))
        return True

    def place(self, surface_id: str) -> bool:
        holding_id = self.world_state["robot"]["holding"]
        if not holding_id:
            self.halted_reason = "Robotun elinde birakilacak nesne yok."
            return False

        res = self._send_webots_command("place", {"surface_id": surface_id})
        if res.get("status") != "SUCCESS":
            self.halted_reason = res.get("message", "Nesne birakilamadi.")
            return False

        target_surface = next((s for s in self.world_state["surfaces"] if s["id"] == surface_id), None)
        for obj in self.world_state["objects"]:
            if obj["id"] == holding_id and target_surface:
                obj["room"] = target_surface["room"]
                obj["surface_id"] = surface_id
        self.world_state["robot"]["holding"] = None
        self.log(res.get("message", f"'{holding_id}' birakildi."))
        return True
