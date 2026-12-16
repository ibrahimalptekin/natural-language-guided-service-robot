import json
import math
import os
import time
from pathlib import Path
from controller import Supervisor

TIME_STEP = 64
MAX_WHEEL_SPEED = 4.0
ARRIVAL_TOLERANCE = 0.22
ANGLE_TOLERANCE = 0.08
OBSTACLE_THRESHOLD = 930.0  # Yaklasik 0.35m on mesafe esigi
OBSTACLE_CLEAR_THRESHOLD = 850.0
BLOCKED_TIMEOUT_SEC = 6.0

ROOT_DIR = Path(__file__).resolve().parents[3]
IPC_DIR = ROOT_DIR / "data" / "ipc"
FRAMES_DIR = ROOT_DIR / "data" / "frames"
IPC_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

CMD_FILE = IPC_DIR / "action_cmd.json"
RESULT_FILE = IPC_DIR / "action_result.json"
FRAME_PATH = FRAMES_DIR / "frame.png"

# Masalardan ~0.70m geride durarak robota rahat donus alani birakir
ROOM_COORDS = {
    "koridor": {"center": (0.0, 0.0), "look_at": (0.0, -2.6)},
    "toplanti_odasi": {"center": (1.8, 1.5), "look_at": (3.0, 1.8)},
    "calisma_alani": {"center": (-1.8, 1.5), "look_at": (-3.0, 1.8)},
}

SURFACE_DROP_COORDS = {
    "toplanti_masasi": [2.85, 1.65, 0.76],
    "calisma_masasi": [-2.85, 1.65, 0.76],
}

OBJECT_DEF_MAP = {
    "dosya_kirmizi_1": "DOSYA_KIRMIZI_1",
    "dosya_mavi_1": "DOSYA_MAVI_1",
    "kupa_1": "KUPA_1",
}


def atomic_write_json(path: Path, payload: dict):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def read_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_heading_radians(compass_values) -> float:
    return math.atan2(compass_values[0], compass_values[1])


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def main():
    robot = Supervisor()

    # Reset sonrasi eski yarim kalmis komut dosyalarini temizle
    for stale_file in (CMD_FILE, RESULT_FILE):
        if stale_file.exists():
            stale_file.unlink()

    left_motor = robot.getDevice("left wheel")
    right_motor = robot.getDevice("right wheel")
    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)

    camera = robot.getDevice("camera")
    camera.enable(TIME_STEP)

    gps = robot.getDevice("gps")
    gps.enable(TIME_STEP)

    compass = robot.getDevice("compass")
    compass.enable(TIME_STEP)

    # Tam ondeki iki sonar sensoru (yan duvar/masa yaniltmasini azaltir)
    front_sonars = []
    for name in ["so3", "so4"]:
        dev = robot.getDevice(name)
        if dev is not None:
            dev.enable(TIME_STEP)
            front_sonars.append(dev)

    for _ in range(3):
        robot.step(TIME_STEP)

    held_def_name: str | None = None
    last_processed_cmd_id: str | None = None
    active_cmd: dict | None = None
    waypoints: list[tuple[float, float]] = []
    nav_phase = "IDLE"
    look_target = (3.0, 1.8)
    blocked_since: float | None = None
    avoid_direction: float | None = None

    print("[WEBOTS] Robot kontrolcusu hazir, komut bekleniyor...")

    while robot.step(TIME_STEP) != -1:
        x, y, _ = gps.getValues()
        current_angle = get_heading_radians(compass.getValues())

        # Eldeki nesneyi robotun ustunde tasi
        if held_def_name:
            held_node = robot.getFromDef(held_def_name)
            if held_node is not None:
                held_node.getField("translation").setSFVec3f([x, y, 0.42])

        # Yeni emir kontrolu
        if active_cmd is None:
            cmd_data = read_json_safe(CMD_FILE)
            if cmd_data and cmd_data.get("cmd_id") != last_processed_cmd_id:
                active_cmd = cmd_data
                action = active_cmd.get("action")
                params = active_cmd.get("params", {})
                print(f"[WEBOTS] Yeni emir alindi: {action} {params}")

                if action == "navigate_to":
                    room = params.get("room")
                    if room not in ROOM_COORDS:
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "FAILED",
                            "message": f"Bilinmeyen oda: {room}",
                        })
                        last_processed_cmd_id = active_cmd["cmd_id"]
                        active_cmd = None
                    else:
                        target_xy = ROOM_COORDS[room]["center"]
                        look_target = ROOM_COORDS[room]["look_at"]
                        waypoints = [(0.0, 0.8), target_xy]
                        nav_phase = "MOVING"
                        blocked_since = None
                        avoid_direction = None

                elif action == "inspect_room":
                    for _ in range(3):
                        robot.step(TIME_STEP)
                    camera.saveImage(str(FRAME_PATH), 95)
                    atomic_write_json(RESULT_FILE, {
                        "cmd_id": active_cmd["cmd_id"],
                        "status": "SUCCESS",
                        "frame_path": str(FRAME_PATH),
                        "message": "Kamera goruntusu kaydedildi.",
                    })
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None

                elif action == "pick":
                    obj_id = params.get("object_id")
                    def_name = OBJECT_DEF_MAP.get(obj_id)
                    node = robot.getFromDef(def_name) if def_name else None
                    if node is None:
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "FAILED",
                            "message": f"Sahnede '{obj_id}' bulunamadi.",
                        })
                    else:
                        held_def_name = def_name
                        node.getField("translation").setSFVec3f([x, y, 0.42])
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "SUCCESS",
                            "message": f"'{obj_id}' nesnesi alindi.",
                        })
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None

                elif action == "place":
                    surface_id = params.get("surface_id")
                    drop_xyz = SURFACE_DROP_COORDS.get(surface_id)
                    if not held_def_name or not drop_xyz:
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "FAILED",
                            "message": "Birakilacak nesne veya gecerli masa bulunamadi.",
                        })
                    else:
                        node = robot.getFromDef(held_def_name)
                        if node is not None:
                            node.getField("translation").setSFVec3f(drop_xyz)
                        held_def_name = None
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "SUCCESS",
                            "message": f"Nesne '{surface_id}' uzerine birakildi.",
                        })
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None

        # Aktif navigasyon yurutmesi
        if active_cmd and active_cmd.get("action") == "navigate_to":
            if nav_phase == "MOVING" and waypoints:
                wx, wy = waypoints[0]
                dx = wx - x
                dy = wy - y
                dist = math.hypot(dx, dy)

                if dist < ARRIVAL_TOLERANCE:
                    waypoints.pop(0)
                    if not waypoints:
                        left_motor.setVelocity(0.0)
                        right_motor.setVelocity(0.0)
                        nav_phase = "ALIGNING"
                    continue

                target_angle = math.atan2(dy, dx)
                angle_error = normalize_angle(target_angle - current_angle)

                # 1. Hedef arkada veya yan taraftaysa (>37 derece) ilerlemeden yerinde don
                if abs(angle_error) > 0.65:
                    turn_speed = clamp(2.2 * angle_error, -2.0, 2.0)
                    left_motor.setVelocity(-turn_speed)
                    right_motor.setVelocity(turn_speed)
                    blocked_since = None
                    avoid_direction = None
                    continue

                # 2. Yuzumuz hedefe donukken onde gercek bir engel var mi kontrol et
                sonar_vals = [s.getValue() for s in front_sonars] if front_sonars else [0.0]
                max_front = max(sonar_vals)

                if max_front > OBSTACLE_THRESHOLD or (avoid_direction is not None and max_front > OBSTACLE_CLEAR_THRESHOLD):
                    if blocked_since is None:
                        blocked_since = time.time()
                    elif time.time() - blocked_since > BLOCKED_TIMEOUT_SEC:
                        left_motor.setVelocity(0.0)
                        right_motor.setVelocity(0.0)
                        print("[WEBOTS] YOL TAMAMEN KAPALI! Guvenli durusa gecildi.")
                        atomic_write_json(RESULT_FILE, {
                            "cmd_id": active_cmd["cmd_id"],
                            "status": "FAILED",
                            "message": "Rota dinamik bir engel tarafindan tamamen kapatildi; guvenli durusa gecildi.",
                        })
                        last_processed_cmd_id = active_cmd["cmd_id"]
                        active_cmd = None
                        nav_phase = "IDLE"
                        continue

                    # Tek bir donus yonune kilitlen (saga-sola salinimi onler)
                    if avoid_direction is None:
                        left_s = sonar_vals[0] if len(sonar_vals) >= 2 else 0.0
                        right_s = sonar_vals[1] if len(sonar_vals) >= 2 else 0.0
                        avoid_direction = -1.8 if left_s < right_s else 1.8

                    left_motor.setVelocity(0.7 - avoid_direction)
                    right_motor.setVelocity(0.7 + avoid_direction)
                else:
                    blocked_since = None
                    avoid_direction = None
                    base_speed = 2.6
                    turn_speed = 2.0 * angle_error
                    left_motor.setVelocity(clamp(base_speed - turn_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
                    right_motor.setVelocity(clamp(base_speed + turn_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))

            elif nav_phase == "ALIGNING":
                look_angle = math.atan2(look_target[1] - y, look_target[0] - x)
                angle_error = normalize_angle(look_angle - current_angle)
                if abs(angle_error) < ANGLE_TOLERANCE:
                    left_motor.setVelocity(0.0)
                    right_motor.setVelocity(0.0)
                    print(f"[WEBOTS] Hedefe varildi ve hizalandi ({x:.2f}, {y:.2f}).")
                    atomic_write_json(RESULT_FILE, {
                        "cmd_id": active_cmd["cmd_id"],
                        "status": "SUCCESS",
                        "position": [round(x, 2), round(y, 2)],
                        "message": f"'{active_cmd['params']['room']}' odasina ulasildi.",
                    })
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None
                    nav_phase = "IDLE"
                else:
                    turn_speed = clamp(2.0 * angle_error, -1.8, 1.8)
                    left_motor.setVelocity(-turn_speed)
                    right_motor.setVelocity(turn_speed)


if __name__ == "__main__":
    main()
