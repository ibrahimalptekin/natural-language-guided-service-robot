import json
import math
import os
from pathlib import Path
from controller import Supervisor

TIME_STEP = 64
MAX_WHEEL_SPEED = 4.0
ARRIVAL_TOLERANCE = 0.22
ANGLE_TOLERANCE = 0.08

# Mesafe esikleri (metre cinsinden)
OBSTACLE_TRIGGER_M = 0.55   # Bu mesafenin altinda engel gorulurse manevra baslar
OBSTACLE_CLEAR_M = 0.72     # Donus sirasinda onunun acildigini kabul etme esigi
PASS_DISTANCE_M = 0.90      # Engeli geride birakmak icin yana/ileri surus mesafesi
MAX_AVOID_ATTEMPTS = 3      # Ilerleme olmadan en fazla 3 deneme -> sonra safe_stop
MAX_STUCK_STEPS = 170       # ~11 saniye boyunca hedefe yaklasamazsa -> safe_stop

ROOT_DIR = Path(__file__).resolve().parents[3]
IPC_DIR = ROOT_DIR / "data" / "ipc"
FRAMES_DIR = ROOT_DIR / "data" / "frames"
IPC_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

CMD_FILE = IPC_DIR / "action_cmd.json"
RESULT_FILE = IPC_DIR / "action_result.json"
FRAME_PATH = FRAMES_DIR / "frame.png"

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


def sonar_to_meters(sensor) -> float:
    """Pioneer 3-DX sonar okumasini (0-1024) yaklasik metreye cevirir."""
    if sensor is None:
        return 5.0
    val = sensor.getValue()
    return max(0.0, min(5.0, 5.0 * (1.0 - val / 1024.0)))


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

    # 6 on/yan sonar sensoru: so1-so2 (sol), so3-so4 (tam on), so5-so6 (sag)
    sonars = {}
    for name in ["so1", "so2", "so3", "so4", "so5", "so6"]:
        dev = robot.getDevice(name)
        if dev is not None:
            dev.enable(TIME_STEP)
            sonars[name] = dev

    for _ in range(3):
        robot.step(TIME_STEP)

    held_def_name: str | None = None
    last_processed_cmd_id: str | None = None
    active_cmd: dict | None = None
    waypoints: list[tuple[float, float]] = []
    nav_phase = "IDLE"  # IDLE, MOVING, AVOID_BACKUP, AVOID_TURN, AVOID_PASS, ALIGNING
    look_target = (3.0, 1.8)

    # Engel kacinma durum degiskenleri
    avoid_turn_dir = 1.0  # +1: sola don, -1: saga don
    avoid_phase_steps = 0
    avoid_turned_accum = 0.0
    avoid_attempts = 0
    avoid_stuck_steps = 0
    best_dist_to_wp = float("inf")
    pass_start_xy = (0.0, 0.0)
    prev_angle = get_heading_radians(compass.getValues())

    def stop_motors():
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)

    def fail_blocked(cmd_id: str):
        stop_motors()
        print("[WEBOTS] YOL TAMAMEN KAPALI! Guvenli durusa gecildi.")
        atomic_write_json(RESULT_FILE, {
            "cmd_id": cmd_id,
            "status": "FAILED",
            "message": "Rota dinamik bir engel tarafindan tamamen kapatildi; guvenli durusa gecildi.",
        })

    print("[WEBOTS] Robot kontrolcusu hazir, komut bekleniyor...")

    while robot.step(TIME_STEP) != -1:
        x, y, _ = gps.getValues()
        current_angle = get_heading_radians(compass.getValues())
        delta_angle = abs(normalize_angle(current_angle - prev_angle))
        prev_angle = current_angle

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
                        avoid_attempts = 0
                        avoid_stuck_steps = 0
                        best_dist_to_wp = float("inf")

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
            d_so1 = sonar_to_meters(sonars.get("so1"))
            d_so2 = sonar_to_meters(sonars.get("so2"))
            d_so3 = sonar_to_meters(sonars.get("so3"))
            d_so4 = sonar_to_meters(sonars.get("so4"))
            d_so5 = sonar_to_meters(sonars.get("so5"))
            d_so6 = sonar_to_meters(sonars.get("so6"))

            front_min = min(d_so2, d_so3, d_so4, d_so5)
            left_open = d_so1 + d_so2
            right_open = d_so5 + d_so6

            if nav_phase == "MOVING" and waypoints:
                wx, wy = waypoints[0]
                dx = wx - x
                dy = wy - y
                dist = math.hypot(dx, dy)

                if dist < ARRIVAL_TOLERANCE:
                    waypoints.pop(0)
                    best_dist_to_wp = float("inf")
                    avoid_attempts = 0
                    avoid_stuck_steps = 0
                    if not waypoints:
                        stop_motors()
                        nav_phase = "ALIGNING"
                    continue

                # Hedefe anlamli sekilde yaklastiysak kacinma sayacini sifirla
                if dist < best_dist_to_wp - 0.30:
                    best_dist_to_wp = dist
                    avoid_attempts = 0
                    avoid_stuck_steps = 0

                target_angle = math.atan2(dy, dx)
                angle_error = normalize_angle(target_angle - current_angle)

                # Once hedefe yonel (masa basindan donerken yanlis engel tetigini onler)
                if abs(angle_error) > 0.65:
                    turn_speed = clamp(2.2 * angle_error, -2.0, 2.0)
                    left_motor.setVelocity(-turn_speed)
                    right_motor.setVelocity(turn_speed)
                    continue

                # Hedefe donukken onde engel var mi kontrol et
                if front_min < OBSTACLE_TRIGGER_M:
                    avoid_attempts += 1
                    if avoid_attempts > MAX_AVOID_ATTEMPTS:
                        fail_blocked(active_cmd["cmd_id"])
                        last_processed_cmd_id = active_cmd["cmd_id"]
                        active_cmd = None
                        nav_phase = "IDLE"
                        continue

                    avoid_turn_dir = 1.0 if left_open >= right_open else -1.0
                    avoid_phase_steps = 0
                    avoid_turned_accum = 0.0
                    yon_str = "SOLA" if avoid_turn_dir > 0 else "SAGA"
                    print(
                        f"[WEBOTS] Engel algilandi ({front_min:.2f}m)! "
                        f"{yon_str} manevra basliyor (deneme {avoid_attempts}/{MAX_AVOID_ATTEMPTS})..."
                    )
                    nav_phase = "AVOID_BACKUP"
                    continue

                # Yol acik: hedefe duzgun surus
                base_speed = 2.6
                turn_speed = 2.0 * angle_error
                left_motor.setVelocity(clamp(base_speed - turn_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
                right_motor.setVelocity(clamp(base_speed + turn_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))

            elif nav_phase == "AVOID_BACKUP":
                # Kutuya sikismamak icin kisa sure (~0.4 sn) geri cekil
                avoid_phase_steps += 1
                avoid_stuck_steps += 1
                left_motor.setVelocity(-1.6)
                right_motor.setVelocity(-1.6)
                if avoid_phase_steps >= 6:
                    avoid_phase_steps = 0
                    avoid_turned_accum = 0.0
                    nav_phase = "AVOID_TURN"

            elif nav_phase == "AVOID_TURN":
                # Ileri hiz vermeden yerinde donerek acik koridor bul
                avoid_phase_steps += 1
                avoid_stuck_steps += 1
                avoid_turned_accum += delta_angle
                turn_vel = 1.8 * avoid_turn_dir
                left_motor.setVelocity(-turn_vel)
                right_motor.setVelocity(turn_vel)

                if avoid_stuck_steps > MAX_STUCK_STEPS or avoid_turned_accum > 2.6 or avoid_phase_steps > 55:
                    fail_blocked(active_cmd["cmd_id"])
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None
                    nav_phase = "IDLE"
                    continue

                # En az ~48 derece dondu ve onu 0.72m acildiysa gecis fazina gec
                if avoid_turned_accum >= 0.85 and front_min > OBSTACLE_CLEAR_M:
                    pass_start_xy = (x, y)
                    avoid_phase_steps = 0
                    print("[WEBOTS] Acik yon bulundu, engelin etrafindan geciliyor...")
                    nav_phase = "AVOID_PASS"

            elif nav_phase == "AVOID_PASS":
                # Hedef acisini gecici olarak gormezden gelip engeli geride birakacak kadar ilerle
                avoid_phase_steps += 1
                avoid_stuck_steps += 1
                left_motor.setVelocity(2.4)
                right_motor.setVelocity(2.4)

                traveled = math.hypot(x - pass_start_xy[0], y - pass_start_xy[1])

                if avoid_stuck_steps > MAX_STUCK_STEPS:
                    fail_blocked(active_cmd["cmd_id"])
                    last_processed_cmd_id = active_cmd["cmd_id"]
                    active_cmd = None
                    nav_phase = "IDLE"
                    continue

                if front_min < 0.45:
                    # Gecis sirasinda baska bir duvara/genis engele yaklasti
                    avoid_attempts += 1
                    if avoid_attempts > MAX_AVOID_ATTEMPTS:
                        fail_blocked(active_cmd["cmd_id"])
                        last_processed_cmd_id = active_cmd["cmd_id"]
                        active_cmd = None
                        nav_phase = "IDLE"
                    else:
                        avoid_phase_steps = 0
                        nav_phase = "AVOID_BACKUP"
                    continue

                if traveled >= PASS_DISTANCE_M or avoid_phase_steps >= 45:
                    print("[WEBOTS] Engel gecildi, hedef rotaya geri donuluyor.")
                    nav_phase = "MOVING"

            elif nav_phase == "ALIGNING":
                look_angle = math.atan2(look_target[1] - y, look_target[0] - x)
                angle_error = normalize_angle(look_angle - current_angle)
                if abs(angle_error) < ANGLE_TOLERANCE:
                    stop_motors()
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
