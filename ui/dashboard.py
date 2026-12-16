import copy
import json
import sys
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner.llm_planner import LLMPlanner
from src.verifier.plan_verifier import PlanVerifier
from src.perception.vlm_observer import VLMObserver
from src.execution.behavior_tree import GroundedTaskExecutor, RobotInterface
from src.execution.webots_bridge import WebotsRobotInterface

WORLD_STATE_PATH = ROOT_DIR / "configs" / "world_state.json"
FRAME_PATH = ROOT_DIR / "data" / "frames" / "frame.png"

st.set_page_config(page_title="Grounded Service Robot Panel", layout="wide")
st.title("Doğal Dil Güdümlü Hizmet Robotu — Canlı Kontrol ve Doğrulama Paneli")

if "world_state" not in st.session_state:
    with open(WORLD_STATE_PATH, "r", encoding="utf-8") as f:
        st.session_state.world_state = json.load(f)
if "last_run" not in st.session_state:
    st.session_state.last_run = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "base_command" not in st.session_state:
    st.session_state.base_command = ""

# Yan panel: Mod secimi ve dunya sifirlama
with st.sidebar:
    st.header("Sistem Ayarları")
    exec_mode = st.radio(
        "Çalışma Modu",
        ["Canlı Webots Simülasyonu", "Hızlı Mock Modu (Webots Olmadan)"],
        index=0,
    )
    if st.button("Dünya Durumunu Sıfırla (world_state.json)"):
        with open(WORLD_STATE_PATH, "r", encoding="utf-8") as f:
            st.session_state.world_state = json.load(f)
        st.session_state.last_run = None
        st.session_state.pending_question = None
        st.success("Dünya durumu başlangıç hâline döndürüldü.")

    st.subheader("Mevcut Semantik Dünya Durumu")
    st.json(st.session_state.world_state)

# Komut Giris Alani
col_cmd, col_btn = st.columns([4, 1])
with col_cmd:
    user_cmd = st.text_input(
        "Robota doğal dil komutu ver:",
        placeholder="Örn: Toplantı odasındaki kırmızı dosyayı al ve çalışma masasına bırak.",
    )
with col_btn:
    st.write("")
    st.write("")
    run_clicked = st.button("Görevi Başlat", type="primary", use_container_width=True)

# Eger onceki turda robot aciklama sorduysa yanit kutusu goster
clarification_reply = None
clarify_clicked = False
if st.session_state.pending_question:
    st.warning(f"Robot Açıklama İstiyor: {st.session_state.pending_question}")
    c1, c2 = st.columns([4, 1])
    with c1:
        clarification_reply = st.text_input("Yanıtınız:", placeholder="Örn: Kırmızı dosyayı kastediyorum.")
    with c2:
        st.write("")
        st.write("")
        clarify_clicked = st.button("Yanıtı Gönder", use_container_width=True)


def execute_pipeline(command_text: str):
    planner = LLMPlanner()
    verifier = PlanVerifier()
    executor = GroundedTaskExecutor()
    ws = copy.deepcopy(st.session_state.world_state)

    with st.spinner("1/3 — LLM görev planı oluşturuyor..."):
        plan = planner.generate_plan(command_text, ws)

    with st.spinner("2/3 — Deterministik Plan Verifier denetliyor..."):
        verdict = verifier.verify(plan, ws)

    if exec_mode == "Canlı Webots Simülasyonu":
        vlm = VLMObserver()
        robot_if = WebotsRobotInterface(ws, vlm_observer=vlm)
    else:
        robot_if = RobotInterface(ws)

    with st.spinner("3/3 — Behavior Tree yürütülüyor..."):
        outcome = executor.run(plan, robot_if)

    if outcome["execution_status"] == "COMPLETED":
        st.session_state.world_state = outcome["final_world_state"]
        st.session_state.pending_question = None
    elif outcome["execution_status"] == "NEEDS_CLARIFICATION":
        st.session_state.pending_question = outcome["question"]
        st.session_state.base_command = command_text
    else:
        st.session_state.pending_question = None

    st.session_state.last_run = {
        "command": command_text,
        "plan": plan.model_dump(),
        "verdict": verdict.model_dump(),
        "outcome": outcome,
        "vlm_obs": robot_if.last_observation.model_dump() if getattr(robot_if, "last_observation", None) else None,
        "vlm_diffs": getattr(robot_if, "last_discrepancies", []),
    }


if run_clicked and user_cmd.strip():
    execute_pipeline(user_cmd.strip())
elif clarify_clicked and clarification_reply and clarification_reply.strip():
    combined_cmd = f"{st.session_state.base_command} (Kullanıcı açıklaması: {clarification_reply.strip()})"
    execute_pipeline(combined_cmd)

# Sonuclari 3 Sutunda Canli Goster
if st.session_state.last_run:
    res = st.session_state.last_run
    verdict = res["verdict"]
    outcome = res["outcome"]

    st.divider()
    status = outcome["execution_status"]
    if status == "COMPLETED":
        st.success(f"GÖREV BAŞARIYLA TAMAMLANDI — Komut: '{res['command']}'")
    elif status == "NEEDS_CLARIFICATION":
        st.warning(f"AÇIKLAMA BEKLENİYOR — Soru: {outcome.get('question')}")
    elif status == "REJECTED_BY_VERIFIER":
        st.error(f"VERIFIER TARAFINDAN REDDEDİLDİ ({verdict.get('violated_rule')}): {verdict.get('reason')}")
    else:
        st.error(f"GÜVENLİ DURUŞA GEÇİLDİ ({status}): {outcome.get('reason')}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. LLM Ham Planı")
        st.json(res["plan"])

    with col2:
        st.subheader("2. Deterministik Verifier")
        st.write(f"**Karar:** `{verdict['status']}`")
        st.write(f"**Gerekçe:** {verdict['reason']}")
        if verdict.get("violated_rule"):
            st.write(f"**Kural Kodu:** `{verdict['violated_rule']}`")
        st.write("**Denetlenen Adımlar:**")
        for s in verdict.get("checked_steps", []):
            st.write(f"- {s}")

    with col3:
        st.subheader("3. Görsel Kanıt (VLM) ve BT Günlüğü")
        if FRAME_PATH.exists():
            st.image(str(FRAME_PATH), caption="Robot Kamerası Son Görüntü", use_container_width=True)
        if res["vlm_obs"]:
            st.write(f"**VLM Özeti:** {res['vlm_obs']['scene_summary']}")
            st.json(res["vlm_obs"]["detected_objects"])
        if res["vlm_diffs"]:
            for diff in res["vlm_diffs"]:
                st.error(diff)
        st.write("**Yürütme Günlüğü:**")
        for log_line in outcome.get("logs", []):
            st.code(log_line, language="text")
