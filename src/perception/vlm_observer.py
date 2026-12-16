import copy
import json
import os
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
WORLD_STATE_PATH = ROOT_DIR / "configs" / "world_state.json"
DEFAULT_FRAME_PATH = ROOT_DIR / "data" / "frames" / "frame.png"


class DetectedObject(BaseModel):
    label: str = Field(description="Nesnenin kisa tanimi, ornegin: kirmizi dosya, mavi dosya, beyaz kupa")
    color: str = Field(description="Baskin renk: kirmizi, mavi, beyaz, gri vb.")
    is_reachable: bool = Field(description="Masa ustunde acikta ve erisilebilir durumdaysa true")
    confidence: float = Field(description="0.0 ile 1.0 arasi guven skoru")


class SceneObservation(BaseModel):
    scene_summary: str = Field(description="Kamerada gorulen sahnenin 1 cumlelik ozeti")
    detected_objects: List[DetectedObject] = Field(description="Goruntude tespit edilen nesneler")
    path_blocked: bool = Field(description="Robotun onunu kapatan buyuk bir engel varsa true")


class VLMObserver:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY bulunamadi.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def analyze_frame(self, image_path: Path = DEFAULT_FRAME_PATH) -> SceneObservation:
        if not image_path.exists():
            raise FileNotFoundError(f"Kamera goruntusu bulunamadi: {image_path}")

        image = Image.open(image_path)

        system_instruction = """
Sen bir ofis hizmet robotunun gorsel algilama (VLM) modulusun.
Simulasyon kamerasindan gelen goruntuyu incele ve sadece gercekten gordugun nesneleri listele.
Goruntude olmayan bir nesneyi kesinlikle tahmin etme veya uydurma.
"""
        user_prompt = (
            "Bu goruntudeki masa ustu nesneleri (dosya, kupa vb.), renklerini ve "
            "robotun onunde engel olup olmadigini JSON formatinda raporla."
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[user_prompt, image],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=SceneObservation,
                temperature=0.1,
            ),
        )
        return SceneObservation.model_validate_json(response.text)

    def ground_world_state(
        self,
        world_state: dict,
        room: str,
        observation: SceneObservation,
    ) -> tuple[dict, List[str]]:
        """
        VLM ciktisi ile mevcut world_state'i karsilastirir.
        Guncellenmis world_state ve varsa tutarsizlik (discrepancy) listesini dondurur.
        """
        updated_state = copy.deepcopy(world_state)
        discrepancies: List[str] = []

        detected_colors = {
            obj.color.lower().strip()
            for obj in observation.detected_objects
            if obj.confidence >= 0.6
        }

        for obj in updated_state.get("objects", []):
            if obj["room"] != room:
                continue

            expected_color = obj["color"].lower().strip()
            if expected_color in detected_colors:
                obj["visually_verified"] = True
                obj["present"] = True
            else:
                obj["visually_verified"] = False
                obj["present"] = False
                discrepancies.append(
                    f"Tutarsizlik: '{room}' odasinda beklenen '{obj['name']}' ({obj['id']}) kamerada gorulmedi."
                )

        return updated_state, discrepancies


if __name__ == "__main__":
    with open(WORLD_STATE_PATH, "r", encoding="utf-8") as f:
        ws = json.load(f)

    observer = VLMObserver()
    print(f"Goruntu analiz ediliyor: {DEFAULT_FRAME_PATH}")
    obs = observer.analyze_frame(DEFAULT_FRAME_PATH)

    print("\n--- VLM SAHNE GOZLEMI ---")
    print(obs.model_dump_json(indent=2))

    new_ws, diffs = observer.ground_world_state(ws, room="toplanti_odasi", observation=obs)
    print("\n--- GORSEL TEMELLENDIRME SONUCU ---")
    if diffs:
        for d in diffs:
            print("UYARI:", d)
    else:
        print("Tum beklenen nesneler kamerada basariyla dogrulandi!")
