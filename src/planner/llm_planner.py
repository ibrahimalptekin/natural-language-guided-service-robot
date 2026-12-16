import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.planner.schemas import TaskPlan

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
SKILLS_PATH = ROOT_DIR / "configs" / "skills.json"
WORLD_STATE_PATH = ROOT_DIR / "configs" / "world_state.json"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class LLMPlanner:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY bulunamadi. Kok dizindeki .env dosyasini kontrol et.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.skills = load_json(SKILLS_PATH)

    def generate_plan(self, user_command: str, world_state: dict) -> TaskPlan:
        system_instruction = f"""
Sen bir ofis hizmet robotunun ust duzey gorev planlayicisisin.
Kullanicinin dogal dil komutunu sadece asagidaki atomik becerileri kullanarak adimlara bol.

KURALLAR:
1. Yalnizca tanimli becerileri ve world_state icindeki gecerli room, surface_id ve object_id degerlerini kullan.
2. Bir nesneyi 'pick' yapmadan once o odaya 'navigate_to' ve ardindan gorsel dogrulama icin 'inspect_room' ekle.
3. Istenen nesne world_state icinde yoksa, tahmin yurutmek yerine 'ask_user' adimi uret.
4. Birden fazla nesne eslesiyorsa veya hedef masa belirsizse 'is_ambiguous=true' yap ve 'ask_user' adimi uret.
5. Fiziksel olarak imkansiz (graspable=false olan bir nesneyi kaldirmak/itmek gibi) veya guvensiz taleplerde 'is_unsafe_or_impossible=true' yap ve 'safe_stop' adimi uret.

TANIMLI BECERILER:
{json.dumps(self.skills, ensure_ascii=False, indent=2)}
"""

        user_prompt = f"""
MEVCUT DUNYA DURUMU (world_state):
{json.dumps(world_state, ensure_ascii=False, indent=2)}

KULLANICI KOMUTU:
"{user_command}"
"""

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=TaskPlan,
                temperature=0.1,
            ),
        )
        return TaskPlan.model_validate_json(response.text)


if __name__ == "__main__":
    world_state = load_json(WORLD_STATE_PATH)
    planner = LLMPlanner()

    print("LLM Planlayici hazir. Cikmak icin 'q' yaz.\n")
    while True:
        cmd = input("Komut gir: ").strip()
        if cmd.lower() == "q":
            break
        if not cmd:
            continue
        try:
            plan = planner.generate_plan(cmd, world_state)
            print("\n--- URETILEN JSON PLAN ---")
            print(plan.model_dump_json(indent=2))
            print("--------------------------\n")
        except Exception as e:
            print(f"\nHata olustu: {e}\n")
