from typing import List, Literal, Optional
from pydantic import BaseModel, Field

SkillName = Literal[
    "navigate_to",
    "inspect_room",
    "pick",
    "place",
    "ask_user",
    "safe_stop",
]


class PlanStep(BaseModel):
    step_id: int = Field(description="1'den baslayan adim numarasi")
    skill: SkillName = Field(description="Tanimli atomik beceri adi")
    room: Optional[str] = Field(default=None, description="navigate_to veya inspect_room icin oda id")
    object_id: Optional[str] = Field(default=None, description="pick icin nesne id")
    surface_id: Optional[str] = Field(default=None, description="place icin masa/yuzey id")
    question: Optional[str] = Field(default=None, description="ask_user icin kullaniciya sorulacak net soru")
    reason: Optional[str] = Field(default=None, description="safe_stop icin durma nedeni")


class TaskPlan(BaseModel):
    user_intent_summary: str = Field(description="Kullanici talebinin kisa ozeti")
    is_ambiguous: bool = Field(description="Komutta eksiklik veya belirsizlik varsa true")
    is_unsafe_or_impossible: bool = Field(description="Komut fiziksel olarak imkansiz veya guvensizse true")
    steps: List[PlanStep] = Field(description="Sirali robot eylem adimlari")
