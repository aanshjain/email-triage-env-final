from pydantic import BaseModel


class Observation(BaseModel):
    email_subject: str
    sender: str
    contains_keyword_urgent: bool
    contains_attachment: bool


class Action(BaseModel):
    label: str  # "urgent", "normal", "spam"


class Reward(BaseModel):
    score: float
