from pydantic import BaseModel
from typing import Optional

class PVCase(BaseModel):
    call_id: str
    file_name: str
    transcript: Optional[str] = None
    call_type: Optional[str] = None
    drug_name: Optional[str] = None
    reported_symptom: Optional[str] = None
    severity: Optional[str] = None
    patient_age: Optional[int] = None
    caller_sentiment: Optional[str] = None
    case_summary: Optional[str] = None
    pv_priority: Optional[str] = None
