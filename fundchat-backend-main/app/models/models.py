from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from datetime import datetime

class QueryRequest(BaseModel):
    query: str
    fund_id: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]

class DocumentUploadResponse(BaseModel):
    filename: str
    status: str
    message: str
    fund_id: Optional[str] = None

class FundResponse(BaseModel):
    fund_id: str
    fund_name: str
    created_at: datetime
    updated_at: datetime
    document_count: int
    summary: str

class FundListResponse(BaseModel):
    funds: List[FundResponse]


class ChatRequest(BaseModel):
    message: str
    top_k: int = 3

class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
