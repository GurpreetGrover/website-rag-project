from pydantic import BaseModel, HttpUrl
from typing import List

class SearchRequest(BaseModel):
    """Defines the structure for a search request."""
    url: HttpUrl
    query: str

class SearchResponse(BaseModel):
    """Defines the structure for a search response."""
    answer: str
    message: str