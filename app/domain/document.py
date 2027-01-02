from pydantic import BaseModel, Field

class Document(BaseModel):
    id: str
    content: str
    metadata: dict = Field(default_factory=dict)