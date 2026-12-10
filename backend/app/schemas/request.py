
from pydantic import BaseModel


class MessageRequest(BaseModel):
    message: str
    username: str
