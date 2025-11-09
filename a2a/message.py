from datetime import datetime
from typing import Optional
import uuid

class A2AMessage:
    def __init__(self, sender: str, receiver: str, content: str, message_type: str = "inform", metadata: Optional[dict] = None):
        self.message_id = str(uuid.uuid4())
        self.timestamp = datetime.utcnow().isoformat()
        self.sender = sender
        self.receiver = receiver
        self.message_type = message_type  # e.g., "inform", "task", "response"
        self.content = content
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "message_id": self.message_id,
            "timestamp": self.timestamp,
            "sender": self.sender,
            "receiver": self.receiver,
            "message_type": self.message_type,
            "content": self.content,
            "metadata": self.metadata,
        }

    def __repr__(self):
        return f"<A2AMessage {self.message_type} from {self.sender} to {self.receiver}>"
