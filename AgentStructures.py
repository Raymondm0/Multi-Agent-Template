from typing import *
import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = ChatOpenAI(
    model="deepseek-reasoner",
    api_key=api_key,
    base_url="https://api.deepseek.com/v1",
)

class Message:
    """Saves the information of your message like an email so that it could be sent out and received successfully"""
    def __init__(self,
                 sender: str = None,
                 receiver: str = None,
                 message: str = None
                 ):
        self.sender = sender
        self.receiver = receiver
        self.message = message

class Orchestrator():
    """Prototype for cross agent communication and component management"""
    def __init__(self):
        self.registered_agents = {} # agent.name: agent object

    def register(self, agent):
        pass

    def get_register_names(self) -> Sequence[str]:
        pass

    def route(self, message: Message) -> Message:
        pass

class HistorySum:
    def __init__(self):
        self.sum_agent = model

    async def summarize_conversation(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        pass
