import asyncio

from Leader import LeaderAgent
from Assistant import AssistantAgent


leader = LeaderAgent()
assistant = AssistantAgent(name="material computation assistant")
leader.register(assistant)

async def run():
    while True:
        try:
            print("user: ")
            user_input = input()
            result = await leader.run_leader(user_input)
            print(result)
        except Exception as e:
            print(f"Warning: {str(e)}")
            continue

if __name__ == "__main__":
    asyncio.run(run())
