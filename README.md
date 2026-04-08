# Multi-Agent Template

A multi-agent system built with `pydantic_ai`, featuring a leader-agent architecture where a central Leader agent coordinates with multiple Assistant agents to handle user requests.


## Architecture

The system consists of three main components:

```
User → Leader Agent 
          ├──Assistant Agent1
          ├──Assistant Agent2
          ├──Assistant Agent3
          └──...
```

### Components

- **LeaderAgent**: The main orchestrator that interacts with users, manages conversation history, and delegates tasks to registered assistants.
- **AssistantAgent**: Worker agents that perform specific tasks requested by the Leader. It is suggested that worker agents have broad access to tool functions correlate to their names.
- **Orchestrator**: Base class for agent registration and message routing.
- **HistorySum**: Base class providing conversation summarization capabilities.

## Prerequisites

- Python 3.9+
- OpenAI compatible provider API key

## Installation

1. Clone the repository:
```bash
git clone <https://github.com/Raymondm0/Multi-Agent-Template>
cd multi-agent-template
```

2. Install dependencies:

- Dependencies below are only for this template, please install other dependencies for further development manually
```bash 
pip install pydantic-ai python-dotenv 
```

3. Set up your DeepSeek API key:
   - Create a `.env` file in the project root
   - Add your API key:
```
DEEPSEEK_API_KEY=<your_api_key_here>
```

## File Structure

```
multi-agent-test/
├── AgentStructures.py   # Base classes: Message, Orchestrator, HistorySum
├── Assistant.py         # AssistantAgent implementation
├── Leader.py           # LeaderAgent implementation
├── main.py             # Entry point and example usage
└── .env                # API key configuration
```

## Usage

Run the main script to start the interactive session:

```bash
python main.py
```

### Example

```python
from Leader import LeaderAgent
from Assistant import AssistantAgent

# Create agents
leader = LeaderAgent()
assistant = AssistantAgent(name="material computation assistant")

# Register assistant with leader
leader.register(assistant)

# Run the leader (handles user input in a loop)
await leader.run_leader("Your question here")
```

## How It Works

### 1. Message Routing
- `Message` objects carry `sender`, `receiver`, and `message` content
- Leader routes messages to registered assistants via `route()` method
- Assistants respond with their own `Message` objects

### 2. Conversation Management
- Leader maintains `user_history` for tracking conversation context
- Automatically summarizes conversations when history exceeds 6 messages
- Token usage is tracked for each run

### 3. Assistant Integration
- Assistants are registered with the Leader using `register()`
- Leader can query registered assistant names via `get_register_names()`
- Leader sends tasks to assistants using `send_message(assistant_name, message)`

## Customization

### Adding a New Assistant

```python
# Create a custom assistant
custom_assistant = AssistantAgent(
    name="custom assistant",
    tool_box=[your_function1, your_function2]  # Optional tools
)

# Register with leader
leader.register(custom_assistant)
```

### Modifying System Prompts

Edit the `system_prompt` parameter in `Leader.py` or `Assistant.py`:

```python
self.agent = Agent(
    model,
    system_prompt="Your custom system prompt here",
)
```

## Notes

- The system uses DeepSeek's reasoning model (`deepseek-reasoner`)
- Conversation history is automatically summarized when length exceeds 6 messages
- Token usage is logged after each interaction
- Error handling is built into the message routing system

## Future Enhancements

- Add more specialized assistant agents
- Implement persistent conversation storage
- Add support for multiple LLM providers
- Enhance error recovery and retry logic