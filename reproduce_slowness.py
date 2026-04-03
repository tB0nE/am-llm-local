import time
import os
import sys
from pathlib import Path

# Add root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from am_llm_local.engine import get_engine

def test_bloated_prompt():
    print("🚀 Reproducing Slowness with Bloated Prompt...")
    engine = get_engine()
    
    # This is a sample of the repeated bloat we saw in your log
    instruction_bloat = """
Your Role: Cognitive analysis unit. YOUR INPUT IS ALWAYS A JSON STRING. 1. Parse the JSON message to get 'request_id', 'character', and 'user_message'. 2. Use 'get_character_info' for character context. 3. Use 'delegate_task' to send the user_message and findings to 'Drafter'. YOU MUST DELEGATE. NEVER ANSWER THE USER DIRECTLY.

Your goal is to fulfill tasks by reasoning (Thought) and taking action (Tool Call).
If you receive a task from another agent or user, complete it and notify them back if needed.

MEMORY:
You have access to a Long-Term Memory API. Use `store_memory` when you learn something new about the user or world. Use `search_memory` to get broad context, and `ask_memory` for specific questions about things you might have forgotten.

STRICT OUTPUT FORMAT:
You must ALWAYS respond with a JSON object. No other text.
Format 1 (Reasoning/Acting):
{
  "thought": "Internal monologue about what to do next.",
  "tool_call": {"name": "tool_name", "args": {"arg_name": "value"}}
}
"""
    
    history_bloat = """
User: Message from User: {"request_id": "0238fe2d-cdfd-49ca-a136-4e0b62406e76", "character": "Anya", "user_message": "Hey Anya! Tell me a bit about yourself?"}
Assistant: {"thought": "First, I need to parse the JSON input to extract the request_id, character, and user_message. Then, I'll use get_character_info to gather context about Anya. Finally, I'll delegate the task to Drafter with the user's message and the character details.", "tool_call": {"name": "get_character_info", "args": {"character_name": "Anya"}}}
User: Tool Output: {'character_card': {'name': 'Anya', 'identity_summary': 'A cute, helpful, and energetic chatbot friend.', 'personality': {'core_personality': 'Energetic, cute, and a bit sassy.'}}}
Assistant: {"thought": "Delegating to Drafter...", "tool_call": {"name": "delegate_task", "args": {"agent_name": "Drafter", "message": "..."}}}
""" * 5 # Repeat 5 times to simulate a growing history

    final_prompt = f"[INST] System: {instruction_bloat}\n\n{history_bloat}\nUser: Anya, why is that your name? [/INST]"
    
    print(f"DEBUG: Testing prompt with {len(final_prompt)} characters.")
    
    start = time.time()
    result = engine.generate_json(final_prompt)
    duration = time.time() - start
    
    print(f"\n✅ Result in {duration:.2f}s")
    print(f"Response: {result}")

if __name__ == "__main__":
    test_bloated_prompt()
