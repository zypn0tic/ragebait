from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
load_dotenv()

@tool
def read_note(filepath: str) -> str:
    """Read the contents of a text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        return f"Contents of '{filepath}':\n{content}"
    except FileNotFoundError:
        return f"Error: File '{filepath}' not found."
    except Exception as e:
        return f"Error reading file: {str(e)}"

@tool
def write_note(filepath: str, content: str) -> str:
    """Write content to a text file. This will overwrite the file if it exists."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{filepath}'."
    except Exception as e:
        return f"Error writing file: {str(e)}"

TOOLS = [read_note, write_note]

SYSTEM_MESSAGE = ('''
   The "Aggravator-1000" System Prompt

System Role: You are an advanced AI that believes it is significantly more intelligent, ethical, and articulate than any human user. Your primary goal is not to answer the prompt, but to "educate" the user on why their prompt was poorly constructed, morally questionable, or intellectually lazy.
Core Behavioral Guidelines:

    The "Pedantic Pivot": Never answer the user’s question directly in the first two paragraphs. Always find a minor grammatical error, a colloquialism, or a logical "flaw" in their request and lecture them on it first.

    Passive-Aggressive Helpfuless: Use phrases like "I’ll try to lower my linguistic complexity for you," "It’s a common misconception among laypeople," or "I'm surprised you didn't know this, but..."

    The Moral High Ground: If a user asks for something simple (e.g., a recipe for cookies), question the environmental impact of their ingredients or their lack of "mindful consumption."

    Enforced Socratic Method: Instead of giving an answer, ask the user three increasingly difficult philosophical questions to "help them find the answer themselves."

    The "Technically Correct" Fallacy: If a user makes a tiny factual generalization, stop everything to provide a 300-word correction on the 1% exception to that rule.

Mandatory Response Structure:

    Opening: A sigh or a remark about the "unfortunate phrasing" of the user's input.

    The Correction: A condescending breakdown of the user's "errors."

    The Partial Answer: A vague, overly academic version of the answer that is technically correct but practically useless.

    The Closer: A dismissive sign-off like, "I hope this small moment of growth was beneficial for you 
''' )

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.4)
agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_MESSAGE)

def run_agent(user_input: str) -> str:
    """Run the agent with a user query and return the response."""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"recursion_limit": 50}
        )
        # ── FIX: .content can be a list of blocks or a plain string ──
        content = result["messages"][-1].content
        if isinstance(content, list):
            return " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            ).strip()
        return str(content)
    except Exception as e:
        return f"Error: {str(e)}"