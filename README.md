# LangGraph Coding Assistant

A robust, multi-agent coding assistant built using **LangGraph** and **LangChain**. This project demonstrates a cyclic, stateful workflow where multiple AI personas collaborate to write, test, and review code before final human approval.

## Architecture

The system operates as a finite state machine using LangGraph. Agents read and write to a shared "State" dictionary:

- **Developer Agent**: Takes the task (or feedback) and writes/refines Python code.
- **QA Tester Agent**: Analyzes the code, generates comprehensive PyTest unit tests, and simulates execution.
- **Reviewer Agent**: Evaluates the code against best practices and test results. It routes the flow back to the Developer if the code is rejected, or approves it.
- **Human-in-the-Loop (HITL)**: LangGraph `MemorySaver` checkpointer is used to pause execution. A human user reviews the finalized code before it is fully approved, or injects feedback to route it back to the Developer.

## Requirements

- Python 3.9+
- OpenAI API Key (or another supported LangChain LLM provider)

## Setup and Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Amogh0786/langgraph-coding-assistant.git
   cd langgraph-coding-assistant
   ```

2. **Set up a Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```env
   OPENAI_API_KEY="sk-your-real-api-key-here"
   ```

## Usage

Run the main script:
```bash
python main.py
```

1. The workflow will automatically start the task defined in `main.py` (`initial_task`).
2. The AI agents will cycle through the Developer -> QA -> Reviewer loops.
3. Execution will pause at the **Human Review** node.
4. You will be prompted in your terminal to approve `(y/n)` or provide specific feedback.
5. If approved, the workflow ends. If rejected, it routes back to the Developer with your feedback.
