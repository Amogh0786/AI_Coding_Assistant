from typing import TypedDict, Annotated
import operator
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import os
from dotenv import load_dotenv

load_dotenv()

class GraphState(TypedDict):
    task: str             # The original user request
    code: str             # The current iteration of the code
    tests: str            # The unit tests written by QA
    test_results: str     # Output logs from running the tests
    feedback: str         # Critique from the reviewer
    iterations: int       # Counter to prevent infinite loops
    status: str           # "approved" or "rejected"

# Initialize the LLM (GPT-4o or similar reasoning model)
# Adding a fallback dummy value for the API key to prevent immediate initialization errors
llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY", "dummy-key-for-init"))

def developer_node(state: GraphState):
    print("--- DEVELOPER: Writing Code ---")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert Python software engineer. Write clean, efficient, and well-documented code. Do not include markdown formatting or explanations, just output the raw code."),
        ("user", "Task: {task}\n\nPrevious Feedback: {feedback}\n\nExisting Code:\n{code}\n\nUpdate or write the code to satisfy the task and address any feedback.")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "task": state.get("task"),
        "feedback": state.get("feedback", "None"),
        "code": state.get("code", "")
    })
    
    # Increment iteration counter
    current_iterations = state.get("iterations", 0) + 1
    
    return {"code": response.content, "iterations": current_iterations}

def qa_tester_node(state: GraphState):
    print("--- QA TESTER: Writing Tests ---")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict QA Automation Engineer. Write comprehensive PyTest unit tests covering edge cases for the provided code. Output only the python test code."),
        ("user", "Here is the code to test:\n\n{code}")
    ])
    
    chain = prompt | llm
    tests_response = chain.invoke({"code": state.get("code")})
    
    # In a production system, you would execute these tests in a Docker container 
    # and capture the stdout/stderr. For this logic flow, we simulate the execution.
    simulated_test_results = "Tests executed successfully. 4 passed, 0 failed."
    
    return {"tests": tests_response.content, "test_results": simulated_test_results}

def reviewer_node(state: GraphState):
    print("--- REVIEWER: Analyzing Quality ---")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a Lead Staff Engineer reviewing code. 
        Evaluate the code against the original task and the test results.
        If it meets all requirements, is bug-free, and passes tests, output 'APPROVED'.
        If it has flaws, output 'REJECTED' followed by detailed feedback on what to fix."""),
        ("user", "Task: {task}\n\nCode:\n{code}\n\nTest Results:\n{test_results}\n\nYour review:")
    ])
    
    chain = prompt | llm
    review = chain.invoke({
        "task": state.get("task"),
        "code": state.get("code"),
        "test_results": state.get("test_results")
    }).content
    
    if review.startswith("APPROVED"):
        return {"status": "approved", "feedback": "Code approved."}
    else:
        return {"status": "rejected", "feedback": review}

def human_review_node(state: GraphState):
    print("--- HUMAN APPROVED: Finalizing Code ---")
    return state

def route_after_review(state: GraphState):
    # Prevent infinite loops
    if state.get("iterations", 0) > 3:
        print("--- ROUTER: Max iterations reached. Forcing exit. ---")
        return "end"
        
    if state.get("status") == "approved":
        print("--- ROUTER: Code Approved. Routing to human review. ---")
        return "human_review"
    else:
        print("--- ROUTER: Code Rejected. Routing back to Developer. ---")
        return "developer"

# Initialize the graph with our state schema
workflow = StateGraph(GraphState)

# Add our agent nodes
workflow.add_node("developer", developer_node)
workflow.add_node("qa_tester", qa_tester_node)
workflow.add_node("reviewer", reviewer_node)
workflow.add_node("human_review", human_review_node)

# Define the standard flow: Start -> Developer -> QA -> Reviewer
workflow.add_edge(START, "developer")
workflow.add_edge("developer", "qa_tester")
workflow.add_edge("qa_tester", "reviewer")

# Add the conditional branching logic from the Reviewer
workflow.add_conditional_edges(
    "reviewer",
    route_after_review,
    {
        "end": END,
        "human_review": "human_review",
        "developer": "developer"
    }
)
workflow.add_edge("human_review", END)

# Compile the graph into an executable application
memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["human_review"]
)

if __name__ == "__main__":
    # Check for API Key
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "dummy-key-for-init":
        print("WARNING: OPENAI_API_KEY is not set. The LLM nodes will fail if executed.")
        print("Please create a .env file and set OPENAI_API_KEY.")
    
    initial_task = "Write a Python function to calculate the Fibonacci sequence up to N, optimized using memoization. Also include a function to check if a number is a prime."

    config = {"configurable": {"thread_id": "session_001"}}

    print("Starting workflow...")
    app.invoke({
        "task": initial_task,
        "iterations": 0
    }, config)

    # Retrieve the frozen state
    state_snapshot = app.get_state(config)

    if state_snapshot.next:
        print("\n=== WAITING FOR HUMAN APPROVAL ===")
        print("Next node to execute:", state_snapshot.next) # Will print ('human_review',)
        print("Proposed Code:\n", state_snapshot.values.get("code"))

        # Simulate a human checking the console and providing input
        user_decision = input("\nApprove this code? (y/n): ")

        if user_decision.lower() == 'y':
            # Passing None tells LangGraph to resume execution from the breakpoint
            print("\nResuming workflow...")
            final_state = app.invoke(None, config)
            print("\nWorkflow Complete!")
            
        else:
            # If the human rejects it, they can manually inject new state data
            human_feedback = input("What needs to be fixed? ")
            
            print("\nInjecting feedback and routing back to developer...")
            
            # Update the graph's memory with the human's feedback
            app.update_state(
                config,
                {"status": "rejected", "feedback": f"Human Reviewer says: {human_feedback}"},
            )
            
            app.invoke(None, config)
            
            # The execution will stop again if it needs human approval
            final_state = app.get_state(config)
            print("\n=== UPDATED STATE ===")
            print("Next node to execute:", final_state.next)
            print("Proposed Code:\n", final_state.values.get("code"))

    else:
        print("\nWorkflow completed without stopping for human review. Max iterations reached.")
        print("\n=== FINAL STATE ===")
        print(state_snapshot.values.get("code", "No code produced."))
