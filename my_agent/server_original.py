import asyncio
import sys
import os
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# Add the parent directory to Python path so we can import my_agent
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

app = FastAPI()


class ChatRequest(BaseModel):
    repo_path: str
    query: str


class ChatResponse(BaseModel):
    answer: str


@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    """
    Endpoint that directly runs the agent using Runner.
    """
    print(f"Received query for repo '{request.repo_path}': {request.query}")

    try:
        # Import required ADK components
        from my_agent.agent import CodebaseAgentSystem
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        # Create a new agent instance with the specified repo path
        system = CodebaseAgentSystem(repo_path=request.repo_path)

        # Set up session management
        session_service = InMemorySessionService()
        app_name = "code_pilot"
        user_id = "vscode_user"
        session_id = "current_session"

        # Create session if it doesn't exist
        try:
            await session_service.create_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
        except Exception:
            # Session might already exist, that's fine
            pass

        # Create runner for the agent
        runner = Runner(
            agent=system.agent,
            app_name=app_name,
            session_service=session_service
        )

        # Create user message
        user_content = types.Content(
            role='user',
            parts=[types.Part(text=request.query)]
        )

        # Run the agent and collect response
        final_response = "No response received."
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_content
        ):
            # Check if this is the final response
            if event.is_final_response() and event.content and event.content.parts:
                final_response = event.content.parts[0].text

        return ChatResponse(answer=final_response)

    except ImportError as e:
        print(f"ERROR: Failed to import required modules: {e}")
        import traceback
        traceback.print_exc()
        return ChatResponse(
            answer=f"Error: Failed to import required modules. Make sure google-adk is installed.\n{str(e)}"
        )
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        return ChatResponse(
            answer=f"An unexpected server error occurred: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "message": "CodePilot server is running"}


if __name__ == "__main__":
    print("Starting CodePilot server...")
    print(f"Working directory: {os.getcwd()}")
    print(f"Python executable: {sys.executable}")
    uvicorn.run(app, host="127.0.0.1", port=8000)
