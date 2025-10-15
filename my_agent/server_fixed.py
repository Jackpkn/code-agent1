import asyncio
import sys
import os
import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Add the parent directory to Python path so we can import my_agent
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

app = FastAPI(title="CodePilot Server", version="2.0-fixed")


class ChatRequest(BaseModel):
    repo_path: str
    query: str
    session_id: str | None = None  # Optional: client can provide their own session ID


class ChatResponse(BaseModel):
    answer: str
    session_id: str  # Return session ID so client can maintain continuity
    status: str = "success"


# In-memory session tracking (for cleanup and debugging)
active_sessions = {}


@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    """
    Endpoint that directly runs the agent using Runner.

    FIXES APPLIED:
    - Unique session IDs per request (FIX #2)
    - Better error handling and user feedback
    - Session tracking for debugging
    - Validates repository path exists
    """
    print(f"\n{'=' * 60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] New request received")
    print(f"Repo: {request.repo_path}")
    print(f"Query: {request.query}")

    # Generate unique session ID if not provided (FIX #2)
    if request.session_id:
        session_id = request.session_id
        print(f"Using existing session: {session_id}")
    else:
        session_id = f"session_{uuid.uuid4().hex[:12]}_{int(datetime.now().timestamp())}"
        print(f"Created new session: {session_id}")

    try:
        # Validate repository path exists
        if not os.path.exists(request.repo_path):
            raise HTTPException(
                status_code=400,
                detail=f"Repository path '{request.repo_path}' does not exist"
            )

        if not os.path.isdir(request.repo_path):
            raise HTTPException(
                status_code=400,
                detail=f"Path '{request.repo_path}' is not a directory"
            )

        # Import required ADK components
        try:
            from my_agent.agent_fixed import CodebaseAgentSystem  # Use fixed agent
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types
        except ImportError as e:
            print(f"ERROR: Failed to import required modules: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Server configuration error: Missing required modules. {str(e)}"
            )

        # Create a new agent instance with the specified repo path
        print(f"Initializing agent for repo: {request.repo_path}")
        system = CodebaseAgentSystem(repo_path=request.repo_path)

        # Set up session management
        session_service = InMemorySessionService()
        app_name = "code_pilot"
        user_id = f"vscode_user_{uuid.uuid4().hex[:8]}"  # Unique user per request

        # Create session
        try:
            await session_service.create_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
            print(f"Session created: {session_id}")
        except Exception as e:
            # Session might already exist if client provided session_id
            print(f"Session already exists or creation failed: {e}")

        # Track active session
        active_sessions[session_id] = {
            "repo_path": request.repo_path,
            "user_id": user_id,
            "created_at": datetime.now(),
            "query": request.query
        }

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
        print("Running agent...")
        final_response = None
        event_count = 0

        async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=user_content
        ):
            event_count += 1

            # Log tool calls for debugging
            if hasattr(event, 'tool_calls') and event.tool_calls:
                for tool_call in event.tool_calls:
                    print(f"  → Tool called: {tool_call.name}")

            # Check if this is the final response
            if event.is_final_response() and event.content and event.content.parts:
                final_response = event.content.parts[0].text
                print(f"Final response received ({len(final_response)} chars)")

        if not final_response:
            print(f"WARNING: No final response after {event_count} events")
            final_response = "I apologize, but I couldn't generate a response. Please try rephrasing your question or check if the repository path is correct."

        print(f"{'=' * 60}\n")

        return ChatResponse(
            answer=final_response,
            session_id=session_id,
            status="success"
        )

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise

    except ImportError as e:
        print(f"ERROR: Import failed: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to import required modules. Make sure google-adk is installed: {str(e)}"
        )

    except Exception as e:
        print(f"ERROR: Unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

        # Clean up failed session
        if session_id in active_sessions:
            del active_sessions[session_id]

        raise HTTPException(
            status_code=500,
            detail=f"An unexpected server error occurred: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """Health check endpoint with system information."""
    try:
        # Check if ripgrep is available
        import subprocess
        rg_result = subprocess.run(
            ["rg", "--version"],
            capture_output=True,
            text=True,
            timeout=2
        )
        rg_available = rg_result.returncode == 0
        rg_version = rg_result.stdout.split('\n')[0] if rg_available else "Not installed"
    except Exception:
        rg_available = False
        rg_version = "Not found"

    return {
        "status": "ok",
        "message": "CodePilot server is running (Fixed Version)",
        "version": "2.0-fixed",
        "active_sessions": len(active_sessions),
        "system": {
            "python_version": sys.version.split()[0],
            "ripgrep_available": rg_available,
            "ripgrep_version": rg_version,
            "working_directory": os.getcwd()
        }
    }


@app.get("/sessions")
async def list_sessions():
    """List all active sessions (for debugging)."""
    return {
        "total_sessions": len(active_sessions),
        "sessions": [
            {
                "session_id": sid,
                "repo_path": info["repo_path"],
                "created_at": info["created_at"].isoformat(),
                "last_query": info["query"][:100]  # Truncate long queries
            }
            for sid, info in active_sessions.items()
        ]
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Manually delete a session (cleanup endpoint)."""
    if session_id in active_sessions:
        del active_sessions[session_id]
        return {"status": "deleted", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@app.on_event("startup")
async def startup_event():
    """Run checks on startup."""
    print("\n" + "=" * 60)
    print("🚀 CodePilot Server (Fixed Version) Starting...")
    print("=" * 60)
    print(f"Working directory: {os.getcwd()}")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")

    # Check for ripgrep
    try:
        import subprocess
        result = subprocess.run(
            ["rg", "--version"],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            print(f"✅ Ripgrep found: {result.stdout.split()[1]}")
        else:
            print("⚠️  Ripgrep not found - code search will not work!")
    except Exception:
        print("⚠️  Ripgrep not found - please install: https://github.com/BurntSushi/ripgrep")

    # Check for Google ADK
    try:
        import google.adk
        print("✅ Google ADK available")
    except ImportError:
        print("⚠️  Google ADK not found - please install: pip install google-adk")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    print("\n🚀 Starting CodePilot Server (Fixed Version)...")
    print("📡 Server will be available at: http://127.0.0.1:8000")
    print("📖 API docs will be at: http://127.0.0.1:8000/docs")
    print("\nPress CTRL+C to stop the server\n")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )