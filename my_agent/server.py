import asyncio
import sys
import os
import uuid
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn
from pathlib import Path

from my_agent.agent import EnhancedCodebaseAgent as CodebaseAgentSystem

# Add the parent directory to Python path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

app = FastAPI(title="CodePilot Server", version="2.1-streaming-fixed")


class ChatRequest(BaseModel):
    repo_path: str
    query: str
    session_id: str | None = None
    auto_approve: bool | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    status: str = "success"


# In-memory session tracking
active_sessions = {}
approval_events: dict[str, asyncio.Event] = {}
approval_status: dict[str, str] = {}  # pending | approved | rejected


# Workspace root restriction (security)
WORKSPACE_ROOT = os.getenv("WORKSPACE_ROOT") or os.getcwd()
HITL_ENABLED = os.getenv("HITL_ENABLED", "false").lower() in {
    "1", "true", "yes"}


def _validate_repo_path(repo_path: str) -> Path:
    """Ensure the provided repo_path exists, is a directory, and is within WORKSPACE_ROOT."""
    repo_path_obj = Path(repo_path).resolve()
    root_obj = Path(WORKSPACE_ROOT).resolve()

    if not repo_path_obj.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Repository path '{repo_path}' does not exist"
        )
    if not repo_path_obj.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Path '{repo_path}' is not a directory"
        )
    try:
        repo_path_obj.relative_to(root_obj)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Security error: repo_path must be within WORKSPACE_ROOT '{root_obj}'"
        )
    return repo_path_obj


@app.post("/chat/stream")
async def chat_with_agent_stream(request: ChatRequest, http_request: Request):
    """
    Enhanced streaming endpoint with word-by-word chunking for smooth UX.
    """
    print(f"\n{'=' * 60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Stream request received")
    print(f"Repo: {request.repo_path}")
    print(f"Query: {request.query}")

    # Validate repository path within workspace root
    _validate_repo_path(request.repo_path)

    # Import required modules
    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types
    except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Server configuration error: {str(e)}"
        )

    # Session setup
    session_id = request.session_id or f"session_{uuid.uuid4().hex[:12]}_{int(datetime.now().timestamp())}"
    app_name = "code_pilot"
    user_id = f"vscode_user_{uuid.uuid4().hex[:8]}"

    print(f"Session ID: {session_id}")

    # Initialize agent
    system = CodebaseAgentSystem(repo_path=request.repo_path)
    session_service = InMemorySessionService()

    try:
        await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id
        )
    except Exception as e:
        print(f"Session creation warning: {e}")

    # Track session
    active_sessions[session_id] = {
        "repo_path": request.repo_path,
        "user_id": user_id,
        "created_at": datetime.now(),
        "query": request.query
    }

    runner = Runner(
        agent=system.agent,
        app_name=app_name,
        session_service=session_service
    )

    user_content = types.Content(
        role='user',
        parts=[types.Part(text=request.query)]
    )

    async def event_generator():
        """Generator that yields SSE events with word-by-word streaming."""

        def sse_event(data_obj):
            """Helper to format SSE messages."""
            return f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n"

        # Send session info
        yield sse_event({"type": "session", "session_id": session_id})

        # Human-in-the-Loop planning phase
        if HITL_ENABLED and not request.auto_approve:
            # Emit a minimal plan event; real plans can be added from agent metadata
            plan = {
                "summary": "Agent will analyze codebase and respond. No destructive actions planned.",
                "actions": [],
            }
            approval_events[session_id] = asyncio.Event()
            approval_status[session_id] = "pending"
            yield sse_event({
                "type": "plan",
                "status": "pending",
                "session_id": session_id,
                "plan": plan,
            })

            # Wait for approval or rejection or client disconnect
            while True:
                if await http_request.is_disconnected():
                    yield sse_event({"type": "final", "reason": "client_disconnected"})
                    return
                status = approval_status.get(session_id)
                if status == "approved":
                    yield sse_event({"type": "plan", "status": "approved", "session_id": session_id})
                    break
                if status == "rejected":
                    yield sse_event({"type": "plan", "status": "rejected", "session_id": session_id})
                    return
                # periodic heartbeat while waiting
                await asyncio.sleep(0.5)

        try:
            accumulated_text = ""
            last_sent_length = 0
            last_heartbeat = datetime.now()

            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=user_content
            ):
                # Handle tool calls
                if hasattr(event, 'tool_calls') and event.tool_calls:
                    tool_names = [tc.name for tc in event.tool_calls]
                    print(f"  → Tools: {', '.join(tool_names)}")

                    yield sse_event({
                        "type": "event",
                        "phase": "tool_calls",
                        "tool_calls": [
                            {
                                "name": tc.name,
                                "parameters": getattr(tc, 'parameters', None)
                            }
                            for tc in event.tool_calls
                        ]
                    })
                    continue

                # Handle content streaming
                if hasattr(event, 'content') and event.content and event.content.parts:
                    for part in event.content.parts:
                        text = getattr(part, 'text', None)
                        if text:
                            accumulated_text += text

                            # Stream new content word-by-word
                            new_text = accumulated_text[last_sent_length:]
                            if new_text:
                                # Split into smaller chunks for smoother streaming
                                words = new_text.split(' ')

                                for i, word in enumerate(words):
                                    # Add space back except for last word (might be incomplete)
                                    if i < len(words) - 1:
                                        chunk = word + ' '
                                    else:
                                        # Last word might be incomplete, send it anyway
                                        chunk = word

                                    if chunk.strip():  # Only send non-empty chunks
                                        yield sse_event({
                                            "type": "event",
                                            "phase": "content",
                                            "text": chunk
                                        })
                                        # Small delay for smooth word-by-word effect
                                        await asyncio.sleep(0.02)

                                last_sent_length = len(accumulated_text)

                # Heartbeat keepalive every 10s
                now = datetime.now()
                if (now - last_heartbeat).total_seconds() >= 10:
                    yield sse_event({"type": "keepalive", "ts": now.isoformat()})
                    last_heartbeat = now

                # Client disconnect detection
                if await http_request.is_disconnected():
                    print("Client disconnected; stopping stream")
                    yield sse_event({"type": "final", "reason": "client_disconnected"})
                    break

                # Handle final response
                if hasattr(event, 'is_final_response') and event.is_final_response():
                    print(
                        f"  ✓ Final response ({len(accumulated_text)} chars)")
                    yield sse_event({"type": "final"})
                    break

            # Cleanup session tracking
            if session_id in active_sessions:
                del active_sessions[session_id]
            approval_events.pop(session_id, None)
            approval_status.pop(session_id, None)

        except Exception as e:
            print(f"ERROR: Stream error: {e}")
            import traceback
            traceback.print_exc()
            yield sse_event({
                "type": "error",
                "message": f"An error occurred: {str(e)}"
            })

    print(f"{'=' * 60}\n")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable buffering in nginx
        }
    )


@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    """
    Non-streaming endpoint for backward compatibility.
    """
    print(f"\n{'=' * 60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Non-stream request")
    print(f"Repo: {request.repo_path}")
    print(f"Query: {request.query}")

    session_id = request.session_id or f"session_{uuid.uuid4().hex[:12]}_{int(datetime.now().timestamp())}"

    try:
        # Validate repository path within workspace root
        _validate_repo_path(request.repo_path)

        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types
        except ImportError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Server configuration error: {str(e)}"
            )

        system = CodebaseAgentSystem(repo_path=request.repo_path)
        session_service = InMemorySessionService()
        app_name = "code_pilot"
        user_id = f"vscode_user_{uuid.uuid4().hex[:8]}"

        try:
            await session_service.create_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
        except Exception as e:
            print(f"Session warning: {e}")

        active_sessions[session_id] = {
            "repo_path": request.repo_path,
            "user_id": user_id,
            "created_at": datetime.now(),
            "query": request.query
        }

        runner = Runner(
            agent=system.agent,
            app_name=app_name,
            session_service=session_service
        )

        user_content = types.Content(
            role='user',
            parts=[types.Part(text=request.query)]
        )

        final_response = None
        event_count = 0

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_content
        ):
            event_count += 1

            if hasattr(event, 'tool_calls') and event.tool_calls:
                for tool_call in event.tool_calls:
                    print(f"  → Tool: {tool_call.name}")

            if event.is_final_response() and event.content and event.content.parts:
                final_response = event.content.parts[0].text
                print(f"  ✓ Response ({len(final_response)} chars)")

        if not final_response:
            final_response = "I apologize, but I couldn't generate a response. Please try again."

        if session_id in active_sessions:
            del active_sessions[session_id]

        print(f"{'=' * 60}\n")

        return ChatResponse(
            answer=final_response,
            session_id=session_id,
            status="success"
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

        if session_id in active_sessions:
            del active_sessions[session_id]

        raise HTTPException(
            status_code=500,
            detail=f"Server error: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """Health check with system info."""
    try:
        import subprocess
        rg_result = subprocess.run(
            ["rg", "--version"],
            capture_output=True,
            text=True,
            timeout=2
        )
        rg_available = rg_result.returncode == 0
        rg_version = rg_result.stdout.split(
            '\n')[0] if rg_available else "Not installed"
    except Exception:
        rg_available = False
        rg_version = "Not found"

    return {
        "status": "ok",
        "message": "CodePilot server (streaming-fixed)",
        "version": "2.1-streaming-fixed",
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
    """List active sessions."""
    return {
        "total_sessions": len(active_sessions),
        "sessions": [
            {
                "session_id": sid,
                "repo_path": info["repo_path"],
                "created_at": info["created_at"].isoformat(),
                "last_query": info["query"][:100]
            }
            for sid, info in active_sessions.items()
        ]
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    if session_id in active_sessions:
        del active_sessions[session_id]
        return {"status": "deleted", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@app.post("/sessions/{session_id}/approve")
async def approve_plan(session_id: str):
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    approval_status[session_id] = "approved"
    event = approval_events.get(session_id)
    if event and not event.is_set():
        event.set()
    return {"status": "approved", "session_id": session_id}


@app.post("/sessions/{session_id}/reject")
async def reject_plan(session_id: str):
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    approval_status[session_id] = "rejected"
    event = approval_events.get(session_id)
    if event and not event.is_set():
        event.set()
    return {"status": "rejected", "session_id": session_id}


@app.on_event("startup")
async def startup_event():
    """Startup checks."""
    print("\n" + "=" * 60)
    print("🚀 CodePilot Server (Streaming-Fixed) Starting...")
    print("=" * 60)
    print(f"Working directory: {os.getcwd()}")
    print(f"Python: {sys.version.split()[0]}")

    try:
        import subprocess
        result = subprocess.run(
            ["rg", "--version"],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            print(f"✅ Ripgrep: {result.stdout.split()[1]}")
        else:
            print("⚠️  Ripgrep not found")
    except Exception:
        print("⚠️  Ripgrep not found")

    try:
        import google.adk
        print("✅ Google ADK available")
    except ImportError:
        print("⚠️  Google ADK not found")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    print("\n🚀 Starting CodePilot Server (Streaming-Fixed)...")
    print("📡 Server: http://127.0.0.1:8000")
    print("📖 API docs: http://127.0.0.1:8000/docs")
    print("\nPress CTRL+C to stop\n")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
