import asyncio
import sys
import os
import uuid
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

from my_agent.agent_fixed import EnhancedCodebaseAgent as CodebaseAgentSystem

# Add the parent directory to Python path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

app = FastAPI(title="CodePilot Server", version="2.1-streaming-fixed")


class ChatRequest(BaseModel):
    repo_path: str
    query: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    status: str = "success"


# In-memory session tracking
active_sessions = {}


@app.post("/chat/stream")
async def chat_with_agent_stream(request: ChatRequest):
    """
    Enhanced streaming endpoint with word-by-word chunking for smooth UX.
    """
    print(f"\n{'=' * 60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Stream request received")
    print(f"Repo: {request.repo_path}")
    print(f"Query: {request.query}")

    # Validate repository path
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

        try:
            accumulated_text = ""
            last_sent_length = 0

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

                # Handle final response
                if hasattr(event, 'is_final_response') and event.is_final_response():
                    print(
                        f"  ✓ Final response ({len(accumulated_text)} chars)")
                    yield sse_event({"type": "final"})
                    break

            # Cleanup session tracking
            if session_id in active_sessions:
                del active_sessions[session_id]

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
