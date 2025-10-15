import json
import os
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import mmap
import asyncio
from typing import Dict, Any, List, Optional, TypedDict
from enum import Enum
from pydantic import BaseModel
import aiohttp as aiohttp
from dotenv import load_dotenv
from firecrawl import Firecrawl

load_dotenv()

SERVER_API_KEY = os.getenv('SERVER_API_KEY')

# Common ignore patterns for code repositories
IGNORE_PATTERNS = [
    'node_modules',
    'venv',
    '.venv',
    'env',
    '.git',
    'dist',
    'build',
    '__pycache__',
    '.pytest_cache',
    '.mypy_cache',
    'coverage',
    '.coverage',
    '*.pyc',
    '*.pyo',
    '*.egg-info',
    'package-lock.json',
    'yarn.lock',
    'pnpm-lock.yaml',
]


class RipgrepMatch(TypedDict):
    file: str
    line_number: int
    line: str
    context: List[Dict[str, Any]]


class RipgrepResponse(TypedDict, total=False):
    status: str
    message: str
    total_matches: int
    matches: List[RipgrepMatch]
    truncated: bool


class ToolType(Enum):
    SEARCH_CODE = "search_code"
    LIST_FILES = "list_files"
    READ_FILE = "read_file"
    WEB_SEARCH = "web_search"
    EXPLAIN_CODE = "explain_code"
    WRITE_CODE = "write_code"
    RUN_TESTS = "run_tests"
    GIT_OPERATIONS = "git_operations"


class AgentState(Enum):
    ANALYZE_QUERY = "analyze_query"
    TOOL_SELECTION = "tool_selection"
    EXECUTE_TOOLS = "execute_tools"
    SYNTHESIZE = "synthesize"
    RESPOND = "respond"


class ToolCall(BaseModel):
    name: str
    parameters: Dict[str, Any]
    reason: str


class AgentResponse(BaseModel):
    content: str
    tool_calls: List[ToolCall] = []
    state: Optional[AgentState] = None
    context: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


async def web_search(query: str) -> Dict[str, Any]:
    """Perform web search for additional context"""
    async with aiohttp.ClientSession() as session:
        async with session.get(
                f"https://api.serper.dev/search?q={query}",
                headers={"X-API-KEY": SERVER_API_KEY}
        ) as response:
            data = await response.json()
            return {
                "status": "success",
                "results": data.get("organic", []),
                "summary": f"Found {len(data.get('organic', []))} results for: {query}"
            }


async def ripgrep_search_async(
        pattern: str,
        repo_path: str,
        file_pattern: Optional[str] = None,
        context_lines: int = 3,
        case_sensitive: bool = False,
        max_results: int = 50
) -> RipgrepResponse:
    """Async ripgrep search without caching"""

    cmd: List[str] = [
        "rg",
        pattern,
        repo_path,
        "--json",
        f"--context={context_lines}",
        f"--max-count={max_results}",
        "--max-filesize=1M",  # Skip files larger than 1MB
        "--threads=4",  # Use 4 threads
    ]

    # Add ignore patterns
    for ignore in IGNORE_PATTERNS:
        cmd.extend(["--glob", f"!{ignore}"])

    if not case_sensitive:
        cmd.append("--ignore-case")

    if file_pattern:
        cmd.extend(["--glob", file_pattern])

    try:
        # Run ripgrep asynchronously
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )

        # type: ignore
        stdout_bytes, _ = await asyncio.wait_for(process.communicate(), timeout=30)

        if process.returncode == 1:
            return {
                "status": "no_matches",
                "message": f"No results found for pattern: {pattern}"
            }

        stdout_text: str = stdout_bytes.decode("utf-8", errors="ignore")
        lines: List[str] = stdout_text.strip().split("\n")
        matches: List[RipgrepMatch] = []

        for line in lines:
            if not line:
                continue
            try:
                data: Dict[str, Any] = json.loads(line)
                if data.get("type") == "match":
                    match_data = data["data"]
                    matches.append({
                        "file": match_data["path"]["text"],
                        "line_number": match_data["line_number"],
                        "line": match_data["lines"]["text"],
                        "context": match_data.get("submatches", []),
                    })
            except json.JSONDecodeError:
                continue

        return {
            "status": "success",
            "total_matches": len(matches),
            "matches": matches[:30],
            "truncated": len(matches) > 30,
        }

    except asyncio.TimeoutError:
        return {
            "status": "error",
            "message": "Search timed out. Try narrowing your search.",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Search failed: {str(e)}",
        }


async def list_files_async(
        repo_path: str,
        pattern: Optional[str] = None,
        limit: int = 100
) -> Dict[str, Any]:
    """Async file listing without caching"""
    try:
        cmd = ["rg", "--files", repo_path, "--threads=4"]

        # Add ignore patterns
        for ignore in IGNORE_PATTERNS:
            cmd.extend(["--glob", f"!{ignore}"])

        if pattern:
            cmd.extend(["--glob", pattern])

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(
                executor,
                lambda: subprocess.run(
                    cmd, capture_output=True, text=True, timeout=10)
            )

        files = result.stdout.strip().split('\n') if result.stdout else []
        files = [f for f in files if f]  # Remove empty strings

        return {
            "status": "success",
            "total_files": len(files),
            "files": files[:limit],
            "truncated": len(files) > limit,
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to list files: {str(e)}"
        }


async def read_file_async(
        repo_path: str,
        file_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        use_mmap: bool = True
) -> Dict[str, Any]:
    """Async file reading without caching"""
    try:
        full_path = Path(repo_path) / file_path

        if not full_path.exists():
            return {
                "status": "error",
                "message": f"File not found: {file_path}"
            }

        # Check file size
        file_size = full_path.stat().st_size

        # For small files, read normally
        if file_size < 1_000_000 or not use_mmap:  # < 1MB
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor() as executor:
                content = await loop.run_in_executor(
                    executor,
                    _read_file_sync,
                    full_path,
                    start_line,
                    end_line
                )
            return content

        # For large files, use memory mapping
        return await _read_file_mmap(full_path, start_line, end_line)

    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to read file: {str(e)}"
        }


def _read_file_sync(full_path: Path, start_line: Optional[int], end_line: Optional[int]) -> Dict[str, Any]:
    """Synchronous file reading"""
    with open(full_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if start_line and end_line:
        lines = lines[start_line - 1:end_line]
    elif start_line:
        lines = lines[start_line - 1:]

    return {
        "status": "success",
        "file": str(full_path),
        "content": ''.join(lines),
        "total_lines": len(lines)
    }


async def _read_file_mmap(full_path: Path, start_line: Optional[int], end_line: Optional[int]) -> Dict[str, Any]:
    """Memory-mapped file reading for large files"""
    loop = asyncio.get_event_loop()

    def read_mmap():
        with open(full_path, 'r+b') as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mmapped:
                content = mmapped.read().decode('utf-8')
                lines = content.split('\n')

                if start_line and end_line:
                    lines = lines[start_line - 1:end_line]
                elif start_line:
                    lines = lines[start_line - 1:]

                return '\n'.join(lines)

    with ThreadPoolExecutor() as executor:
        content = await loop.run_in_executor(executor, read_mmap)

    return {
        "status": "success",
        "file": str(full_path),
        "content": content,
        "total_lines": len(content.split('\n'))
    }


# ==================== Batch Operations ====================


async def batch_search(
        patterns: List[str],
        repo_path: str,
        file_pattern: Optional[str] = None
) -> List[RipgrepResponse]:
    """Search multiple patterns concurrently"""
    tasks = [
        ripgrep_search_async(pattern, repo_path, file_pattern)
        for pattern in patterns
    ]
    return await asyncio.gather(*tasks)


async def batch_read_files(
        repo_path: str,
        file_paths: List[str]
) -> List[Dict[str, Any]]:
    """Read multiple files concurrently"""
    tasks = [
        read_file_async(repo_path, fp)
        for fp in file_paths
    ]
    return await asyncio.gather(*tasks)


def _run_sync(coro: Any) -> Any:
    """Run an async coroutine safely from sync context"""
    try:
        asyncio.get_running_loop()
        # Running inside an existing loop: offload to a thread
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()
    except RuntimeError:
        # No running loop in this thread
        return asyncio.run(coro)


def ripgrep_search(pattern: str, repo_path: str, **kwargs: Any) -> RipgrepResponse:
    """Sync wrapper for backward compatibility"""
    return _run_sync(ripgrep_search_async(pattern, repo_path, **kwargs))


def list_files(repo_path: str, **kwargs: Any) -> Dict[str, Any]:
    """Sync wrapper for backward compatibility"""
    return _run_sync(list_files_async(repo_path, **kwargs))


def read_file(repo_path: str, file_path: str, **kwargs: Any) -> Dict[str, Any]:
    """Sync wrapper for backward compatibility"""
    return _run_sync(read_file_async(repo_path, file_path, **kwargs))
