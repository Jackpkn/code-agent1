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


# ==================== SECURITY HELPERS ====================


def validate_path(repo_path: str, file_path: str) -> tuple[bool, str, Optional[Path]]:
    """
    Validate that file_path is within repo_path (prevent directory traversal attacks).

    Returns:
        (is_valid, error_message, resolved_path)
    """
    try:
        repo_path_obj = Path(repo_path).resolve()
        file_path_obj = Path(file_path)

        # Normalize path separators (fixes Windows issues)
        file_path_normalized = str(file_path_obj).replace('\\', '/')

        # Construct full path
        full_path = (repo_path_obj / file_path_normalized).resolve()

        # Check if the resolved path is within repo
        try:
            full_path.relative_to(repo_path_obj)
        except ValueError:
            return False, f"Security Error: Path '{file_path}' is outside repository boundaries", None

        return True, "", full_path

    except Exception as e:
        return False, f"Invalid path: {str(e)}", None


def normalize_path(path: str) -> str:
    """Normalize path to use forward slashes (cross-platform compatibility)."""
    return str(Path(path).as_posix())


# ==================== WEB SEARCH ====================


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


# ==================== RIPGREP SEARCH ====================


async def ripgrep_search_async(
        pattern: str,
        repo_path: str,
        file_pattern: Optional[str] = None,
        context_lines: int = 3,
        case_sensitive: bool = False,
        max_results: int = 50
) -> RipgrepResponse:
    """
    Async ripgrep search with improved error handling.

    FIXES:
    - Better timeout handling
    - Improved error messages
    - Handles special characters in paths
    """

    cmd: List[str] = [
        "rg",
        pattern,
        repo_path,
        "--json",
        f"--context={context_lines}",
        f"--max-count={max_results}",
        "--max-filesize=5M",  # Increased from 1MB to 5MB
        "--threads=4",
        "--follow",  # Follow symlinks (FIX #9)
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

        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(),
            timeout=45  # Increased timeout from 30s to 45s
        )

        if process.returncode == 1:
            return {
                "status": "no_matches",
                "message": f"No results found for pattern: '{pattern}'. Try different search terms or check the file pattern."
            }

        if process.returncode != 0:
            stderr_text = stderr_bytes.decode("utf-8", errors="ignore")
            return {
                "status": "error",
                "message": f"Search failed: {stderr_text[:200]}"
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
                        "file": normalize_path(match_data["path"]["text"]),  # Normalize paths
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
            "message": "Search timed out after 45 seconds. Try narrowing your search with a file pattern (e.g., '*.py') or a more specific search term.",
        }
    except FileNotFoundError:
        return {
            "status": "error",
            "message": "Ripgrep (rg) is not installed or not in PATH. Please install ripgrep: https://github.com/BurntSushi/ripgrep#installation",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Search failed: {str(e)}",
        }


# ==================== LIST FILES ====================


async def list_files_async(
        repo_path: str,
        pattern: Optional[str] = None,
        limit: int = 100
) -> Dict[str, Any]:
    """
    Async file listing with improved error handling.

    FIXES:
    - Better empty directory handling
    - Normalized paths
    - Clearer error messages
    """
    try:
        cmd = ["rg", "--files", repo_path, "--threads=4", "--follow"]  # Follow symlinks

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
                    cmd, capture_output=True, text=True, timeout=15)  # Increased timeout
            )

        if result.returncode != 0 and result.returncode != 1:
            stderr = result.stderr.strip()
            if "No such file or directory" in stderr:
                return {
                    "status": "error",
                    "message": f"Repository path '{repo_path}' does not exist or is not accessible."
                }
            return {
                "status": "error",
                "message": f"Failed to list files: {stderr[:200]}"
            }

        files = result.stdout.strip().split('\n') if result.stdout else []
        files = [normalize_path(f) for f in files if f]  # Normalize and remove empty strings

        if not files:
            return {
                "status": "success",
                "total_files": 0,
                "files": [],
                "truncated": False,
                "message": "No files found matching the pattern." if pattern else "Repository is empty or all files are ignored."
            }

        return {
            "status": "success",
            "total_files": len(files),
            "files": files[:limit],
            "truncated": len(files) > limit,
        }

    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "message": "File listing timed out. Repository might be too large."
        }
    except FileNotFoundError:
        return {
            "status": "error",
            "message": "Ripgrep (rg) is not installed. Please install it first."
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to list files: {str(e)}"
        }


# ==================== READ FILE ====================


async def read_file_async(
        repo_path: str,
        file_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        use_mmap: bool = True
) -> Dict[str, Any]:
    """
    Async file reading with security validation and better error handling.

    FIXES:
    - Path traversal security validation
    - Better error messages for missing files
    - Handles race conditions (file deleted during operation)
    - Non-UTF8 encoding detection
    """

    # SECURITY: Validate path is within repo (FIX #1)
    is_valid, error_msg, full_path = validate_path(repo_path, file_path)
    if not is_valid:
        return {
            "status": "error",
            "message": error_msg
        }

    try:
        # Check if file exists (FIX #3 - Race condition handling)
        if not full_path.exists():
            return {
                "status": "error",
                "message": f"File '{file_path}' not found. It may have been deleted or moved."
            }

        # Check if it's actually a file (not a directory)
        if not full_path.is_file():
            return {
                "status": "error",
                "message": f"Path '{file_path}' is a directory, not a file."
            }

        # Check file size
        file_size = full_path.stat().st_size

        # Warn about very large files
        if file_size > 10_000_000:  # 10MB
            return {
                "status": "error",
                "message": f"File '{file_path}' is too large ({file_size / 1_000_000:.1f}MB). Please specify line ranges to read."
            }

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

    except PermissionError:
        return {
            "status": "error",
            "message": f"Permission denied when trying to read '{file_path}'"
        }
    except FileNotFoundError:
        # Race condition: file was deleted between existence check and read
        return {
            "status": "error",
            "message": f"File '{file_path}' was deleted during the operation."
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to read file '{file_path}': {str(e)}"
        }


def _read_file_sync(full_path: Path, start_line: Optional[int], end_line: Optional[int]) -> Dict[str, Any]:
    """
    Synchronous file reading with encoding detection.

    FIXES:
    - Tries multiple encodings (UTF-8, Latin-1, CP1252)
    - Reports encoding used
    """
    encodings_to_try = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']

    for encoding in encodings_to_try:
        try:
            with open(full_path, 'r', encoding=encoding) as f:
                lines = f.readlines()

            if start_line and end_line:
                lines = lines[start_line - 1:end_line]
            elif start_line:
                lines = lines[start_line - 1:]

            content = ''.join(lines)

            result = {
                "status": "success",
                "file": normalize_path(str(full_path)),
                "content": content,
                "total_lines": len(lines)
            }

            # Warn if non-UTF8 encoding was used
            if encoding != 'utf-8':
                result["warning"] = f"File was encoded in {encoding}, not UTF-8"

            return result

        except UnicodeDecodeError:
            continue

    # If all encodings fail, it's likely a binary file
    return {
        "status": "error",
        "message": f"File '{full_path.name}' appears to be a binary file and cannot be read as text."
    }


async def _read_file_mmap(full_path: Path, start_line: Optional[int], end_line: Optional[int]) -> Dict[str, Any]:
    """Memory-mapped file reading for large files"""
    loop = asyncio.get_event_loop()

    def read_mmap():
        try:
            with open(full_path, 'r+b') as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mmapped:
                    content = mmapped.read().decode('utf-8', errors='replace')  # Replace invalid chars
                    lines = content.split('\n')

                    if start_line and end_line:
                        lines = lines[start_line - 1:end_line]
                    elif start_line:
                        lines = lines[start_line - 1:]

                    return '\n'.join(lines)
        except Exception as e:
            raise Exception(f"Failed to memory-map file: {str(e)}")

    try:
        with ThreadPoolExecutor() as executor:
            content = await loop.run_in_executor(executor, read_mmap)

        return {
            "status": "success",
            "file": normalize_path(str(full_path)),
            "content": content,
            "total_lines": len(content.split('\n'))
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


# ==================== BATCH OPERATIONS ====================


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


# ==================== SYNC WRAPPERS ====================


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
