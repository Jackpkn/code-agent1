from typing import Optional
from google.genai import types
from google.adk.agents.llm_agent import LlmAgent

# Import tools from the same package
from .tools import (
    batch_read_files,
    batch_search,
    list_files_async,
    read_file_async,
    ripgrep_search_async,
)


def _format_search_result(result: dict) -> str:
    """Format search result for agent consumption."""
    if result["status"] != "success":
        return f"Search failed: {result.get('message', 'Unknown error')}"

    matches = result.get("matches", [])
    if not matches:
        return "No matches found."

    output = []
    for match in matches:
        file = match.get("file", "Unknown")
        line_num = match.get("line_number", "?")
        line = match.get("line", "").strip()
        output.append(f"File: {file}:{line_num}\n  {line}")

    return f"Found {len(matches)} matches:\n" + "\n".join(output)


def _format_file_list(result: dict) -> str:
    """Format file list for agent consumption."""
    if result["status"] != "success":
        return f"File listing failed: {result.get('message', 'Unknown error')}"

    files = result.get("files", [])
    truncated = result.get("truncated", False)

    file_list = "\n".join([f"  - {f}" for f in files])
    suffix = "\n  ... (truncated)" if truncated else ""

    return f"Found {len(files)} files:\n{file_list}{suffix}"


def _format_file_content(result: dict) -> str:
    """Format file content for agent consumption."""
    if result["status"] != "success":
        return f"File reading failed: {result.get('message', 'Unknown error')}"

    file_path = result.get("file", "Unknown")
    content = result.get("content", "")
    total_lines = result.get("total_lines", 0)

    return f"File: {file_path} ({total_lines} lines)\n```\n{content}\n```"


class CodebaseAgentSystem:
    """A GitHub Copilot-like agent system for codebase analysis and assistance."""

    def __init__(self, repo_path: str = "./", model: str = "gemini-2.0-flash"):
        self.repo_path = repo_path
        self.model = model
        self.agent = self._create_main_agent()

    def set_repo_path(self, repo_path: str):
        """Update the repository path for the agent."""
        self.repo_path = repo_path

    def _create_main_agent(self) -> LlmAgent:
        """Create the main coding assistant agent with all tools."""

        instruction = """
        You are CodePilot, an intelligent coding assistant that helps developers understand codebases.
        
        CRITICAL: When a user asks about a file, function, or code, you MUST use the available tools.
        DO NOT ask for clarification before using tools - use them first, then answer based on what you find.

        AVAILABLE TOOLS:
        1. list_files_wrapper(pattern, limit) - Find files matching a pattern
        2. read_file_wrapper(file_path, start_line, end_line) - Read file contents
        3. ripgrep_search_wrapper(pattern, file_pattern, context_lines, case_sensitive, max_results) - Search for code
        4. batch_search_wrapper(patterns, file_pattern) - Search multiple patterns
        5. batch_read_files_wrapper(file_paths) - Read multiple files

        WORKFLOW - ALWAYS FOLLOW THIS:
        
        Step 1: When user asks about a file (by name):
        → IMMEDIATELY use list_files_wrapper with pattern="*filename*"
        → Example: User asks "what does linlist do?" → list_files_wrapper(pattern="*linlist*")
        
        Step 2: Once you find the file path:
        → IMMEDIATELY use read_file_wrapper to read it
        → Example: read_file_wrapper(file_path="src/v1/linkedlist/linklist.ts")
        
        Step 3: Analyze the code and answer the question
        → Explain what the code does, what it returns, how it works, etc.

        EXAMPLES:

        User: "what is return in linlist file"
        YOUR ACTIONS:
        1. list_files_wrapper(pattern="*linlist*") → Find the file
        2. read_file_wrapper(file_path="<found_path>") → Read the file
        3. Analyze the return statements in the code
        4. Answer: "The linklist file returns..."

        User: "what does fsModule do"
        YOUR ACTIONS:
        1. list_files_wrapper(pattern="*fsModule*") → Find the file
        2. read_file_wrapper(file_path="<found_path>") → Read it
        3. Answer based on the code

        User: "find all classes"
        YOUR ACTIONS:
        1. ripgrep_search_wrapper(pattern="class ") → Search for class definitions
        2. Summarize findings

        User: "show me the project structure"
        YOUR ACTIONS:
        1. list_files_wrapper() → List all files
        2. Describe the structure

        RULES:
        - ALWAYS use tools before answering questions about code
        - NEVER ask for clarification about which file when you can search for it
        - Use wildcards in patterns: "*filename*" to find files with partial names
        - File paths should be relative to repo root (e.g., "src/index.ts" not "./src/index.ts")
        - After reading code, provide clear explanations with relevant code snippets
        """

        return LlmAgent(
            model=self.model,
            name="code_pilot_agent",
            description="Intelligent coding assistant for codebase analysis and navigation",
            instruction=instruction,
            tools=[
                self.ripgrep_search_wrapper,
                self.list_files_wrapper,
                self.read_file_wrapper,
                self.batch_search_wrapper,
                self.batch_read_files_wrapper,
            ],
            generate_content_config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=2000,
            ),
        )

    # Tool wrappers to make async functions compatible with ADK
    async def ripgrep_search_wrapper(
        self,
        pattern: str,
        file_pattern: Optional[str] = None,
        context_lines: Optional[int] = None,
        case_sensitive: Optional[bool] = None,
        max_results: Optional[int] = None,
    ) -> str:
        """Search for code patterns using regex.

        Args:
            pattern: The regex pattern to search for
            file_pattern: Optional glob pattern to filter files (e.g., "*.py")
            context_lines: Number of context lines to show around matches
            case_sensitive: Whether the search should be case-sensitive
            max_results: Maximum number of results to return
        """
        result = await ripgrep_search_async(
            pattern,
            self.repo_path,
            file_pattern,
            context_lines or 3,
            case_sensitive or False,
            max_results or 50
        )
        return _format_search_result(result)

    async def list_files_wrapper(
        self,
        pattern: Optional[str] = None,
        limit: Optional[int] = None
    ) -> str:
        """List files in the repository.

        Args:
            pattern: Optional glob pattern to filter files (e.g., "*.ts", "src/**")
            limit: Maximum number of files to return
        """
        result = await list_files_async(self.repo_path, pattern, limit or 100)
        return _format_file_list(result)

    async def read_file_wrapper(
        self,
        file_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None
    ) -> str:
        """Read the contents of a specific file.

        Args:
            file_path: Path to the file relative to repository root
            start_line: Optional starting line number (1-indexed)
            end_line: Optional ending line number (1-indexed)
        """
        result = await read_file_async(self.repo_path, file_path, start_line, end_line)
        return _format_file_content(result)

    async def batch_search_wrapper(
        self,
        patterns: list[str],
        file_pattern: Optional[str] = None
    ) -> str:
        """Search multiple patterns at once.

        Args:
            patterns: List of regex patterns to search for
            file_pattern: Optional glob pattern to filter files
        """
        results = await batch_search(patterns, self.repo_path, file_pattern)
        return "\n\n".join([_format_search_result(r) for r in results])

    async def batch_read_files_wrapper(self, file_paths: list[str]) -> str:
        """Read multiple files at once.

        Args:
            file_paths: List of file paths relative to repository root
        """
        results = await batch_read_files(self.repo_path, file_paths)
        return "\n\n".join([_format_file_content(r) for r in results])


# For CLI usage (optional), create a default instance
# The server will create new instances with specific repo paths
_default_system = CodebaseAgentSystem(repo_path="./")
root_agent = _default_system.agent
