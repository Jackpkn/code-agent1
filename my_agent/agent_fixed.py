from typing import Optional
from google.genai import types
from google.adk.agents.llm_agent import LlmAgent

# Import tools from the fixed tools module
from .tools_fixed import (
    batch_read_files,
    batch_search,
    list_files_async,
    read_file_async,
    ripgrep_search_async,
)


def _format_search_result(result: dict) -> str:
    """Format search result for agent consumption."""
    if result["status"] == "error":
        return f"❌ Search Error: {result.get('message', 'Unknown error')}"

    if result["status"] == "no_matches":
        return f"ℹ️  {result.get('message', 'No matches found')}"

    matches = result.get("matches", [])
    if not matches:
        return "No matches found."

    output = []
    for match in matches:
        file = match.get("file", "Unknown")
        line_num = match.get("line_number", "?")
        line = match.get("line", "").strip()
        output.append(f"📄 {file}:{line_num}\n  {line}")

    truncated_note = "\n⚠️  Results truncated. Use more specific search terms." if result.get("truncated") else ""

    return f"Found {len(matches)} matches:\n" + "\n".join(output) + truncated_note


def _format_file_list(result: dict) -> str:
    """Format file list for agent consumption with better handling of multiple matches."""
    if result["status"] == "error":
        return f"❌ Error: {result.get('message', 'Unknown error')}"

    files = result.get("files", [])
    total = result.get("total_files", 0)
    truncated = result.get("truncated", False)

    if total == 0:
        return result.get("message", "No files found.")

    # Group files by directory for better readability
    file_list = "\n".join([f"  📄 {f}" for f in files])

    suffix = ""
    if truncated:
        suffix = f"\n⚠️  Showing {len(files)} of {total} files. Use a more specific pattern to narrow results."

    # Add helpful hint if many files match
    hint = ""
    if total > 5:
        hint = "\n💡 Tip: Multiple files found. Please specify which one you want to read."

    return f"Found {total} files:{hint}\n{file_list}{suffix}"


def _format_file_content(result: dict) -> str:
    """Format file content for agent consumption."""
    if result["status"] == "error":
        return f"❌ Error: {result.get('message', 'Unknown error')}"

    file_path = result.get("file", "Unknown")
    content = result.get("content", "")
    total_lines = result.get("total_lines", 0)

    warning = ""
    if "warning" in result:
        warning = f"\n⚠️  {result['warning']}"

    return f"📄 File: {file_path} ({total_lines} lines){warning}\n```\n{content}\n```"


class CodebaseAgentSystem:
    """
    A GitHub Copilot-like agent system for codebase analysis and assistance.

    IMPROVEMENTS:
    - Better error handling and user feedback
    - Handles multiple file matches gracefully
    - Security validations built-in
    - Cross-platform path handling
    """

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

        CRITICAL WORKFLOW - ALWAYS FOLLOW:

        When a user asks about a file, function, or code:

        STEP 1: SEARCH FOR FILES
        → Use list_files_wrapper(pattern="*filename*") to find matching files
        → Example: User asks "what does linlist do?" → list_files_wrapper(pattern="*linlist*")

        STEP 2: HANDLE MULTIPLE MATCHES
        → If MULTIPLE files match (e.g., linklist.ts, linklist.test.ts, linklist.d.ts):
          - List all matches clearly
          - Ask user which specific file they want
          - DO NOT randomly pick one
        → If ONLY ONE file matches:
          - Proceed to read it immediately

        STEP 3: READ THE FILE
        → Use read_file_wrapper(file_path="exact/path/to/file")
        → Always use the EXACT path returned from list_files

        STEP 4: ANALYZE AND RESPOND
        → Explain the code clearly
        → Include relevant code snippets
        → Answer the user's specific question

        EXAMPLES:

        ✅ GOOD - User: "what does linlist return?"
        1. list_files_wrapper(pattern="*linlist*")
           → Found: src/linklist.ts, tests/linklist.test.ts
        2. Say: "I found 2 files:
           - src/linklist.ts (main implementation)
           - tests/linklist.test.ts (tests)
           Which one would you like me to check?"
        3. [User responds: "the main one"]
        4. read_file_wrapper(file_path="src/linklist.ts")
        5. Analyze and answer

        ✅ GOOD - User: "explain fsModule"
        1. list_files_wrapper(pattern="*fsModule*")
           → Found: src/fsModule.ts (only one match)
        2. read_file_wrapper(file_path="src/fsModule.ts")
        3. Answer: "The fsModule.ts file handles file system operations..."

        ❌ BAD - Asking for clarification before searching:
        User: "what does config.ts do?"
        Agent: "Which config file do you mean?"
        → WRONG! Search first, THEN ask if there are multiple matches.

        SEARCH PATTERNS:
        - Use wildcards: "*filename*" to find files containing "filename"
        - For specific extensions: "*.ts" or "*.py"
        - For specific directories: "src/**/*.ts"

        ERROR HANDLING:
        - If tools return errors, explain them clearly to the user
        - If file not found: suggest similar filenames
        - If search times out: suggest narrowing the search
        - If path security error: explain the file is outside the repo

        LANGUAGE-SPECIFIC SEARCHES:
        When searching for code constructs, use language-appropriate patterns:
        - Python classes: "class " or "class\s+\w+"
        - JavaScript/TypeScript: "class |interface |type "
        - Functions: "def |function |async function|const.*=.*=>"
        - Always tell user which language pattern you're using

        MULTI-FILE ANALYSIS:
        - Use batch_read_files_wrapper for reading multiple related files
        - Use batch_search_wrapper for searching multiple patterns at once

        PATH HANDLING:
        - Always use paths exactly as returned by tools
        - Paths are normalized (forward slashes work on all platforms)
        - Never modify or guess file paths

        REMEMBER:
        1. SEARCH FIRST (don't ask for clarification prematurely)
        2. LIST ALL MATCHES (don't pick randomly)
        3. USE EXACT PATHS (from tool results)
        4. PROVIDE CLEAR EXPLANATIONS (with code snippets)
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
            pattern: The regex pattern to search for (e.g., "class ", "def ", "function")
            file_pattern: Optional glob pattern to filter files (e.g., "*.py", "src/**/*.ts")
            context_lines: Number of context lines to show around matches (default: 3)
            case_sensitive: Whether the search should be case-sensitive (default: False)
            max_results: Maximum number of results to return (default: 50)

        Examples:
            - Search for all classes: pattern="class "
            - Search in Python files only: pattern="def ", file_pattern="*.py"
            - Case-sensitive search: pattern="MyClass", case_sensitive=True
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
            pattern: Optional glob pattern to filter files
                    Examples: "*.ts", "*.py", "*config*", "src/**/*.js"
            limit: Maximum number of files to return (default: 100)

        Usage:
            - Find all TypeScript files: pattern="*.ts"
            - Find files with "config" in name: pattern="*config*"
            - Find files in src directory: pattern="src/**"
            - List all files: (no pattern)

        Returns:
            Formatted list of files with helpful tips for narrowing results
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
                      IMPORTANT: Use EXACT path from list_files results
            start_line: Optional starting line number (1-indexed)
            end_line: Optional ending line number (1-indexed)

        Examples:
            - Read entire file: file_path="src/index.ts"
            - Read specific lines: file_path="src/utils.py", start_line=10, end_line=50

        Security: This tool validates paths to prevent reading files outside the repository.
        """
        result = await read_file_async(self.repo_path, file_path, start_line, end_line)
        return _format_file_content(result)

    async def batch_search_wrapper(
            self,
            patterns: list[str],
            file_pattern: Optional[str] = None
    ) -> str:
        """Search multiple patterns at once (faster than individual searches).

        Args:
            patterns: List of regex patterns to search for
            file_pattern: Optional glob pattern to filter files

        Examples:
            - Find all class and function definitions:
              patterns=["class ", "def ", "function "]
            - Search for multiple specific terms:
              patterns=["TODO", "FIXME", "HACK"]

        Use this when you need to search for multiple things simultaneously.
        """
        results = await batch_search(patterns, self.repo_path, file_pattern)
        return "\n\n".join([_format_search_result(r) for r in results])

    async def batch_read_files_wrapper(self, file_paths: list[str]) -> str:
        """Read multiple files at once (faster than individual reads).

        Args:
            file_paths: List of file paths relative to repository root
                       IMPORTANT: Use EXACT paths from list_files results

        Examples:
            - Read related files:
              file_paths=["src/index.ts", "src/types.ts", "src/utils.ts"]
            - Read all test files:
              (First use list_files with pattern="*test*", then pass those paths)

        Use this when analyzing multiple related files together.
        """
        results = await batch_read_files(self.repo_path, file_paths)
        return "\n\n".join([_format_file_content(r) for r in results])


# For CLI usage (optional), create a default instance
# The server will create new instances with specific repo paths
_default_system = CodebaseAgentSystem(repo_path="./")
root_agent = _default_system.agent
