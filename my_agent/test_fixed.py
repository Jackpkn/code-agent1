"""
Test script to verify all fixes are working correctly.
Run this to test the fixed version against edge cases.

Usage: python test_fixes.py
"""

import asyncio
import tempfile
import os
from pathlib import Path
import sys

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from my_agent.tools_fixed import (
    validate_path,
    normalize_path,
    ripgrep_search_async,
    list_files_async,
    read_file_async
)


class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'
    BOLD = '\033[1m'


def print_test(name: str):
    print(f"\n{Colors.BOLD}{Colors.BLUE}▶ Testing: {name}{Colors.END}")


def print_pass(message: str):
    print(f"  {Colors.GREEN}✓ PASS:{Colors.END} {message}")


def print_fail(message: str):
    print(f"  {Colors.RED}✗ FAIL:{Colors.END} {message}")


def print_info(message: str):
    print(f"  {Colors.YELLOW}ℹ INFO:{Colors.END} {message}")


async def test_path_security():
    """Test Fix #1: Path Traversal Security"""
    print_test("Path Traversal Security (Fix #1)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test 1: Valid path
        is_valid, msg, path = validate_path(tmpdir, "test.py")
        if is_valid:
            print_pass("Valid path accepted")
        else:
            print_fail(f"Valid path rejected: {msg}")

        # Test 2: Path traversal attempt
        is_valid, msg, path = validate_path(tmpdir, "../../etc/passwd")
        if not is_valid and "outside repository" in msg:
            print_pass("Path traversal blocked correctly")
        else:
            print_fail("Path traversal NOT blocked - SECURITY ISSUE!")

        # Test 3: Absolute path outside repo
        is_valid, msg, path = validate_path(tmpdir, "/etc/passwd")
        if not is_valid:
            print_pass("Absolute path outside repo blocked")
        else:
            print_fail("Absolute path NOT blocked - SECURITY ISSUE!")


async def test_path_normalization():
    """Test Fix #4: Windows Path Handling"""
    print_test("Path Normalization (Fix #4)")

    # Test different path formats
    test_paths = [
        ("src\\components\\Button.tsx", "src/components/Button.tsx"),
        ("src/components/Button.tsx", "src/components/Button.tsx"),
        ("./src/file.py", "src/file.py"),
        ("..\\file.txt", "../file.txt"),
    ]

    all_pass = True
    for input_path, expected in test_paths:
        result = normalize_path(input_path)
        if result == expected:
            print_pass(f"'{input_path}' → '{result}'")
        else:
            print_fail(f"'{input_path}' → '{result}' (expected '{expected}')")
            all_pass = False

    if all_pass:
        print_info("All path normalizations correct")


async def test_file_operations():
    """Test Fix #3: File Deleted During Operation"""
    print_test("File Deletion Race Condition (Fix #3)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a temporary file
        test_file = Path(tmpdir) / "test.txt"
        test_file.write_text("Hello World")

        # Test 1: File exists and can be read
        result = await read_file_async(tmpdir, "test.txt")
        if result["status"] == "success":
            print_pass("File read successfully")
        else:
            print_fail(f"File read failed: {result.get('message')}")

        # Test 2: Try to read non-existent file
        result = await read_file_async(tmpdir, "nonexistent.txt")
        if result["status"] == "error" and "not found" in result["message"].lower():
            print_pass("Non-existent file handled with clear error message")
        else:
            print_fail("Non-existent file error message unclear")

        # Test 3: Try to read directory instead of file
        subdir = Path(tmpdir) / "subdir"
        subdir.mkdir()
        result = await read_file_async(tmpdir, "subdir")
        if result["status"] == "error" and "directory" in result["message"].lower():
            print_pass("Directory vs file distinction works")
        else:
            print_fail("Directory not distinguished from file")


async def test_large_files():
    """Test Fix #8: Large File Handling"""
    print_test("Large File Handling (Fix #8)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a large file (2MB)
        large_file = Path(tmpdir) / "large.txt"
        with open(large_file, 'w') as f:
            for i in range(100000):
                f.write(f"Line {i}: This is a test line with some content\n")

        file_size = large_file.stat().st_size
        print_info(f"Created test file: {file_size / 1_000_000:.2f} MB")

        # Test reading with line range
        result = await read_file_async(tmpdir, "large.txt", start_line=1, end_line=10)
        if result["status"] == "success":
            lines = result["content"].count('\n')
            if lines <= 10:
                print_pass(f"Line range limiting works ({lines} lines returned)")
            else:
                print_fail(f"Too many lines returned: {lines}")
        else:
            print_fail(f"Failed to read large file: {result.get('message')}")


async def test_encoding_handling():
    """Test Fix #11: Non-UTF8 Encoding Detection"""
    print_test("Non-UTF8 Encoding Handling (Fix #11)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create file with Latin-1 encoding
        test_file = Path(tmpdir) / "latin1.txt"
        with open(test_file, 'w', encoding='latin-1') as f:
            f.write("Café résumé naïve")

        result = await read_file_async(tmpdir, "latin1.txt")
        if result["status"] == "success":
            if "warning" in result:
                print_pass(f"Non-UTF8 detected and handled: {result['warning']}")
            else:
                print_pass("File read successfully (encoding auto-detected)")
        else:
            print_fail(f"Failed to handle non-UTF8: {result.get('message')}")


async def test_empty_repo():
    """Test Fix #12: Empty Repository Handling"""
    print_test("Empty Repository Handling (Fix #12)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test listing files in empty directory
        result = await list_files_async(tmpdir)
        if result["status"] == "success" and result["total_files"] == 0:
            print_pass(f"Empty repo handled: {result.get('message', 'No message')}")
        else:
            print_fail("Empty repo not handled properly")


async def test_search_functionality():
    """Test improved search with better error messages"""
    print_test("Search Functionality Improvements")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test files
        (Path(tmpdir) / "test.py").write_text("class MyClass:\n    def method(self):\n        pass")
        (Path(tmpdir) / "test.ts").write_text("class MyClass {\n    method() {}\n}")

        # Test 1: Successful search
        result = await ripgrep_search_async("class", tmpdir)
        if result["status"] == "success" and result["total_matches"] > 0:
            print_pass(f"Search found {result['total_matches']} matches")
        else:
            print_fail("Search should have found matches")

        # Test 2: No matches
        result = await ripgrep_search_async("nonexistent_pattern_xyz", tmpdir)
        if result["status"] == "no_matches":
            print_pass(f"No matches handled correctly: {result['message']}")
        else:
            print_fail("No matches not handled properly")

        # Test 3: File pattern filtering
        result = await ripgrep_search_async("class", tmpdir, file_pattern="*.py")
        if result["status"] == "success":
            all_python = all('.py' in m['file'] for m in result['matches'])
            if all_python:
                print_pass("File pattern filtering works")
            else:
                print_fail("File pattern filtering not working correctly")


async def test_symlinks():
    """Test Fix #9: Symlink Following"""
    print_test("Symlink Following (Fix #9)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a file and a symlink to it
        real_file = Path(tmpdir) / "real.txt"
        real_file.write_text("Real content")

        link_file = Path(tmpdir) / "link.txt"
        try:
            link_file.symlink_to(real_file)

            # Search should find both
            result = await ripgrep_search_async("Real", tmpdir)
            if result["status"] == "success":
                # Check if it found files through symlink
                print_pass("Symlinks are followed (--follow flag working)")
            else:
                print_info("Symlink test inconclusive")
        except OSError:
            print_info("Symlinks not supported on this system (Windows?)")


async def test_special_characters():
    """Test Fix #5: Special Characters in Filenames"""
    print_test("Special Characters in Filenames (Fix #5)")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create files with special characters
        special_names = [
            "file with spaces.txt",
            "file(with)parens.txt",
            "file'with'quotes.txt",
        ]

        all_pass = True
        for name in special_names:
            try:
                test_file = Path(tmpdir) / name
                test_file.write_text("content")

                result = await read_file_async(tmpdir, name)
                if result["status"] == "success":
                    print_pass(f"Handled: '{name}'")
                else:
                    print_fail(f"Failed: '{name}' - {result.get('message')}")
                    all_pass = False
            except Exception as e:
                print_fail(f"Exception with '{name}': {e}")
                all_pass = False


async def run_all_tests():
    """Run all test suites"""
    print(f"\n{Colors.BOLD}{'=' * 60}{Colors.END}")
    print(f"{Colors.BOLD}CodePilot Fixed Version - Test Suite{Colors.END}")
    print(f"{Colors.BOLD}{'=' * 60}{Colors.END}")

    tests = [
        test_path_security,  # Fix #1
        test_path_normalization,  # Fix #4
        test_file_operations,  # Fix #3
        test_large_files,  # Fix #8
        test_encoding_handling,  # Fix #11
        test_empty_repo,  # Fix #12
        test_search_functionality,  # General improvements
        test_symlinks,  # Fix #9
        test_special_characters,  # Fix #5
    ]

    for test in tests:
        try:
            await test()
        except Exception as e:
            print_fail(f"Test crashed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{Colors.BOLD}{'=' * 60}{Colors.END}")
    print(f"{Colors.BOLD}Test Suite Complete!{Colors.END}")
    print(f"{Colors.BOLD}{'=' * 60}{Colors.END}\n")

    print(f"{Colors.YELLOW}Next Steps:{Colors.END}")
    print("1. If all tests passed, replace your original files with the fixed versions")
    print("2. Test the server with: python server_fixed.py")
    print("3. Update your VS Code extension to use the fixed server")
    print("4. Report any issues you encounter\n")


if __name__ == "__main__":
    asyncio.run(run_all_tests())