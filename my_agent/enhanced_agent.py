import json
import os
import subprocess
import ast
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional, Tuple, TypedDict
from enum import Enum
from dataclasses import dataclass, asdict
import asyncio
import aiohttp
from dotenv import load_dotenv

load_dotenv()
SERVER_API_KEY = os.getenv('SERVER_API_KEY')

# ==================== FILE TYPE & FRAMEWORK DETECTION ====================

@dataclass
class FileContext:
    """Rich context about a file"""
    path: str
    language: str
    file_type: str  # "component", "utility", "test", "config", "generated", "handler", etc.
    size: int
    has_exports: bool
    has_imports: bool
    estimated_functions: int
    estimated_classes: int
    framework_hints: List[str]  # ["react", "fastapi", "jest", etc.]
    confidence: float  # 0.0-1.0


class LanguageDetector:
    """Detect programming language and framework hints"""
    
    LANGUAGE_MAP = {
        '.ts': 'typescript', '.tsx': 'typescript',
        '.js': 'javascript', '.jsx': 'javascript',
        '.py': 'python', '.pyx': 'python',
        '.java': 'java', '.kt': 'kotlin',
        '.go': 'golang', '.rs': 'rust',
        '.cpp': 'cpp', '.c': 'c', '.h': 'cpp',
        '.cs': 'csharp', '.rb': 'ruby',
    }
    
    FRAMEWORK_PATTERNS = {
        'react': [r'from\s+["\']react["\']', r'import.*React', r'useState|useEffect|useContext'],
        'vue': [r'from\s+["\']vue["\']', r'import.*Vue', r'<template>|<script>|defineComponent'],
        'angular': [r'@angular|@Component|@Injectable|@NgModule'],
        'fastapi': [r'from\s+fastapi|@app\.(get|post|put|delete)', r'FastAPI\(\)'],
        'flask': [r'from\s+flask|@app\.(route|get|post)', r'Flask\(__name__\)'],
        'express': [r'express\(\)|app\.(get|post|put|delete)', r'require.*express'],
        'django': [r'from\s+django|models\.Model|@login_required'],
        'jest': [r'describe\(|test\(|it\(', r'expect\('],
        'pytest': [r'def\s+test_|@pytest|assert\s+'],
        'sqlalchemy': [r'Column|Integer|String|ForeignKey|declarative_base'],
    }
    
    FILE_TYPE_PATTERNS = {
        'test': [r'\.test\.|\.spec\.|__tests__|tests?/|test_', r'Test$|Tests$'],
        'config': [r'config|settings|\.config\.|environment', r'^\.env|webpack|babel|tsconfig|jest|eslint'],
        'component': [r'Component$|\.component\.ts|components/', r'<template>|React\.FC|function.*\(\).*JSX'],
        'utility': [r'utils?/|helpers?/|lib/|services?/', r'export\s+(const\s+)?\w+\s*=\s*(function|\(|async)'],
        'hook': [r'hooks?/|use[A-Z]', r'const\s+use[A-Z]\w*\s*='],
        'handler': [r'handlers?/|\.handler\.|middleware', r'(async\s+)?function.*req.*res|@RequestMapping|@GetMapping'],
        'model': [r'models?/|entities?/|schemas?/', r'class.*Model|interface.*Schema|dataclass'],
        'generated': [r'\.generated\.|\.pb\.|\.proto\.ts|codegen|stub', r'AUTO-GENERATED|DO NOT EDIT|This file is automatically'],
    }

    @classmethod
    def detect(cls, file_path: str, content: Optional[str] = None) -> FileContext:
        """Detect language, file type, and framework hints"""
        path_obj = Path(file_path)
        ext = path_obj.suffix.lower()
        
        language = cls.LANGUAGE_MAP.get(ext, 'unknown')
        file_size = path_obj.stat().st_size if path_obj.exists() else 0
        
        # Read content if not provided
        if content is None and path_obj.exists() and file_size < 100_000:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read(10000)  # First 10KB
            except:
                content = ""
        
        content = content or ""
        
        # Detect file type
        file_type = cls._detect_file_type(file_path, content)
        
        # Detect frameworks
        frameworks = cls._detect_frameworks(content, language)
        
        # Count functions/classes
        func_count, class_count = cls._count_definitions(content, language)
        
        # Check for exports/imports
        has_exports = bool(re.search(r'(export\s+|module\.exports)', content))
        has_imports = bool(re.search(r'(import\s+|require\()', content))
        
        confidence = 0.9 if content else 0.6
        
        return FileContext(
            path=file_path,
            language=language,
            file_type=file_type,
            size=file_size,
            has_exports=has_exports,
            has_imports=has_imports,
            estimated_functions=func_count,
            estimated_classes=class_count,
            framework_hints=frameworks,
            confidence=confidence
        )
    
    @classmethod
    def _detect_file_type(cls, file_path: str, content: str) -> str:
        """Detect what type of file this is"""
        path_str = file_path.lower()
        
        for file_type, patterns in cls.FILE_TYPE_PATTERNS.items():
            # Check path patterns
            for pattern in patterns:
                if re.search(pattern, path_str):
                    return file_type
            # Check content patterns
            for pattern in patterns:
                if re.search(pattern, content):
                    return file_type
        
        return "unknown"
    
    @classmethod
    def _detect_frameworks(cls, content: str, language: str) -> List[str]:
        """Detect frameworks used"""
        frameworks = []
        for framework, patterns in cls.FRAMEWORK_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, content, re.IGNORECASE):
                    frameworks.append(framework)
                    break
        return frameworks
    
    @classmethod
    def _count_definitions(cls, content: str, language: str) -> Tuple[int, int]:
        """Count functions and classes in content"""
        func_count, class_count = 0, 0
        
        try:
            if language in ['python']:
                tree = ast.parse(content)
                func_count = len([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)])
                class_count = len([n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)])
            elif language in ['javascript', 'typescript']:
                func_count = len(re.findall(r'(function|const|async)\s+\w+\s*[=\(]', content))
                class_count = len(re.findall(r'class\s+\w+', content))
            elif language in ['java', 'kotlin']:
                class_count = len(re.findall(r'(class|interface)\s+\w+', content))
                func_count = len(re.findall(r'(public|private|protected)?\s+\w+\s+\w+\s*\(', content))
        except:
            pass
        
        return func_count, class_count

# ==================== SMART FILE DISAMBIGUATION ====================

@dataclass
class SearchSuggestion:
    """Suggestion to clarify ambiguous searches"""
    query: str
    file_matches: List[FileContext]
    suggestion_type: str  # "multiple_matches", "truncated", "ambiguous_pattern"
    recommended_patterns: List[str]
    next_step: str

class DisambiguationEngine:
    """Handle ambiguous file matches and searches"""
    
    @staticmethod
    def analyze_matches(matches: List[FileContext], user_query: str) -> SearchSuggestion:
        """Analyze multiple matches and suggest clarification"""
        
        if len(matches) == 0:
            return SearchSuggestion(
                query=user_query,
                file_matches=[],
                suggestion_type="no_matches",
                recommended_patterns=[
                    f"*{user_query.lower()}*",
                    f"**/{user_query.lower()}/**",
                ],
                next_step="Try broader patterns or check spelling"
            )
        
        if len(matches) == 1:
            return SearchSuggestion(
                query=user_query,
                file_matches=matches,
                suggestion_type="single_match",
                recommended_patterns=[],
                next_step=f"Found: {matches[0].path}"
            )
        
        # Multiple matches - group by file type
        suggestion_type = "multiple_matches" if len(matches) <= 10 else "truncated"
        
        # Group by context
        by_type = {}
        by_framework = {}
        
        for match in matches:
            # Group by file type
            if match.file_type not in by_type:
                by_type[match.file_type] = []
            by_type[match.file_type].append(match)
            
            # Group by framework
            for fw in match.framework_hints:
                if fw not in by_framework:
                    by_framework[fw] = []
                by_framework[fw].append(match)
        
        # Generate recommendations
        recommendations = []
        
        # If clear dominant file type
        if len(by_type) == 1:
            ftype = list(by_type.keys())[0]
            recommendations.append(f'Narrow by type: pattern="*{ftype}*"')
        elif len(by_type) > 1:
            for ftype in by_type:
                recommendations.append(f'Type: {ftype} ({len(by_type[ftype])} files)')
        
        # If frameworks present
        if by_framework:
            for fw in list(by_framework.keys())[:2]:
                recommendations.append(f'Framework: {fw} ({len(by_framework[fw])} files)')
        
        # Suggest narrowing by directory
        unique_dirs = set(Path(m.path).parent.name for m in matches[:5])
        if len(unique_dirs) > 1:
            recommendations.append(f'Specify directory: src/components/ or src/utils/')
        
        return SearchSuggestion(
            query=user_query,
            file_matches=matches[:10],  # Show top 10
            suggestion_type=suggestion_type,
            recommended_patterns=recommendations,
            next_step=f"Found {len(matches)} matches. Choose more specific pattern:" if len(matches) > 10 else "Multiple matches found, choose:"
        )
    
    @staticmethod
    def rank_matches(matches: List[FileContext], user_context: Dict[str, Any]) -> List[FileContext]:
        """Rank matches by relevance"""
        scored = []
        
        for match in matches:
            score = 0
            
            # Exact path match scores highest
            if 'last_viewed_path' in user_context:
                if user_context['last_viewed_path'] in match.path:
                    score += 100
            
            # Same directory as current context
            if 'current_dir' in user_context:
                if user_context['current_dir'] in match.path:
                    score += 50
            
            # Same framework context
            if 'frameworks' in user_context:
                for fw in user_context['frameworks']:
                    if fw in match.framework_hints:
                        score += 30
            
            # Smaller files are usually more relevant (not auto-generated)
            if match.size < 10_000:
                score += 20
            
            # Penalize generated files
            if match.file_type == 'generated':
                score -= 100
            
            scored.append((match, score))
        
        return [m for m, _ in sorted(scored, key=lambda x: x[1], reverse=True)]

# ==================== SEMANTIC CODE ANALYSIS ====================

class SemanticAnalyzer:
    """Analyze code structure without full language parser"""
    
    @staticmethod
    def extract_exports(content: str, language: str) -> List[Dict[str, Any]]:
        """Extract what a file exports"""
        exports = []
        
        if language in ['python']:
            # Find function and class definitions
            for match in re.finditer(r'^(def|class)\s+(\w+)', content, re.MULTILINE):
                kind = 'function' if match.group(1) == 'def' else 'class'
                name = match.group(2)
                exports.append({
                    'type': kind,
                    'name': name,
                    'line': content[:match.start()].count('\n') + 1
                })
        
        elif language in ['javascript', 'typescript']:
            # export const/function/class
            for match in re.finditer(
                r'export\s+(const|function|class|async\s+function)\s+(\w+)',
                content
            ):
                kind = match.group(1).replace('async ', '')
                name = match.group(2)
                exports.append({
                    'type': kind,
                    'name': name,
                    'line': content[:match.start()].count('\n') + 1
                })
            
            # export default
            if re.search(r'export\s+default', content):
                exports.append({
                    'type': 'default',
                    'name': 'default export',
                    'line': 0
                })
        
        return exports
    
    @staticmethod
    def extract_imports(content: str, language: str) -> List[Dict[str, Any]]:
        """Extract what a file imports"""
        imports = []
        
        if language in ['python']:
            for match in re.finditer(r'^(?:from|import)\s+([\w\.]+)', content, re.MULTILINE):
                imports.append({
                    'module': match.group(1),
                    'line': content[:match.start()].count('\n') + 1
                })
        
        elif language in ['javascript', 'typescript']:
            for match in re.finditer(
                r'(?:import|require)\s*[({]?[\s\w,*]+[)}]?\s*from\s+["\']([^"\']+)["\']',
                content
            ):
                imports.append({
                    'module': match.group(1),
                    'line': content[:match.start()].count('\n') + 1
                })
        
        return imports
    
    @staticmethod
    def find_cross_file_patterns(
        file_path: str,
        content: str,
        language: str,
        repo_files: List[str]
    ) -> Dict[str, Any]:
        """Find references to other files in the repo"""
        
        imports = SemanticAnalyzer.extract_imports(content, language)
        references = {
            'internal_imports': [],
            'external_imports': [],
            'possible_related_files': []
        }
        
        for imp in imports:
            module = imp['module']
            
            # Check if it's internal
            is_internal = False
            for repo_file in repo_files:
                # Match patterns like "@/components/Button" or "./utils/helper"
                if module.replace('@', 'src').replace('/', os.sep) in repo_file or \
                   module.replace('./', '') in repo_file or \
                   module.replace('../', '') in repo_file:
                    references['internal_imports'].append({
                        'module': module,
                        'file': repo_file,
                        'line': imp['line']
                    })
                    is_internal = True
                    break
            
            if not is_internal:
                references['external_imports'].append({
                    'module': module,
                    'line': imp['line']
                })
        
        return references

# ==================== ENHANCED RIPGREP WITH RESULT HANDLING ====================

class SmartSearchEngine:
    """Enhanced search with truncation handling and pagination"""
    
    MAX_RESULTS_PER_PAGE = 15
    TRUNCATION_THRESHOLD = 10
    
    @staticmethod
    async def smart_search(
        pattern: str,
        repo_path: str,
        file_pattern: Optional[str] = None,
        case_sensitive: bool = False,
        max_results: int = 100,
        user_context: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Perform search with smart pagination and disambiguation
        """
        # First, check if pattern is too broad
        if _is_too_broad_pattern(pattern):
            return {
                'status': 'warning',
                'message': 'Pattern too broad - may have many results',
                'suggestion': 'Try more specific pattern like "async def get_user" instead of "def"',
                'original_pattern': pattern
            }
        
        # Run ripgrep with higher limit to detect truncation
        cmd = [
            "rg",
            pattern,
            repo_path,
            "--json",
            "--context=3",
            f"--max-count={max_results * 2}",  # Request more to detect truncation
            "--max-filesize=1M",
            "--threads=4",
        ]
        
        for ignore in IGNORE_PATTERNS:
            cmd.extend(["--glob", f"!{ignore}"])
        
        if not case_sensitive:
            cmd.append("--ignore-case")
        
        if file_pattern:
            cmd.extend(["--glob", file_pattern])
        
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout_bytes, _ = await asyncio.wait_for(process.communicate(), timeout=30)
            
            if process.returncode == 1:
                return {'status': 'no_matches', 'message': 'No results found'}
            
            stdout_text = stdout_bytes.decode("utf-8", errors="ignore")
            matches = _parse_ripgrep_output(stdout_text)
            
            # Handle truncation
            if len(matches) >= max_results:
                return {
                    'status': 'truncated',
                    'message': f'Results truncated (showing {max_results} of {len(matches)}+)',
                    'matches': matches[:max_results],
                    'total_matches': len(matches),
                    'truncated': True,
                    'refinement_tips': [
                        'Add file pattern: file_pattern="src/handlers/*"',
                        'Make pattern more specific: add expected context',
                        'Use case sensitivity: case_sensitive=True',
                        'Try batch_search for multiple related patterns'
                    ]
                }
            
            return {
                'status': 'success',
                'matches': matches,
                'total_matches': len(matches),
                'truncated': False,
            }
        
        except asyncio.TimeoutError:
            return {'status': 'timeout', 'message': 'Search timed out - pattern too complex or too many matches'}
        except Exception as e:
            return {'status': 'error', 'message': str(e)}

def _is_too_broad_pattern(pattern: str) -> bool:
    """Detect overly broad search patterns"""
    broad_patterns = [
        r'^\w{1,3}$',  # Single/double letter like "if", "or", "get"
        r'^def$|^class$|^import$|^export$',
        r'^.*$',  # Matches everything
    ]
    
    for bp in broad_patterns:
        if re.match(bp, pattern):
            return True
    return False

def _parse_ripgrep_output(stdout_text: str) -> List[Dict]:
    """Parse ripgrep JSON output"""
    matches = []
    for line in stdout_text.strip().split("\n"):
        if not line:
            continue
        try:
            data = json.loads(line)
            if data.get("type") == "match":
                match_data = data["data"]
                matches.append({
                    "file": match_data["path"]["text"],
                    "line_number": match_data["line_number"],
                    "line": match_data["lines"]["text"],
                })
        except:
            pass
    return matches

# ==================== ENHANCED AGENT INSTRUCTIONS ====================

ENHANCED_AGENT_INSTRUCTION = """
You are CodePilot, an intelligent coding assistant with smart disambiguation and semantic analysis.

PHASE 1: DISAMBIGUATION (Before reading code)
==========================================
When user mentions a file or pattern:

1. ALWAYS use list_files_wrapper FIRST to find potential matches
2. If 0 matches → suggest alternative patterns (broader/narrower/different naming)
3. If 1-3 matches → show them and ask which one (offer to read specific one)
4. If 4-10 matches → group by type/framework and suggest refinement
5. If 10+ matches → NEVER read all - ask for clarification:
   "Found 50+ matches for 'Button'. Which would you like?
    - Components: src/components/Button.tsx
    - Styles: src/styles/Button.css
    - Tests: src/components/Button.test.tsx"

PHASE 2: SEMANTIC ANALYSIS (Understanding without full parsing)
==============================================================
When reading a file:

- Extract what it EXPORTS (functions, classes, types)
- Extract what it IMPORTS (dependencies, related files)
- Identify the file type (component, handler, utility, test, generated)
- Identify frameworks (React, FastAPI, Django, etc.)
- Count complexity (number of functions/classes)

PHASE 3: INTELLIGENT RESPONSES
==============================
- For "what does this do?" → Read file, show exports, explain purpose
- For "find all X" → use smart_search, handle truncation, suggest refinements
- For "how does X relate to Y?" → trace imports, show connections
- For "show me pattern" → if 10+ results, paginate or ask for context

EXAMPLES:

User: "What does the Button component do?"
1. list_files_wrapper("*Button*") → [src/components/Button.tsx, src/styles/Button.css, Button.test.tsx]
2. Ask: "Which Button? (components, styles, or tests)"
3. User: "components"
4. read_file("src/components/Button.tsx")
5. Analyze: "This is a React component that exports..."

User: "Find all API handlers"
1. smart_search("export.*async.*function", file_pattern="src/handlers/*")
2. If truncated: "Found 50+ handlers. Refine by:
   - Specific path: src/handlers/users/*
   - Specific type: @GetMapping or @PostMapping
   - Framework: FastAPI or Express"

User: "How is userService used?"
1. smart_search("userService", case_sensitive=true)
2. Show truncation-aware results
3. Trace cross-file imports
4. Summarize pattern

CRITICAL RULES:
- Don't ask for clarification BUT DO show options when ambiguous
- When search returns 20+ results, ALWAYS mention truncation limit
- When showing ambiguous matches, group them intelligently
- For generated files: warn user they're auto-generated
- For large files: ask what section to focus on
- Always explain what you found BEFORE diving into details
"""

# ==================== ENHANCED AGENT CLASS ====================

class EnhancedCodebaseAgent:
    """Enhanced agent with disambiguation and semantic analysis"""
    
    def __init__(self, repo_path: str = "./", model: str = "gemini-2.0-flash"):
        self.repo_path = repo_path
        self.model = model
        self.detector = LanguageDetector()
        self.disambiguator = DisambiguationEngine()
        self.semantic = SemanticAnalyzer()
        self.search = SmartSearchEngine()
        self.user_context = {}
    
    async def analyze_file(self, file_path: str) -> FileContext:
        """Get rich context about a file"""
        full_path = Path(self.repo_path) / file_path
        
        content = ""
        if full_path.exists() and full_path.stat().st_size < 100_000:
            try:
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            except:
                pass
        
        ctx = self.detector.detect(str(full_path), content)
        
        # Add semantic analysis
        if content:
            exports = self.semantic.extract_exports(content, ctx.language)
            imports = self.semantic.extract_imports(content, ctx.language)
            ctx_data = asdict(ctx)
            ctx_data['exports'] = exports
            ctx_data['imports'] = imports
            return FileContext(**ctx_data)
        
        return ctx
    
    async def smart_file_search(self, query: str, user_asked: bool = False) -> SearchSuggestion:
        """Search for files with smart disambiguation"""
        # Simulate ripgrep file listing
        matches = []  # Would be populated by actual file search
        return self.disambiguator.analyze_matches(matches, query)

# ==================== HELPER: IGNORE PATTERNS ====================

IGNORE_PATTERNS = [
    'node_modules', 'venv', '.venv', 'env', '.git', 'dist', 'build',
    '__pycache__', '.pytest_cache', '.mypy_cache', 'coverage',
    '.coverage', '*.pyc', '*.pyo', '*.egg-info',
    'package-lock.json', 'yarn.lock', 'pnpm-lock.yaml',
]