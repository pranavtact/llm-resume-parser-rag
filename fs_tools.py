"""
File System Tools Module for LLM Function Calling
Provides tools for reading, writing, searching, and listing files.
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
import re

# For PDF support
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# For DOCX support
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


def read_file(filepath: str) -> Dict[str, Any]:
    """
    Read file content from various formats (PDF, TXT, DOCX).
    
    Args:
        filepath: Path to the file to read
        
    Returns:
        Dictionary with:
        - success: bool indicating success
        - content: extracted text content
        - filename: name of the file
        - file_type: detected file type
        - size: file size in bytes
        - metadata: additional metadata
        - error: error message if failed
    """
    result = {
        "success": False,
        "content": "",
        "filename": "",
        "file_type": "",
        "size": 0,
        "metadata": {},
        "error": None
    }
    
    try:
        # Validate file exists
        if not os.path.exists(filepath):
            result["error"] = f"File not found: {filepath}"
            return result
        
        # Get file info
        path = Path(filepath)
        result["filename"] = path.name
        result["size"] = os.path.getsize(filepath)
        result["metadata"]["modified_date"] = datetime.fromtimestamp(
            os.path.getmtime(filepath)
        ).isoformat()
        
        # Determine file type and read accordingly
        file_ext = path.suffix.lower()
        
        if file_ext == ".pdf":
            if not PDF_AVAILABLE:
                result["error"] = "PyPDF2 not installed. Install with: pip install PyPDF2"
                return result
            result["file_type"] = "PDF"
            result["content"] = _read_pdf(filepath)
            
        elif file_ext == ".docx":
            if not DOCX_AVAILABLE:
                result["error"] = "python-docx not installed. Install with: pip install python-docx"
                return result
            result["file_type"] = "DOCX"
            result["content"] = _read_docx(filepath)
            
        elif file_ext == ".txt":
            result["file_type"] = "TXT"
            with open(filepath, 'r', encoding='utf-8') as f:
                result["content"] = f.read()
                
        else:
            result["error"] = f"Unsupported file type: {file_ext}"
            return result
        
        result["success"] = True
        result["metadata"]["word_count"] = len(result["content"].split())
        result["metadata"]["character_count"] = len(result["content"])
        
    except Exception as e:
        result["error"] = f"Error reading file: {str(e)}"
    
    return result


def _read_pdf(filepath: str) -> str:
    """Extract text from PDF file."""
    text = []
    try:
        with open(filepath, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text.append(page.extract_text())
    except Exception as e:
        raise Exception(f"Failed to extract PDF text: {str(e)}")
    
    return "\n".join(text)


def _read_docx(filepath: str) -> str:
    """Extract text from DOCX file."""
    text = []
    try:
        doc = Document(filepath)
        for paragraph in doc.paragraphs:
            text.append(paragraph.text)
    except Exception as e:
        raise Exception(f"Failed to extract DOCX text: {str(e)}")
    
    return "\n".join(text)


def list_files(directory: str, extension: Optional[str] = None) -> Dict[str, Any]:
    """
    List all files in a directory with optional extension filter.
    
    Args:
        directory: Directory path to scan
        extension: Optional file extension filter (e.g., '.pdf', '.txt')
        
    Returns:
        Dictionary with:
        - success: bool indicating success
        - files: list of files with metadata
        - total_files: count of files found
        - filtered_by: extension filter applied
        - error: error message if failed
    """
    result = {
        "success": False,
        "files": [],
        "total_files": 0,
        "filtered_by": extension,
        "error": None
    }
    
    try:
        # Validate directory exists
        if not os.path.isdir(directory):
            result["error"] = f"Directory not found: {directory}"
            return result
        
        # List files
        files = []
        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            
            # Skip directories
            if os.path.isdir(filepath):
                continue
            
            # Apply extension filter if specified
            if extension:
                if not filename.lower().endswith(extension.lower()):
                    continue
            
            # Get file stats
            file_info = {
                "name": filename,
                "path": filepath,
                "size_bytes": os.path.getsize(filepath),
                "size_kb": round(os.path.getsize(filepath) / 1024, 2),
                "modified": datetime.fromtimestamp(
                    os.path.getmtime(filepath)
                ).isoformat(),
                "extension": Path(filename).suffix.lower()
            }
            files.append(file_info)
        
        # Sort by name
        files.sort(key=lambda x: x["name"])
        
        result["files"] = files
        result["total_files"] = len(files)
        result["success"] = True
        
    except Exception as e:
        result["error"] = f"Error listing files: {str(e)}"
    
    return result


def write_file(filepath: str, content: str) -> Dict[str, Any]:
    """
    Write content to a file, creating directories if needed.
    
    Args:
        filepath: Path to write to
        content: Content to write
        
    Returns:
        Dictionary with:
        - success: bool indicating success
        - filepath: the file that was written
        - bytes_written: number of bytes written
        - error: error message if failed
    """
    result = {
        "success": False,
        "filepath": filepath,
        "bytes_written": 0,
        "error": None
    }
    
    try:
        # Create directories if needed
        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        
        # Write file
        with open(filepath, 'w', encoding='utf-8') as f:
            bytes_written = f.write(content)
        
        result["success"] = True
        result["bytes_written"] = bytes_written
        
    except Exception as e:
        result["error"] = f"Error writing file: {str(e)}"
    
    return result


def search_in_file(filepath: str, keyword: str) -> Dict[str, Any]:
    """
    Search for keywords in a file with context.
    
    Args:
        filepath: Path to search in
        keyword: Keyword to find (case-insensitive)
        
    Returns:
        Dictionary with:
        - success: bool indicating success
        - matches: list of matches with context
        - match_count: number of matches found
        - keyword: the keyword searched for
        - error: error message if failed
    """
    result = {
        "success": False,
        "matches": [],
        "match_count": 0,
        "keyword": keyword,
        "error": None
    }
    
    try:
        # Read file
        if not os.path.exists(filepath):
            result["error"] = f"File not found: {filepath}"
            return result
        
        # Read content
        file_result = read_file(filepath)
        if not file_result["success"]:
            result["error"] = file_result["error"]
            return result
        
        content = file_result["content"]
        
        # Split into lines for context
        lines = content.split('\n')
        
        # Search (case-insensitive)
        keyword_lower = keyword.lower()
        matches = []
        
        for line_num, line in enumerate(lines, 1):
            if keyword_lower in line.lower():
                # Get context (1 line before and after)
                context_before = lines[line_num - 2] if line_num > 1 else ""
                context_after = lines[line_num] if line_num < len(lines) else ""
                
                # Highlight the match
                pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                highlighted = pattern.sub(f"[{keyword.upper()}]", line)
                
                match = {
                    "line_number": line_num,
                    "match": line.strip(),
                    "highlighted": highlighted,
                    "context_before": context_before.strip(),
                    "context_after": context_after.strip()
                }
                matches.append(match)
        
        result["matches"] = matches
        result["match_count"] = len(matches)
        result["success"] = True
        
    except Exception as e:
        result["error"] = f"Error searching file: {str(e)}"
    
    return result


def tool_definitions() -> List[Dict[str, Any]]:
    """
    Return tool definitions for LLM function calling.
    Compatible with OpenAI and other LLM APIs.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file content from various formats (PDF, TXT, DOCX). Extracts text content and returns structured response with content and metadata.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": "Path to the file to read (PDF, TXT, or DOCX)"
                        }
                    },
                    "required": ["filepath"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List all files in a directory with optional extension filter. Returns file metadata including name, size, and modified date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory path to scan"
                        },
                        "extension": {
                            "type": "string",
                            "description": "Optional file extension filter (e.g., '.pdf', '.txt', '.docx')"
                        }
                    },
                    "required": ["directory"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to a file, creating directories if needed. Returns success status and bytes written.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": "Path to write to"
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write to the file"
                        }
                    },
                    "required": ["filepath", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_in_file",
                "description": "Search for keywords in file content with case-insensitive matching. Returns matches with surrounding context.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": "Path to search in"
                        },
                        "keyword": {
                            "type": "string",
                            "description": "Keyword to find (case-insensitive)"
                        }
                    },
                    "required": ["filepath", "keyword"]
                }
            }
        }
    ]


if __name__ == "__main__":
    # Example usage
    print("File System Tools Module")
    print("=" * 50)
    
    # Example: List files
    print("\n1. Listing files in current directory:")
    result = list_files(".")
    if result["success"]:
        for file in result["files"][:3]:  # Show first 3
            print(f"  - {file['name']} ({file['size_kb']} KB)")
    
    print("\nFunctions ready for LLM integration:")
    print("- read_file(filepath)")
    print("- list_files(directory, extension=None)")
    print("- write_file(filepath, content)")
    print("- search_in_file(filepath, keyword)")
