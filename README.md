# LLM Function Calling: File System Tools

A comprehensive project demonstrating LLM function calling and tool use with file system operations. Build intelligent assistants that can read, write, search, and manage files using large language models.

## Overview

This project implements:
- **Part A**: Core file system tools (read, write, list, search files)
- **Part B**: LLM integration for intelligent file operations

The assistant can understand natural language requests and automatically call the appropriate tools to accomplish tasks.

## Project Structure

```
llm-function-calling/
├── fs_tools.py                 # Core file system tools module
├── llm_file_assistant.py       # LLM integration module
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── resumes/                    # Sample resume files
    ├── resume_john_doe.txt
    ├── resume_sarah_johnson.txt
    ├── resume_michael_chen.txt
    ├── resume_emily_rodriguez.txt
    └── resume_david_park.txt
```

## Features

### Part A: File System Tools

#### 1. **read_file(filepath)**
Reads file content from multiple formats:
- PDF files (with PyPDF2)
- DOCX files (with python-docx)
- TXT files

Returns:
- File content
- File type and size
- Word/character count
- Metadata (modified date)
- Error handling for missing/unsupported files

#### 2. **list_files(directory, extension=None)**
Lists files in a directory with filtering:
- Optional extension filter (.pdf, .txt, .docx)
- Returns file metadata (name, size, modified date)
- Sorted output
- Error handling for missing directories

#### 3. **write_file(filepath, content)**
Writes content to files:
- Creates directories if they don't exist
- Returns bytes written
- Error handling for write failures
- UTF-8 encoding

#### 4. **search_in_file(filepath, keyword)**
Searches files for keywords:
- Case-insensitive matching
- Returns matches with context (surrounding lines)
- Line numbers and highlighted matches
- Works with all supported file types

### Part B: LLM Integration

**LLMFileAssistant** class provides:
- Multi-turn conversations with tool calling
- Support for OpenAI (GPT-3.5, GPT-4)
- Support for Anthropic (Claude models)
- Automatic tool execution and result handling
- Demo mode for testing without API keys
- Conversation history tracking

## Installation

### 1. Clone or download the project
```bash
cd llm-function-calling
```

### 2. Create a virtual environment (recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API keys (optional, required for actual LLM functionality)

#### For Google Gemini:
```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="your-api-key-here"

# Windows (CMD)
set GEMINI_API_KEY=your-api-key-here

# macOS/Linux
export GEMINI_API_KEY="your-api-key-here"
```

## Usage

### Interactive Mode

Run the assistant in interactive mode:

```bash
python llm_file_assistant.py
```

You'll be prompted to:
1. Enter the model to use (default: gemini)
2. Type your requests in natural language

#### Example Queries:

```
You: Read all resumes in the resumes folder
You: Find resumes mentioning Python experience
You: Create a summary file of all resumes
You: Search for resumes with cloud experience
You: Tell me about backend technologies mentioned in resumes
```

### Programmatic Use

Use the tools in your own code:

```python
from fs_tools import read_file, list_files, search_in_file, write_file
from llm_file_assistant import LLMFileAssistant

# Use tools directly
result = read_file("resumes/resume_john_doe.txt")
print(result["content"])

# Or use with LLM
assistant = LLMFileAssistant(model="gpt-4")
response = assistant.chat("Find resumes mentioning Python")
print(response)
```

## API Keys & Credentials

**Google Gemini:**
1. Visit https://console.cloud.google.com/apis
2. Enable the Gemini API
3. Create a new API key
4. Set environment variable: `GEMINI_API_KEY`

### Demo Mode
If no API key is set, the assistant runs in **demo mode**, showing tool calling without actual LLM responses.

## Tool Definitions

Tools are defined in  Gemini function calling format, compatible with:
- OpenAI Chat Completions API
- Anthropic Tool Use API
- Other LLM providers supporting similar formats

View tool definitions:
```python
from fs_tools import tool_definitions
print(tool_definitions())
```

## Understanding Function Calling

### How It Works

1. **User Request** → Natural language query
2. **LLM Processing** → Model determines which tools to call
3. **Tool Execution** → Tools are executed with LLM-provided arguments
4. **Result Handling** → Results are returned to LLM for final response
5. **Response** → LLM synthesizes final answer

### Example Flow

```
User: "Find resumes mentioning Python"
    ↓
LLM decides to:
  1. Call list_files(directory="./resumes", extension=".txt")
  2. For each file: call search_in_file(filepath, "Python")
    ↓
Tool Execution:
  - list_files returns: [resume_john_doe.txt, ...]
  - search_in_file returns: match_count, matches with context
    ↓
LLM synthesizes:
  "Found Python mentioned in 3 resumes..."
```

## File Operations Examples

### Reading a Resume
```python
from fs_tools import read_file

result = read_file("resumes/resume_john_doe.txt")
if result["success"]:
    print(f"Content length: {result['metadata']['character_count']}")
    print(f"Word count: {result['metadata']['word_count']}")
    print(result["content"][:500])  # First 500 chars
```

### Listing Resume Files
```python
from fs_tools import list_files

result = list_files("resumes", extension=".txt")
for file in result["files"]:
    print(f"{file['name']}: {file['size_kb']} KB")
```

### Searching in Resumes
```python
from fs_tools import search_in_file

result = search_in_file("resumes/resume_john_doe.txt", "Python")
print(f"Found {result['match_count']} mentions of Python")
for match in result["matches"]:
    print(f"Line {match['line_number']}: {match['match']}")
```

### Creating a Summary File
```python
from fs_tools import write_file, list_files

# Generate summary
summary = "# Resume Summary\n\n"
files_result = list_files("resumes")
summary += f"Total resumes: {files_result['total_files']}\n"

# Write to file
result = write_file("outputs/summary.md", summary)
print(f"Wrote {result['bytes_written']} bytes")
```

## Supported File Types

| Format | Read | Search | Notes |
|--------|------|--------|-------|
| TXT    | ✅   | ✅     | Plain text files |
| PDF    | ✅   | ✅     | Requires PyPDF2 |
| DOCX   | ✅   | ✅     | Requires python-docx |

## Error Handling

All tools return structured responses with error information:

```python
{
    "success": False,
    "error": "File not found: path/to/file.txt",
    "content": "",
    "filename": "file.txt",
    "file_type": "TXT",
    "size": 0,
    "metadata": {}
}
```

Check the `success` field before using results.

## Extending the Tools

### Adding a New Tool

1. **Create the function** in `fs_tools.py`:
```python
def my_custom_tool(filepath: str) -> Dict[str, Any]:
    """Your tool description."""
    return {"success": True, "result": "..."}
```

2. **Add tool definition** to `tool_definitions()`:
```python
{
    "type": "function",
    "function": {
        "name": "my_custom_tool",
        "description": "Description for LLM",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "..."}
            },
            "required": ["filepath"]
        }
    }
}
```

3. **Handle the tool** in `LLMFileAssistant._execute_tool()`:
```python
elif tool_name == "my_custom_tool":
    return my_custom_tool(tool_args["filepath"])
```

## Troubleshooting

### "No module named 'openai'"
```bash
pip install openai
```

### "API key not found"
Make sure you've set the environment variable:
```bash
echo $OPENAI_API_KEY  # macOS/Linux
echo %OPENAI_API_KEY%  # Windows
```

### "PyPDF2 not installed"
```bash
pip install PyPDF2
```

### "python-docx not installed"
```bash
pip install python-docx
```

## Requirements.txt

All dependencies:
- `PyPDF2>=3.0.0` - PDF reading
- `python-docx>=0.8.11` - DOCX reading
- `python-dotenv>=1.0.0` - Environment variables
- `prettytable>=3.8.0` - Pretty output (optional)
- `colorama>=0.4.6` - Colored output (optional)
-  `google-genai` - gemini api client

Note: You only need to install API clients for the models you plan to use.

## Semantic Search Assignment (RAG)

The repository now includes a complete semantic resume search implementation:

- `resume_rag.py`:
    - Loads resumes using existing `fs_tools` (`list_files`, `read_file`)
    - Chunks documents by detected resume sections
    - Extracts metadata (Name, Skills, Experience Years, Education)
    - Generates embedding
    - Stores vectors + metadata in ChromaDB
- `job_matcher.py`:
    - Accepts a job description
    - Runs semantic search + keyword matching (hybrid)
    - Filters candidates by must-have requirements (for example: 5+ years Python)
    - Returns top-K matches in structured JSON format

### Build the Resume Index

```bash
python resume_rag.py --resume-dir ./resumes --persist-dir ./chroma_resume_db --collection resume_chunks
```

### Run Job Matching

```bash
python job_matcher.py --jd "5+ years of Python experience with FastAPI, AWS, Docker, and SQL" --top-k 10 --persist-dir ./chroma_resume_db --collection resume_chunks
```

### Notebook

- `semantic_search_experiments.ipynb` contains experiment flow for:
    - index build
    - retrieval evaluation (Hit@10 proxy)
    - latency tracking
    - result export to `outputs/job_match_results.json` and `outputs/retrieval_metrics.json`

### Evaluation Report (Submission Metrics)

```bash
python evaluation_report.py --job-results outputs/job_match_results.json --retrieval-metrics outputs/retrieval_metrics.json
```

Outputs:
- `outputs/evaluation_report.json`
- `outputs/evaluation_report.md`

This computes aggregate retrieval metrics (Hit@5, Hit@10, MRR@10) and latency stats (mean, median, p95, max).

### Dataset Included

- Resumes: 31 total files in `resumes/` (30+ requirement satisfied)
- Job descriptions: 5 files in `job_descriptions/`

## Learning Objectives Achieved

✅ Understand LLM function calling/tool use
✅ Implement structured tool interfaces
✅ Handle file I/O operations programmatically
✅ Parse and validate documents
✅ Integrate tools with LLMs
✅ Handle multi-format file reading
✅ Build intelligent assistants

## Key Concepts

### Function Calling
The ability for LLMs to request the execution of specific functions/tools based on user input, rather than generating text responses directly.

### Tool Use
Using external functions to extend LLM capabilities beyond text generation - essential for real-world applications.

### Structured Responses
All tools return consistent, structured JSON responses enabling reliable integration with LLMs.

### Multi-step Reasoning
LLMs can chain multiple tool calls to accomplish complex tasks (e.g., list files, then search each one).

## Additional Resources

- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)
- [Anthropic Tool Use](https://docs.anthropic.com/claude/reference/tool-use)
- [PyPDF2 Documentation](https://pypdf2.readthedocs.io/)
- [python-docx Documentation](https://python-docx.readthedocs.io/)


## Support

For issues or questions:
1. Check the Troubleshooting section
2. Verify all dependencies are installed
3. Test tools individually before using with LLM
4. Check API key configuration