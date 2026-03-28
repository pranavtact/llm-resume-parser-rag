"""
Quick start script - Minimal dependencies to run the tools without LLM
This allows testing the file system tools without needing API keys
"""

from fs_tools import read_file, list_files, write_file, search_in_file


def main():
    print("\n" + "="*70)
    print("QUICK START: FILE SYSTEM TOOLS")
    print("="*70)
    
    # 1. List resume files
    print("\n1️⃣  Listing all resume files:")
    print("-" * 70)
    result = list_files("./resumes", ".txt")
    if result["success"]:
        print(f"Found {result['total_files']} resumes:\n")
        for f in result["files"]:
            print(f"  • {f['name']}")
    
    # 2. Read first resume
    print("\n2️⃣  Reading first resume:")
    print("-" * 70)
    if result["files"]:
        filepath = result["files"][0]["path"]
        resume_result = read_file(filepath)
        if resume_result["success"]:
            print(f"✓ Read {resume_result['filename']}")
            print(f"  Size: {resume_result['size']} bytes")
            print(f"  Words: {resume_result['metadata']['word_count']}")
            print(f"\nPreview (first 200 chars):\n{resume_result['content'][:200]}...\n")
    
    # 3. Search for keyword
    print("\n3️⃣  Searching for 'Python' in John's resume:")
    print("-" * 70)
    search_result = search_in_file("./resumes/resume_john_doe.txt", "Python")
    if search_result["success"]:
        print(f"Found {search_result['match_count']} matches:\n")
        for match in search_result["matches"][:2]:
            print(f"  Line {match['line_number']}: {match['highlighted']}")
    
    # 4. Create summary
    print("\n4️⃣  Creating summary file:")
    print("-" * 70)
    summary = """# Summary of Resumes

## Project: LLM Function Calling
This project demonstrates intelligent file operations using LLMs.

## Tools Used
- Python for scripting
- File I/O operations
- Text parsing and processing
- LLM integration for natural language understanding

## Resumes Analyzed
1. John Doe - Full-Stack Engineer
2. Sarah Johnson - Data Scientist
3. Michael Chen - DevOps Engineer
4. Emily Rodriguez - Web Developer
5. David Park - Software Architect

## Key Skills Found
- Python (Backend, Data Science)
- Cloud Platforms (AWS, GCP, Azure)
- Containerization (Docker, Kubernetes)
- Web Development (JavaScript, React)
- Machine Learning (TensorFlow, Scikit-learn)
"""
    
    write_result = write_file("./outputs/quick_summary.txt", summary)
    if write_result["success"]:
        print(f"✓ Created summary file")
        print(f"  Location: ./outputs/quick_summary.txt")
        print(f"  Size: {write_result['bytes_written']} bytes")
    
    # 5. Show next steps
    print("\n" + "="*70)
    print("✓ QUICK START COMPLETE!")
    print("="*70)
    print("""
Next Steps to Enable LLM Integration:

1. Get an API Key:
   - OpenAI: https://platform.openai.com/api-keys
   - Anthropic: https://console.anthropic.com

2. Install remaining dependencies:
   pip install openai    # For OpenAI models
   pip install anthropic # For Anthropic models

3. Set your API key:
   # Windows (PowerShell)
   $env:OPENAI_API_KEY = "sk-..."
   
   # macOS/Linux
   export OPENAI_API_KEY="sk-..."

4. Run the interactive assistant:
   python llm_file_assistant.py

5. Try example queries:
   - "Read all resumes"
   - "Find resumes with Python experience"
   - "Create a summary of all resumes"
   - "List cloud technologies mentioned"
    """)


if __name__ == "__main__":
    main()
