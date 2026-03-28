"""
LLM File Assistant Module
Integrates file system tools with an LLM for intelligent file operations.
Supports OpenAI, Anthropic, and other LLM providers.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
from fs_tools import (
    read_file, list_files, write_file, search_in_file, tool_definitions
)


class LLMFileAssistant:
    """
    Assistant that uses LLM to call file system tools intelligently.
    """
    
    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None):
        """
        Initialize the LLM File Assistant.
        
        Args:
            model: LLM model to use (e.g., 'gpt-4', 'gpt-3.5-turbo', 'claude-3-opus-20240229')
            api_key: Optional API key (uses env vars if not provided)
        """
        self.model = model
        self.api_key = api_key
        self.client = None
        self.tools = tool_definitions()
        self.conversation_history = []
        self._gemini_token_events: List[Tuple[float, int]] = []
        self.gemini_max_input_tpm = int(os.getenv("GEMINI_MAX_INPUT_TPM", "250000"))
        self._gemini_total_attempts: int = 0
        self.debug_requests = os.getenv("LLM_DEBUG_REQUESTS", "0") == "1"
        self.local_router_enabled = os.getenv("LLM_LOCAL_ROUTER", "0") == "1"
        
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the LLM client based on model."""
        if "gpt" in self.model.lower():
            try:
                from openai import OpenAI
                api_key = self.api_key or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    print("Warning: OPENAI_API_KEY not set. Using demo mode.")
                    self.client = None
                else:
                    self.client = OpenAI(api_key=api_key)
            except ImportError:
                print("Warning: OpenAI library not installed. Using demo mode.")
                self.client = None
                
        elif "claude" in self.model.lower():
            try:
                from anthropic import Anthropic
                api_key = self.api_key or os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    print("Warning: ANTHROPIC_API_KEY not set. Using demo mode.")
                    self.client = None
                else:
                    self.client = Anthropic(api_key=api_key)
            except ImportError:
                print("Warning: Anthropic library not installed. Using demo mode.")
                self.client = None
    
        elif "gemini" in self.model.lower():
            try:
                from google import genai
                api_key = self.api_key or os.getenv("GEMINI_API_KEY")
                if not api_key:
                    print("Warning: GEMINI_API_KEY not set. Using demo mode.")
                    self.client = None
                else:
                    self.client = genai.Client(api_key=api_key)
            except ImportError:
                print("Warning: Google GenAI library not installed. Using demo mode.")
                self.client = None
    
    def chat(self, user_message: str, max_iterations: int = 10) -> str:
        """
        Chat with the assistant. It can call tools to help answer questions.
        
        Args:
            user_message: User's question or request
            max_iterations: Maximum number of tool calls to make
            
        Returns:
            Final response from the assistant
        """
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        print(f"\n{'='*60}")
        print(f"User: {user_message}")
        print(f"{'='*60}")

        # Optional deterministic fallback for common resume workflows.
        if self.local_router_enabled:
            routed_response = self._handle_resume_queries_with_tools(user_message)
            if routed_response is not None:
                self.conversation_history.append({
                    "role": "assistant",
                    "content": routed_response
                })
                print(f"\nAssistant: {routed_response}\n")
                return routed_response
        
        # If no client available, use demo mode
        if self.client is None:
            return self._demo_chat(user_message)
        
        # Use actual LLM with tool calling
        messages = self.conversation_history.copy()
        
        for iteration in range(max_iterations):
            # Call LLM
            try:
                if "gpt" in self.model.lower():
                    response = self._call_openai(messages)
                elif "claude" in self.model.lower():
                    response = self._call_anthropic(messages)
                elif "gemini" in self.model.lower():
                    response = self._call_gemini(messages)
                else:
                    return "Unknown model type"
            except Exception as e:
                error_message = f"LLM provider error: {e}"
                self.conversation_history.append({
                    "role": "assistant",
                    "content": error_message
                })
                print(f"\nAssistant: {error_message}\n")
                return error_message
            
            # Check if tool was called
            if "tool_calls" in response:
                if self.debug_requests:
                    print(f"[Tool Flow] Iteration {iteration + 1}: model requested {len(response['tool_calls'])} tool call(s)")
                # Process tool calls
                for tool_call in response["tool_calls"]:
                    if self.debug_requests:
                        print(
                            f"[Tool Flow] -> Calling tool: {tool_call.get('name')} "
                            f"args={json.dumps(tool_call.get('arguments', {}), ensure_ascii=True)}"
                        )
                    tool_result = self._execute_tool(tool_call)
                    print(f"\nTool: {tool_call['name']}")
                    print(f"Result: {json.dumps(tool_result, indent=2)[:500]}...")  # Truncate
                    if self.debug_requests:
                        print(
                            f"[Tool Flow] <- Tool result success={tool_result.get('success')} "
                            f"error={tool_result.get('error')}"
                        )
                    
                    # Add to conversation
                    messages.append({
                        "role": "assistant",
                        "content": response.get("content", ""),
                        "tool_calls": response.get("tool_calls", [])
                    })
                    messages.append({
                        "role": "user",
                        "content": json.dumps(tool_result)
                    })
                if self.debug_requests:
                    print("[Tool Flow] Tool result appended, continuing to next LLM turn")
            else:
                # Final response
                final_response = response.get("content", "").strip()
                self.conversation_history.append({
                    "role": "assistant",
                    "content": final_response
                })
                print(f"\nAssistant: {final_response}\n")
                return final_response
        
        return "Max iterations reached"
    
    def _call_openai(self, messages: List[Dict]) -> Dict[str, Any]:
        """Call OpenAI API with tool use."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=self.tools,
            tool_choice="auto"
        )
        
        choice = response.choices[0]
        result = {"content": choice.message.content or ""}
        
        # Check for tool calls
        if choice.message.tool_calls:
            result["tool_calls"] = [
                {
                    "name": tool_call.function.name,
                    "arguments": json.loads(tool_call.function.arguments),
                    "id": tool_call.id
                }
                for tool_call in choice.message.tool_calls
            ]
        
        return result
    
    def _call_anthropic(self, messages: List[Dict]) -> Dict[str, Any]:
        """Call Anthropic API with tool use."""
        # Convert tools format for Anthropic
        anthropic_tools = self._convert_tools_for_anthropic()
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            tools=anthropic_tools,
            messages=messages
        )
        
        result = {"content": ""}
        
        # Extract content blocks
        for block in response.content:
            if hasattr(block, "text"):
                result["content"] += block.text
            elif block.type == "tool_use":
                if "tool_calls" not in result:
                    result["tool_calls"] = []
                result["tool_calls"].append({
                    "name": block.name,
                    "arguments": block.input,
                    "id": block.id
                })
        
        return result
    
    def _convert_tools_for_anthropic(self) -> List[Dict]:
        """Convert tool definitions to Anthropic format."""
        anthropic_tools = []
        for tool in self.tools:
            if tool["type"] == "function":
                func = tool["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func["description"],
                    "input_schema": {
                        "type": "object",
                        "properties": func["parameters"]["properties"],
                        "required": func["parameters"]["required"]
                    }
                })
        return anthropic_tools
    
    def _execute_tool(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool call and return the result."""
        tool_name = tool_call["name"]
        tool_args = tool_call["arguments"]
        
        try:
            if tool_name == "read_file":
                return read_file(tool_args["filepath"])
            elif tool_name == "list_files":
                directory = str(tool_args.get("directory", "")).strip()
                extension = tool_args.get("extension")
                if isinstance(extension, str):
                    extension = extension.strip().lower()
                    if extension and not extension.startswith("."):
                        extension = f".{extension}"

                result = list_files(directory, extension)

                # Self-heal common LLM mistakes: overly strict extension filters.
                if result.get("success") and result.get("total_files", 0) == 0 and extension:
                    fallback = list_files(directory, None)
                    if fallback.get("success") and fallback.get("total_files", 0) > 0:
                        fallback["note"] = (
                            f"No files matched extension '{extension}'. "
                            "Returned all files in the directory instead."
                        )
                        return fallback
                return result
            elif tool_name == "write_file":
                return write_file(tool_args["filepath"], tool_args["content"])
            elif tool_name == "search_in_file":
                return search_in_file(tool_args["filepath"], tool_args["keyword"])
            else:
                return {"error": f"Unknown tool: {tool_name}"}
        except Exception as e:
            return {"error": f"Tool execution error: {str(e)}"}
    
    def _call_gemini(self, messages: List[Dict]) -> Dict[str, Any]:
        """Call Google Gemini API.

        This path supports Gemini function calling and maps function calls
        into the shared tool-calling response format.
        """
        model_name = self.model if self.model.lower().startswith("gemini-") else "gemini-2.5-flash"
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content:
                prompt_parts.append(f"{role}: {content}")
        prompt_text = "\n".join(prompt_parts)
        estimated_input_tokens = self._estimate_tokens(prompt_text)
        gemini_tools = self._convert_tools_for_gemini()

        max_retries = 0
        for attempt in range(max_retries + 1):
            wait_seconds = self._gemini_wait_time_for_local_tpm(estimated_input_tokens)
            if wait_seconds > 0:
                return {
                    "content": (
                        f"Gemini local rate limit reached ({self.gemini_max_input_tpm} input TPM). "
                        f"Please wait about {wait_seconds}s and try again."
                    )
                }

            self._gemini_total_attempts += 1
            if self.debug_requests:
                print(
                    f"[Gemini Debug] Sending request attempt #{self._gemini_total_attempts} "
                    f"to model={model_name} estimated_input_tokens={estimated_input_tokens}"
                )
            self._gemini_token_events.append((time.time(), estimated_input_tokens))
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt_text,
                    config={"tools": gemini_tools}
                )
                if self.debug_requests:
                    print(f"[Gemini Debug] Request #{self._gemini_total_attempts} succeeded")
                tool_calls = self._extract_gemini_function_calls(response)
                content_text = self._extract_gemini_text(response)
                if self.debug_requests:
                    print(
                        f"[Gemini Debug] Extracted {len(tool_calls)} function call(s). "
                        f"Text length={len(content_text)}"
                    )
                if tool_calls:
                    return {
                        "content": content_text,
                        "tool_calls": tool_calls
                    }
                return {"content": content_text}
            except Exception as e:
                error_text = str(e)
                if self.debug_requests:
                    print(
                        f"[Gemini Debug] Request #{self._gemini_total_attempts} failed: "
                        f"{error_text[:240]}"
                    )
                # Handle quota/rate-limit errors gracefully instead of crashing.
                if "RESOURCE_EXHAUSTED" in error_text or "429" in error_text:
                    retry_seconds = self._extract_retry_delay_seconds(error_text)
                    if attempt < max_retries and retry_seconds > 0 and retry_seconds <= 90:
                        print(f"Gemini quota hit. Retrying in {retry_seconds}s...")
                        time.sleep(retry_seconds)
                        continue

                    return {
                        "content": (
                            "Gemini API quota limit reached (HTTP 429 / RESOURCE_EXHAUSTED). "
                            "A request was sent to Gemini but rejected due to quota. "
                            "Please wait and retry, or switch to another model provider (GPT/Claude), "
                            "or check Gemini billing/quota settings."
                        )
                    }
                raise

    def _convert_tools_for_gemini(self) -> List[Dict[str, Any]]:
        """Convert OpenAI-style tool definitions into Gemini tool declarations."""
        function_declarations = []
        for tool in self.tools:
            if tool.get("type") != "function":
                continue
            func = tool.get("function", {})
            function_declarations.append({
                "name": func.get("name", ""),
                "description": func.get("description", ""),
                "parameters": func.get("parameters", {"type": "object", "properties": {}})
            })

        if not function_declarations:
            return []
        return [{"function_declarations": function_declarations}]

    def _extract_gemini_function_calls(self, response: Any) -> List[Dict[str, Any]]:
        """Extract function calls from Gemini response in a provider-agnostic shape."""
        calls: List[Dict[str, Any]] = []

        direct_calls = getattr(response, "function_calls", None)
        if direct_calls:
            for index, call in enumerate(direct_calls, 1):
                args = getattr(call, "args", {}) or {}
                if not isinstance(args, dict):
                    try:
                        args = dict(args)
                    except Exception:
                        args = {}
                calls.append({
                    "name": getattr(call, "name", ""),
                    "arguments": args,
                    "id": f"gemini_fc_{index}"
                })
            return calls

        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                function_call = getattr(part, "function_call", None)
                if not function_call:
                    continue
                args = getattr(function_call, "args", {}) or {}
                if not isinstance(args, dict):
                    try:
                        args = dict(args)
                    except Exception:
                        args = {}
                calls.append({
                    "name": getattr(function_call, "name", ""),
                    "arguments": args,
                    "id": f"gemini_fc_{len(calls) + 1}"
                })
        return calls

    def _extract_gemini_text(self, response: Any) -> str:
        """Extract plain text from Gemini response safely across SDK shapes."""
        fragments: List[str] = []
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if part_text:
                    fragments.append(str(part_text))
        return "\n".join(fragments).strip()

    def _gemini_wait_time_for_local_tpm(self, next_tokens: int) -> int:
        """Return wait time required to keep Gemini input tokens <= configured TPM."""
        now = time.time()
        one_minute_ago = now - 60
        self._gemini_token_events = [
            (ts, tokens) for ts, tokens in self._gemini_token_events if ts >= one_minute_ago
        ]

        used_tokens = sum(tokens for _, tokens in self._gemini_token_events)
        if used_tokens + next_tokens <= self.gemini_max_input_tpm:
            return 0

        if not self._gemini_token_events:
            return 1

        oldest = min(ts for ts, _ in self._gemini_token_events)
        return max(1, int(60 - (now - oldest)))

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimate for local throttling (about 4 chars per token)."""
        return max(1, len(text) // 4)

    def _extract_retry_delay_seconds(self, error_text: str) -> int:
        """Extract retry delay seconds from Gemini error payload text."""
        patterns = [
            r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
            r"'retryDelay':\s*'([0-9]+)s'",
            r'"retryDelay":\s*"([0-9]+)s"'
        ]
        for pattern in patterns:
            match = re.search(pattern, error_text, flags=re.IGNORECASE)
            if match:
                return max(1, int(float(match.group(1))))
        return 0

    def _run_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool in a consistent way and print compact logs."""
        tool_call = {"name": name, "arguments": arguments}
        result = self._execute_tool(tool_call)
        print(f"\nTool: {name}")
        print(f"Result: {json.dumps(result, indent=2)[:500]}...")
        return result

    def _handle_resume_queries_with_tools(self, user_message: str) -> Optional[str]:
        """Handle common resume queries by routing to tools directly."""
        text = user_message.lower()

        # Query: "Read all resumes in the resumes folder"
        if "read" in text and "resume" in text and ("all" in text or "folder" in text):
            files_result = self._run_tool("list_files", {
                "directory": "./resumes",
                "extension": ".txt"
            })
            if not files_result.get("success"):
                return f"Could not list resumes: {files_result.get('error', 'Unknown error')}"

            files = files_result.get("files", [])
            lines = [f"Found {len(files)} resume files:"]
            for file_info in files:
                read_result = self._run_tool("read_file", {"filepath": file_info["path"]})
                if read_result.get("success"):
                    word_count = read_result.get("metadata", {}).get("word_count", 0)
                    lines.append(f"- {file_info['name']} ({word_count} words)")
                else:
                    lines.append(f"- {file_info['name']} (read failed)")
            return "\n".join(lines)

        # Query: "Find resumes mentioning Python experience"
        if ("find" in text or "search" in text) and "resume" in text and "python" in text:
            files_result = self._run_tool("list_files", {"directory": "./resumes"})
            if not files_result.get("success"):
                return f"Could not list resumes: {files_result.get('error', 'Unknown error')}"

            matched = []
            for file_info in files_result.get("files", []):
                if file_info.get("extension") not in [".txt", ".pdf", ".docx"]:
                    continue
                search_result = self._run_tool("search_in_file", {
                    "filepath": file_info["path"],
                    "keyword": "Python"
                })
                if search_result.get("success") and search_result.get("match_count", 0) > 0:
                    matched.append((file_info["name"], search_result["match_count"]))

            if not matched:
                return "No resumes mentioning Python were found."

            lines = [f"Found Python mentions in {len(matched)} resume(s):"]
            for name, count in matched:
                lines.append(f"- {name}: {count} matches")
            return "\n".join(lines)

        # Query: "Create a summary file for resume_john_doe.pdf"
        if "create" in text and "summary" in text and "resume" in text:
            match = re.search(r"for\s+([\w./\\-]+)", user_message, flags=re.IGNORECASE)
            target_name = match.group(1) if match else "resume_john_doe.txt"
            source_path = target_name
            if not os.path.dirname(source_path):
                source_path = f"./resumes/{source_path}"

            if not os.path.exists(source_path):
                path_obj = Path(source_path)
                if path_obj.suffix.lower() == ".pdf":
                    txt_fallback = str(path_obj.with_suffix(".txt"))
                    if os.path.exists(txt_fallback):
                        source_path = txt_fallback

            read_result = self._run_tool("read_file", {"filepath": source_path})
            if not read_result.get("success"):
                return f"Could not read source resume: {read_result.get('error', 'Unknown error')}"

            content = read_result.get("content", "")
            words = content.split()
            preview = " ".join(words[:120])
            summary_text = (
                f"# Summary: {read_result.get('filename', Path(source_path).name)}\n\n"
                f"- File Type: {read_result.get('file_type', 'Unknown')}\n"
                f"- Word Count: {read_result.get('metadata', {}).get('word_count', 0)}\n"
                f"- Character Count: {read_result.get('metadata', {}).get('character_count', 0)}\n\n"
                "## Quick Summary\n"
                f"{preview}\n"
            )

            out_path = f"./outputs/{Path(source_path).stem}_summary.md"
            write_result = self._run_tool("write_file", {
                "filepath": out_path,
                "content": summary_text
            })
            if not write_result.get("success"):
                return f"Failed to create summary file: {write_result.get('error', 'Unknown error')}"

            return (
                f"Created summary file successfully: {out_path} "
                f"({write_result.get('bytes_written', 0)} bytes)"
            )

        return None
    
    def _demo_chat(self, user_message: str) -> str:
        """
        Demo mode without actual LLM - shows how tools would be called.
        Useful for testing without API keys.
        """
        message_lower = user_message.lower()
        
        if "read" in message_lower and "resume" in message_lower:
            # Demo: read resumes
            result = list_files("./resumes", ".txt")
            if result["success"] and result["files"]:
                response = f"Found {result['total_files']} resume files:\n"
                for f in result["files"][:3]:
                    response += f"- {f['name']}\n"
                return response
        
        elif "find" in message_lower or "search" in message_lower:
            # Demo: search for keyword
            if os.path.exists("./resumes"):
                files = os.listdir("./resumes")
                txt_files = [f for f in files if f.endswith((".txt", ".pdf", ".docx"))]
                if txt_files:
                    first_file = f"./resumes/{txt_files[0]}"
                    response = f"Searching for '{user_message}' in files...\n"
                    result = search_in_file(first_file, "Python")
                    if result["success"]:
                        response += f"Found {result['match_count']} matches\n"
                    return response
        
        elif "summary" in message_lower or "create" in message_lower:
            # Demo: write file
            response = "Creating summary file...\n"
            response += "This would generate a summary of all resumes and save it.\n"
            response += "[Tool Call] write_file('./summaries/resume_summary.md', ...)\n"
            return response
        
        return (
            "I can help you with resume files! Try asking me to:\n"
            "- 'Read all resumes in the resumes folder'\n"
            "- 'Find resumes mentioning Python experience'\n"
            "- 'Create a summary file for resume_john_doe.pdf'\n"
            "\n(Demo mode - API key not configured)"
        )


def main():
    """Main entry point for testing."""
    print("LLM File Assistant - Demo Mode")
    print("=" * 60)
    print("\nNote: Set API keys for full functionality:")
    print("  export OPENAI_API_KEY='your-key' (for GPT models)")
    print("  export ANTHROPIC_API_KEY='your-key' (for Claude models)")
    print("\n" + "=" * 60)
    
    # Choose model
    model = input("Enter model (default: gemini-2.5-flash): ").strip() or "gemini-2.5-flash"
    
    # Initialize assistant
    assistant = LLMFileAssistant(model=model)
    
    print(f"\nInitialized with model: {model}")
    print("Type 'exit' to quit\n")
    
    # Interactive loop
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue
        
        response = assistant.chat(user_input)


if __name__ == "__main__":
    main()
