"""
Resume RAG pipeline.

Implements:
- Document loading via existing fs_tools (list_files, read_file)
- Section-aware chunking
- Metadata extraction (regex + optional Gemini refinement)
- Embedding generation with a free local ChromaDB ONNX MiniLM model by default
- Vector storage in ChromaDB
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb

from fs_tools import list_files, read_file


LLM_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "chroma-default-all-MiniLM-L6-v2")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()


def _estimate_tokens(text: str) -> int:
    # Rough estimate used only for local request pacing.
    return max(1, len(text) // 4)


@dataclass
class SlidingRateConfig:
    rpm: int
    tpm: int
    rpd: int


class SlidingWindowLimiter:
    """Sliding-window limiter enforcing RPM/TPM/RPD caps."""

    def __init__(self, config: SlidingRateConfig):
        self.config = config
        self._events: List[Tuple[float, int]] = []
        self._day_events: List[Tuple[float, int]] = []
        self._lock = threading.Lock()

    def _trim(self, now: float) -> None:
        minute_ago = now - 60
        day_ago = now - 86400
        self._events = [(ts, tok) for ts, tok in self._events if ts >= minute_ago]
        self._day_events = [(ts, tok) for ts, tok in self._day_events if ts >= day_ago]

    def acquire(self, tokens: int) -> None:
        while True:
            now = time.time()
            with self._lock:
                self._trim(now)
                req_minute = len(self._events)
                tok_minute = sum(tok for _, tok in self._events)
                req_day = len(self._day_events)

                rpm_ok = req_minute < self.config.rpm
                tpm_ok = tok_minute + tokens <= self.config.tpm
                rpd_ok = req_day < self.config.rpd

                if rpm_ok and tpm_ok and rpd_ok:
                    self._events.append((now, tokens))
                    self._day_events.append((now, tokens))
                    return

                waits = [1]
                if not rpm_ok and self._events:
                    oldest = min(ts for ts, _ in self._events)
                    waits.append(max(1, int(60 - (now - oldest))))
                if not tpm_ok and self._events:
                    oldest = min(ts for ts, _ in self._events)
                    waits.append(max(1, int(60 - (now - oldest))))
                if not rpd_ok and self._day_events:
                    oldest_day = min(ts for ts, _ in self._day_events)
                    waits.append(max(1, int(86400 - (now - oldest_day))))

            time.sleep(max(waits))


class GeminiClient:
    """Wrapper around Google GenAI with separate rate limiters for LLM and embeddings."""

    def __init__(self, api_key: Optional[str] = None):
        from google import genai

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set.")

        self.client = genai.Client(api_key=key)
        self.llm_limiter = SlidingWindowLimiter(SlidingRateConfig(rpm=15, tpm=250000, rpd=500))
        self.embed_limiter = SlidingWindowLimiter(SlidingRateConfig(rpm=100, tpm=250000, rpd=1000))
        self.embed_max_request_tokens = 30000

    def generate_json(self, prompt: str, model: str = LLM_MODEL) -> Dict[str, Any]:
        tokens = _estimate_tokens(prompt)
        self.llm_limiter.acquire(tokens)

        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )

        text = ""
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if part_text:
                    text += str(part_text)
        if not text:
            raise ValueError("Gemini did not return JSON text.")
        return json.loads(text)

    def embed_texts(self, texts: List[str], model: str = EMBED_MODEL) -> List[List[float]]:
        if not texts:
            return []

        vectors: List[List[float]] = []
        batch: List[str] = []
        batch_tokens = 0

        def flush_batch(items: List[str]) -> None:
            if not items:
                return
            est_tokens = sum(_estimate_tokens(x) for x in items)
            self.embed_limiter.acquire(est_tokens)
            resp = self.client.models.embed_content(model=model, contents=items)
            embeddings = getattr(resp, "embeddings", None)
            if embeddings is None:
                raise ValueError("Embedding response missing embeddings.")

            for emb in embeddings:
                vals = getattr(emb, "values", None)
                if vals is None:
                    # SDK compatibility fallback.
                    vals = emb.get("values") if isinstance(emb, dict) else None
                if vals is None:
                    raise ValueError("Embedding response missing vector values.")
                vectors.append(list(vals))

        for txt in texts:
            tok = _estimate_tokens(txt)
            if tok > self.embed_max_request_tokens:
                txt = txt[: self.embed_max_request_tokens * 4]
                tok = _estimate_tokens(txt)

            if batch and (len(batch) >= 100 or batch_tokens + tok > self.embed_max_request_tokens):
                flush_batch(batch)
                batch = []
                batch_tokens = 0

            batch.append(txt)
            batch_tokens += tok

        flush_batch(batch)
        return vectors


class LocalEmbeddingClient:
    """Local embedding client backed by ChromaDB's free ONNX MiniLM model."""

    def __init__(self, model_name: str = LOCAL_EMBED_MODEL):
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        except ImportError as exc:
            raise ImportError(
                "ChromaDB local embedding support is required. "
                "Install it with: pip install chromadb"
            ) from exc

        self.model_name = model_name
        self.model = DefaultEmbeddingFunction()

    def embed_texts(self, texts: List[str], model: str = LOCAL_EMBED_MODEL) -> List[List[float]]:
        if not texts:
            return []
        vectors = self.model(texts)
        return [[float(value) for value in vector] for vector in vectors]


def create_embedding_client() -> Any:
    if EMBEDDING_PROVIDER == "gemini":
        return GeminiClient()
    if EMBEDDING_PROVIDER in {"local", "huggingface", "hf", "sentence-transformers"}:
        return LocalEmbeddingClient()
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={EMBEDDING_PROVIDER!r}. "
        "Use 'local' or 'gemini'."
    )


def _normalize_skill(skill: str) -> str:
    return re.sub(r"\s+", " ", skill.strip()).lower()


def _extract_years(text: str) -> Optional[int]:
    # Supports patterns like "5+ years" or "10 years".
    matches = re.findall(r"(\d{1,2})\+?\s*years", text, flags=re.IGNORECASE)
    if matches:
        return max(int(x) for x in matches)
    return None


class ResumeRAG:
    def __init__(self, persist_dir: str = "./chroma_resume_db", collection_name: str = "resume_chunks"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_client = create_embedding_client()
        self.metadata_client = (
            GeminiClient()
            if os.getenv("USE_GEMINI_METADATA", "0") == "1" and os.getenv("GEMINI_API_KEY")
            else None
        )

        self.chroma_client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def load_resumes(self, resume_dir: str = "./resumes") -> List[Dict[str, Any]]:
        files_result = list_files(resume_dir)
        if not files_result.get("success"):
            raise ValueError(files_result.get("error", "Failed to list resumes"))

        supported = {".txt", ".pdf", ".docx"}
        documents: List[Dict[str, Any]] = []

        for item in files_result.get("files", []):
            ext = item.get("extension", "").lower()
            if ext not in supported:
                continue

            file_result = read_file(item["path"])
            if not file_result.get("success"):
                continue

            documents.append(
                {
                    "path": item["path"],
                    "filename": item["name"],
                    "content": file_result.get("content", ""),
                    "file_type": file_result.get("file_type", ext.replace(".", "").upper()),
                }
            )
        return documents

    def split_sections(self, text: str) -> Dict[str, str]:
        lines = [ln.rstrip() for ln in text.splitlines()]
        sections: Dict[str, List[str]] = {}
        current = "header"
        sections[current] = []

        heading_pattern = re.compile(r"^[A-Z][A-Z\s&/]+$")

        for line in lines:
            stripped = line.strip()
            if stripped and heading_pattern.match(stripped) and len(stripped.split()) <= 5:
                current = stripped.title()
                sections.setdefault(current, [])
                continue
            sections.setdefault(current, []).append(line)

        return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}

    def chunk_sections(self, sections: Dict[str, str], max_chars: int = 1200, overlap: int = 150) -> List[Dict[str, str]]:
        chunks: List[Dict[str, str]] = []
        for section_name, section_text in sections.items():
            if len(section_text) <= max_chars:
                chunks.append({"section": section_name, "text": section_text})
                continue

            start = 0
            while start < len(section_text):
                end = min(len(section_text), start + max_chars)
                piece = section_text[start:end]
                # Try to end at a sentence boundary to keep coherence.
                if end < len(section_text):
                    last_break = max(piece.rfind(". "), piece.rfind("\n"))
                    if last_break > max_chars // 2:
                        piece = piece[: last_break + 1]
                        end = start + len(piece)

                chunks.append({"section": section_name, "text": piece.strip()})
                if end >= len(section_text):
                    break
                start = max(0, end - overlap)

        return [c for c in chunks if c["text"]]

    def extract_metadata(self, resume_text: str) -> Dict[str, Any]:
        sections = self.split_sections(resume_text)

        first_non_empty = next((ln.strip() for ln in resume_text.splitlines() if ln.strip()), "Unknown")
        name = first_non_empty.title()

        skills_raw = sections.get("Technical Skills", "")
        skill_candidates = re.split(r"[,|;]", skills_raw.replace("\n", ","))
        skills = sorted({_normalize_skill(s) for s in skill_candidates if len(s.strip()) >= 2})

        experience_years = _extract_years(resume_text)
        education_text = sections.get("Education", "")

        base = {
            "name": name,
            "skills": skills,
            "experience_years": experience_years if experience_years is not None else 0,
            "education": education_text[:300],
        }

        prompt = (
            "Extract the following fields from this resume and return strict JSON with keys: "
            "name (string), skills (array of strings), experience_years (integer), education (string). "
            "If a field is unknown, return empty string or 0.\n\n"
            f"RESUME:\n{resume_text[:12000]}"
        )

        if self.metadata_client is None:
            return base

        try:
            llm_data = self.metadata_client.generate_json(prompt)
            llm_name = str(llm_data.get("name") or "").strip()
            llm_skills = llm_data.get("skills") or []
            llm_years = llm_data.get("experience_years")
            llm_education = str(llm_data.get("education") or "").strip()

            merged_skills = sorted(
                {_normalize_skill(s) for s in skills}.union(
                    {_normalize_skill(str(s)) for s in llm_skills if str(s).strip()}
                )
            )

            return {
                "name": llm_name or base["name"],
                "skills": merged_skills,
                "experience_years": int(llm_years) if isinstance(llm_years, (int, float)) else base["experience_years"],
                "education": llm_education or base["education"],
            }
        except Exception:
            return base

    def build_index(self, resume_dir: str = "./resumes") -> Dict[str, Any]:
        docs = self.load_resumes(resume_dir)
        if not docs:
            return {"success": False, "error": "No resumes found", "indexed_chunks": 0, "resumes": 0}

        ids: List[str] = []
        embeddings_input: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        documents: List[str] = []

        for d in docs:
            metadata = self.extract_metadata(d["content"])
            sections = self.split_sections(d["content"])
            chunks = self.chunk_sections(sections)

            for idx, chunk in enumerate(chunks):
                chunk_id = f"{Path(d['filename']).stem}::{idx}"
                ids.append(chunk_id)
                embeddings_input.append(chunk["text"])
                documents.append(chunk["text"])
                metadatas.append(
                    {
                        "resume_path": d["path"],
                        "resume_filename": d["filename"],
                        "candidate_name": metadata.get("name", "Unknown"),
                        "skills": "|".join(metadata.get("skills", [])),
                        "experience_years": int(metadata.get("experience_years", 0)),
                        "education": metadata.get("education", ""),
                        "section": chunk["section"],
                        "indexed_at": datetime.utcnow().isoformat(),
                    }
                )

        vectors = self.embedding_client.embed_texts(embeddings_input)
        if len(vectors) != len(ids):
            raise ValueError("Embedding/vector count mismatch.")

        # Recreate the collection for deterministic rebuilds and to avoid
        # dimension mismatches when switching embedding providers.
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": EMBEDDING_PROVIDER,
                "embedding_model": LOCAL_EMBED_MODEL if EMBEDDING_PROVIDER != "gemini" else EMBED_MODEL,
            },
        )

        self.collection.add(
            ids=ids,
            embeddings=vectors,
            metadatas=metadatas,
            documents=documents,
        )

        return {
            "success": True,
            "resumes": len(docs),
            "indexed_chunks": len(ids),
            "persist_dir": self.persist_dir,
            "collection": self.collection_name,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ChromaDB resume index with Gemini embeddings")
    parser.add_argument("--resume-dir", default="./resumes", help="Directory containing resume files")
    parser.add_argument("--persist-dir", default="./chroma_resume_db", help="Directory for Chroma persistence")
    parser.add_argument("--collection", default="resume_chunks", help="Chroma collection name")
    args = parser.parse_args()

    rag = ResumeRAG(persist_dir=args.persist_dir, collection_name=args.collection)
    result = rag.build_index(args.resume_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
