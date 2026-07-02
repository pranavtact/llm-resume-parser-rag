"""
Job matching engine using resume embeddings from ChromaDB.

Implements:
- Semantic search over embedded resume chunks
- Hybrid ranking (semantic + keyword)
- Must-have requirement filtering
- Match scoring and reasoning output
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import chromadb

from resume_rag import EMBED_MODEL, create_embedding_client, _normalize_skill


@dataclass
class MustHaveRequirement:
    skill: str
    min_years: int


class JobMatcher:
    def __init__(self, persist_dir: str = "./chroma_resume_db", collection_name: str = "resume_chunks"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_client = create_embedding_client()

        self.chroma_client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.chroma_client.get_collection(name=self.collection_name)

    def _extract_must_haves(self, jd: str) -> List[MustHaveRequirement]:
        reqs: List[MustHaveRequirement] = []
        for years, skill in re.findall(
            r"(\d{1,2})\+?\s*years?(?:\s+of)?\s+([a-zA-Z0-9+.#\-/ ]{2,40})",
            jd,
            flags=re.IGNORECASE,
        ):
            skill = re.split(
                r"\b(?:experience|development|engineering|with|and|plus|including|using|knowledge)\b|[,.;]",
                skill,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cleaned = re.sub(
                r"\b(in|hands-on)\b",
                "",
                skill,
                flags=re.IGNORECASE,
            )
            cleaned = _normalize_skill(cleaned)
            if cleaned:
                reqs.append(MustHaveRequirement(skill=cleaned, min_years=int(years)))
        return reqs

    def _extract_critical_keywords(self, jd: str) -> List[str]:
        base = re.findall(r"\b[A-Za-z][A-Za-z0-9+.#\-/]{1,20}\b", jd)
        ignore = {
            "years",
            "experience",
            "required",
            "must",
            "have",
            "the",
            "and",
            "with",
            "for",
            "role",
            "team",
            "plus",
            "good",
            "strong",
            "work",
            "ability",
        }
        uniq = []
        seen = set()
        for token in base:
            t = token.lower()
            if t in ignore or len(t) < 3:
                continue
            if t not in seen:
                uniq.append(t)
                seen.add(t)
        return uniq[:30]

    def _semantic_similarity(self, distance: float) -> float:
        # Chroma cosine distance -> similarity in [0,1].
        return max(0.0, min(1.0, 1.0 - float(distance)))

    def _keyword_score(self, jd_keywords: List[str], candidate_blob: str) -> Tuple[float, List[str]]:
        if not jd_keywords:
            return 0.0, []

        text = candidate_blob.lower()
        matched = [kw for kw in jd_keywords if kw in text]
        return len(matched) / len(jd_keywords), matched

    def _passes_must_haves(
        self,
        must_haves: List[MustHaveRequirement],
        candidate_skills: List[str],
        experience_years: int,
    ) -> bool:
        skills_blob = " ".join(candidate_skills)
        for req in must_haves:
            if req.skill not in skills_blob:
                return False
            if experience_years < req.min_years:
                return False
        return True

    def match(self, job_description: str, top_k: int = 10) -> Dict[str, Any]:
        query_vector = self.embedding_client.embed_texts([job_description], model=EMBED_MODEL)[0]

        raw = self.collection.query(
            query_embeddings=[query_vector],
            n_results=max(top_k * 5, 25),
            include=["metadatas", "documents", "distances"],
        )

        metadatas = (raw.get("metadatas") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        critical_keywords = self._extract_critical_keywords(job_description)
        must_haves = self._extract_must_haves(job_description)

        by_resume: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "candidate_name": "Unknown",
                "resume_path": "",
                "skills": set(),
                "experience_years": 0,
                "semantic_scores": [],
                "keyword_hits": set(),
                "relevant_excerpts": [],
                "matched_sections": set(),
            }
        )

        for md, doc, dist in zip(metadatas, documents, distances):
            if not md:
                continue
            resume_path = md.get("resume_path", "")
            candidate = by_resume[resume_path]
            candidate["resume_path"] = resume_path
            candidate["candidate_name"] = md.get("candidate_name", "Unknown")
            candidate["experience_years"] = max(candidate["experience_years"], int(md.get("experience_years", 0)))
            section = md.get("section", "")
            if section:
                candidate["matched_sections"].add(section)

            raw_skills = md.get("skills", "")
            for s in str(raw_skills).split("|"):
                s = s.strip()
                if s:
                    candidate["skills"].add(s)

            sim = self._semantic_similarity(dist)
            candidate["semantic_scores"].append(sim)

            blob = f"{doc}\n{' '.join(candidate['skills'])}"
            _, matched_keywords = self._keyword_score(critical_keywords, blob)
            candidate["keyword_hits"].update(matched_keywords)

            if len(candidate["relevant_excerpts"]) < 3 and isinstance(doc, str):
                candidate["relevant_excerpts"].append(doc[:280].strip())

        ranked: List[Dict[str, Any]] = []
        for _, data in by_resume.items():
            skills_list = sorted(data["skills"])
            must_have_ok = self._passes_must_haves(must_haves, skills_list, data["experience_years"])
            if must_haves and not must_have_ok:
                continue

            semantic = max(data["semantic_scores"]) if data["semantic_scores"] else 0.0
            keyword = (
                len(data["keyword_hits"]) / max(1, len(critical_keywords))
                if critical_keywords
                else 0.0
            )

            combined = 0.7 * semantic + 0.3 * keyword
            match_score = int(round(max(0.0, min(1.0, combined)) * 100))

            matched_skills = [kw for kw in critical_keywords if kw in data["keyword_hits"]][:10]
            sections = sorted(data["matched_sections"])
            section_summary = ", ".join(sections[:4]) if sections else "multiple sections"

            reasoning = (
                f"Semantic similarity is high across {section_summary}; "
                f"keyword overlap includes {', '.join(matched_skills[:5]) or 'core role terms'}. "
                f"Estimated experience: {data['experience_years']} years."
            )

            ranked.append(
                {
                    "candidate_name": data["candidate_name"],
                    "resume_path": data["resume_path"],
                    "match_score": match_score,
                    "matched_skills": matched_skills,
                    "relevant_excerpts": data["relevant_excerpts"],
                    "reasoning": reasoning,
                    "_semantic": semantic,
                    "_keyword": keyword,
                }
            )

        ranked.sort(key=lambda x: (x["match_score"], x["_semantic"], x["_keyword"]), reverse=True)
        top = ranked[:top_k]

        # Hide internal fields.
        for item in top:
            item.pop("_semantic", None)
            item.pop("_keyword", None)

        return {
            "job_description": job_description,
            "top_matches": top,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid semantic + keyword job matcher")
    parser.add_argument("--jd", required=True, help="Job description text")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top candidates")
    parser.add_argument("--persist-dir", default="./chroma_resume_db", help="Chroma persistence path")
    parser.add_argument("--collection", default="resume_chunks", help="Chroma collection name")
    args = parser.parse_args()

    matcher = JobMatcher(persist_dir=args.persist_dir, collection_name=args.collection)
    result = matcher.match(args.jd, top_k=args.top_k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
