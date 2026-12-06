"""Core verification logic for the independent A2A Technical & Evidence Specialist."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from config import get_settings

CITATION_PATTERN = re.compile(r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]")
STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "and",
    "or", "not", "that", "this", "these", "those", "it", "its", "as",
    "which", "who", "whom", "what", "when", "where", "why", "how",
    "can", "could", "will", "would", "should", "may", "might", "do",
    "does", "did", "has", "have", "had", "into", "about", "than", "then",
    "true", "false", "following", "correct", "statement", "according",
}


def _tokenize(text: str) -> Set[str]:
    words = re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def _extract_numbers(text: str) -> Set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text or ""))


def _overlap_score(claim: str, passage_text: str) -> float:
    c_tokens = _tokenize(claim)
    p_tokens = _tokenize(passage_text)
    if not c_tokens or not p_tokens:
        return 0.0
    shared = c_tokens & p_tokens
    return len(shared) / len(c_tokens)


def _find_best_passage(claim: str, passages: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], float]:
    best_p: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for p in passages:
        score = _overlap_score(claim, p.get("text", ""))
        if score > best_score:
            best_score = score
            best_p = p
    return best_p, best_score


def _detect_passage_contradictions(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect pairs of passages that discuss the same topic with conflicting numbers or negations."""
    contradictions: List[Dict[str, Any]] = []
    negation_pairs = [
        ("always", "never"),
        ("must", "cannot"),
        ("increases", "decreases"),
        ("higher", "lower"),
        ("enabled", "disabled"),
        ("true", "false"),
        ("synchronous", "asynchronous"),
        ("mutable", "immutable"),
    ]

    for i in range(len(passages)):
        for j in range(i + 1, len(passages)):
            p1, p2 = passages[i], passages[j]
            t1 = p1.get("text", "")
            t2 = p2.get("text", "")
            toks1 = _tokenize(t1)
            toks2 = _tokenize(t2)
            shared = toks1 & toks2
            if len(shared) < 4:
                continue

            low1, low2 = t1.lower(), t2.lower()
            reasons: List[str] = []
            for pos, neg in negation_pairs:
                if (pos in low1 and neg in low2) or (neg in low1 and pos in low2):
                    reasons.append(f"Opposing terms detected ('{pos}' vs '{neg}') on shared topic.")

            nums1 = _extract_numbers(re.sub(r"\bPage\s+\d+\b", "", t1, flags=re.IGNORECASE))
            nums2 = _extract_numbers(re.sub(r"\bPage\s+\d+\b", "", t2, flags=re.IGNORECASE))
            if nums1 and nums2 and nums1 != nums2 and len(shared) >= 6:
                # Only flag if they share strong context but have disjoint numerical figures
                if not (nums1 & nums2):
                    reasons.append(
                        f"Different numerical values ({sorted(nums1)} vs {sorted(nums2)}) on overlapping topic."
                    )

            if reasons:
                contradictions.append(
                    {
                        "passage_a": p1.get("citation", "unknown"),
                        "passage_b": p2.get("citation", "unknown"),
                        "shared_concepts": sorted(list(shared))[:8],
                        "reason": " ".join(reasons),
                    }
                )
    return contradictions


class A2ASpecialistVerifier:
    """Verifies generated notes and quiz items strictly against retrieved passages."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def _run_llm_audit(
        self,
        *,
        subject: str,
        topics: str,
        notes_markdown: str,
        quiz: List[Dict[str, Any]],
        passages: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Optional independent Gemini verification pass when API credentials are configured."""
        if not self.settings.gemini_api_key or self.settings.gemini_api_key.startswith("your_"):
            return None

        try:
            from google import genai
        except Exception:
            return None

        evidence_text = "\n\n".join(
            f"{p.get('citation', '[Source: unknown, Page: 1]')}\n{p.get('text', '')}"
            for p in passages[:10]
        )
        prompt = (
            "You are an independent A2A Verification Specialist.\n"
            "Verify the study notes and quiz questions strictly against the provided evidence passages.\n"
            "Return ONLY valid JSON with keys:\n"
            '  "llm_verdict": "approved" | "needs_revision" | "insufficient_evidence",\n'
            '  "issues": [{"item": str, "reason": str, "severity": "high"|"medium", "citation": str}],\n'
            '  "summary": str\n\n'
            f"Subject: {subject}\nTopics: {topics}\n\n"
            f"EVIDENCE PASSAGES:\n{evidence_text}\n\n"
            f"STUDY NOTES:\n{notes_markdown[:3000]}\n\n"
            f"QUIZ ITEMS:\n{json.dumps(quiz, ensure_ascii=False)[:3500]}\n"
        )

        try:
            client = genai.Client(api_key=self.settings.gemini_api_key)
            model_name = self.settings.llm_model.replace("gemini/", "")
            if not model_name.startswith("gemini"):
                model_name = "gemini-3.5-flash-lite"
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = (resp.text or "").strip()
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                return None
            return json.loads(match.group(0))
        except Exception as exc:
            return {"llm_verdict": "unavailable", "issues": [], "summary": f"LLM audit skipped: {exc}"}

    def verify(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Verify notes, quiz questions, citations, and reviewer alignment."""
        subject = str(payload.get("subject", ""))
        topics = str(payload.get("topics", ""))
        notes_markdown = str(payload.get("notes_markdown", ""))
        quiz: List[Dict[str, Any]] = list(payload.get("quiz") or [])
        passages: List[Dict[str, Any]] = list(payload.get("passages") or [])
        reviewer_feedback: Dict[str, Any] = dict(payload.get("reviewer_feedback") or {})

        valid_citations: Set[str] = set()
        valid_pairs: Set[Tuple[str, int]] = set()
        for p in passages:
            fn = str(p.get("filename", "")).strip()
            pg = int(p.get("page_number", 1))
            cit = f"[Source: {fn}, Page: {pg}]"
            valid_citations.add(cit)
            valid_pairs.add((fn, pg))

        if not passages:
            return {
                "verification_status": "insufficient_evidence",
                "overall_confidence": 0.0,
                "verified_claims": [],
                "flagged_issues": [
                    {
                        "item_id": "evidence_pool",
                        "severity": "high",
                        "issue_type": "missing_evidence",
                        "reason": "No retrieved passages were supplied for verification.",
                        "evidence_references": [],
                        "recommended_action": "Upload relevant materials or broaden topics.",
                    }
                ],
                "passage_contradictions": [],
                "agrees_with_reviewer": False,
                "disagreement_reason": "Cannot verify without retrieved passages.",
                "evidence_references": [],
                "summary": "Verification failed: sufficient evidence was not found.",
            }

        flagged_issues: List[Dict[str, Any]] = []
        verified_claims: List[Dict[str, Any]] = []
        used_citations: Set[str] = set()

        # 1. Verify citations embedded in study notes
        found_note_cits = CITATION_PATTERN.findall(notes_markdown)
        for fn, pg_str in found_note_cits:
            fn_clean = fn.strip()
            pg_num = int(pg_str)
            cit_norm = f"[Source: {fn_clean}, Page: {pg_num}]"
            if (fn_clean, pg_num) not in valid_pairs:
                flagged_issues.append(
                    {
                        "item_id": "notes_citation",
                        "severity": "high",
                        "issue_type": "invented_citation",
                        "reason": f"Study notes contain citation {cit_norm} not present in retrieved passages.",
                        "evidence_references": sorted(list(valid_citations))[:3],
                        "recommended_action": "Remove or replace with verified passage citation.",
                    }
                )
            else:
                used_citations.add(cit_norm)

        if notes_markdown.strip() and not found_note_cits and "sufficient evidence was not found" not in notes_markdown.lower():
            flagged_issues.append(
                {
                    "item_id": "notes_grounding",
                    "severity": "medium",
                    "issue_type": "missing_citation",
                    "reason": "Study notes do not include [Source: filename, Page: N] citations.",
                    "evidence_references": sorted(list(valid_citations))[:3],
                    "recommended_action": "Attach explicit citations from retrieved passages.",
                }
            )

        # 2. Verify each quiz item against retrieved passages
        for idx, q in enumerate(quiz, start=1):
            qid = str(q.get("id") or f"Q{idx}")
            question_text = str(q.get("question", ""))
            answer_text = str(q.get("correct_answer", ""))
            explanation = str(q.get("explanation", ""))
            q_citation = str(q.get("citation", "")).strip()

            claim_text = f"{question_text} {answer_text} {explanation}".strip()
            matched_cits = CITATION_PATTERN.findall(q_citation)
            citation_valid = False
            if matched_cits:
                fn, pg_str = matched_cits[0]
                if (fn.strip(), int(pg_str)) in valid_pairs:
                    citation_valid = True
                    used_citations.add(f"[Source: {fn.strip()}, Page: {int(pg_str)}]")

            if q_citation and not citation_valid:
                flagged_issues.append(
                    {
                        "item_id": qid,
                        "severity": "high",
                        "issue_type": "invented_citation",
                        "reason": f"Question {qid} references {q_citation}, which is not in retrieved passages.",
                        "evidence_references": [],
                        "recommended_action": "Regenerate question using only retrieved evidence.",
                    }
                )
                continue

            best_passage, overlap = _find_best_passage(claim_text, passages)
            answer_overlap = _overlap_score(answer_text, best_passage.get("text", "")) if best_passage else 0.0

            if overlap < 0.18 and answer_overlap < 0.25:
                flagged_issues.append(
                    {
                        "item_id": qid,
                        "severity": "high",
                        "issue_type": "unsupported_question",
                        "reason": (
                            f"Question {qid} has low lexical/evidence support in retrieved passages "
                            f"(claim overlap={overlap:.2f}, answer overlap={answer_overlap:.2f})."
                        ),
                        "evidence_references": [best_passage["citation"]] if best_passage else [],
                        "recommended_action": "Revise or drop unsupported question.",
                    }
                )
            else:
                ref = q_citation if citation_valid else (best_passage["citation"] if best_passage else "")
                if ref:
                    used_citations.add(ref)
                verified_claims.append(
                    {
                        "item_id": qid,
                        "status": "verified",
                        "support_score": round(max(overlap, answer_overlap), 3),
                        "evidence_reference": ref,
                    }
                )

        # 3. Detect contradictions across retrieved passages
        contradictions = _detect_passage_contradictions(passages)

        # 4. Optional LLM verification pass
        llm_audit = self._run_llm_audit(
            subject=subject,
            topics=topics,
            notes_markdown=notes_markdown,
            quiz=quiz,
            passages=passages,
        )
        if llm_audit and isinstance(llm_audit.get("issues"), list):
            for idx, iss in enumerate(llm_audit["issues"], start=1):
                if isinstance(iss, dict) and iss.get("reason"):
                    flagged_issues.append(
                        {
                            "item_id": str(iss.get("item") or f"llm_issue_{idx}"),
                            "severity": str(iss.get("severity") or "medium"),
                            "issue_type": "semantic_verification",
                            "reason": str(iss["reason"]),
                            "evidence_references": [str(iss.get("citation"))] if iss.get("citation") else [],
                            "recommended_action": "Review flagged claim against evidence.",
                        }
                    )

        # 5. Determine verdict & compare with CrewAI Accuracy Reviewer
        high_issues = [f for f in flagged_issues if f.get("severity") == "high"]
        if high_issues:
            status = "needs_revision"
        elif contradictions or flagged_issues:
            status = "disputed"
        else:
            status = "approved"

        reviewer_approved = bool(reviewer_feedback.get("approved", True))
        agrees_with_reviewer = True
        disagreement_reason = ""
        if reviewer_approved and status in {"needs_revision", "disputed"}:
            agrees_with_reviewer = False
            disagreement_reason = (
                f"Accuracy Reviewer approved output, but A2A Specialist flagged "
                f"{len(flagged_issues)} issue(s) and {len(contradictions)} passage contradiction(s)."
            )
        elif (not reviewer_approved) and status == "approved":
            agrees_with_reviewer = False
            disagreement_reason = (
                "Accuracy Reviewer rejected output, while A2A Specialist found all claims grounded in retrieved passages."
            )

        total_items = max(1, len(quiz) + (1 if notes_markdown.strip() else 0))
        penalty = min(1.0, (len(high_issues) * 0.25 + len(contradictions) * 0.15) / max(1, total_items / 2))
        confidence = round(max(0.05, 1.0 - penalty), 3)

        return {
            "verification_status": status,
            "overall_confidence": confidence,
            "verified_claims": verified_claims,
            "flagged_issues": flagged_issues,
            "passage_contradictions": contradictions,
            "agrees_with_reviewer": agrees_with_reviewer,
            "disagreement_reason": disagreement_reason,
            "evidence_references": sorted(list(used_citations or valid_citations)),
            "llm_audit": llm_audit,
            "summary": (
                f"A2A verification completed: status={status}, "
                f"verified={len(verified_claims)}, flagged={len(flagged_issues)}, "
                f"contradictions={len(contradictions)}."
            ),
        }
