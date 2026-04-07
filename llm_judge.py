"""
LLM-as-Judge scoring for RAG generation quality.

Uses Claude to evaluate two dimensions:
  1. Faithfulness — Is the answer grounded in the retrieved context?
  2. Relevance — Does the answer actually address the question?

Each returns a score from 1-5 with a brief justification.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

import anthropic


@dataclass
class JudgeResult:
    score: int  # 1-5
    justification: str
    dimension: str  # "faithfulness" or "relevance"


FAITHFULNESS_PROMPT = """You are evaluating whether an AI-generated answer is faithful to the provided context.

Faithfulness means every claim in the answer is directly supported by the retrieved context. 
The answer should not contain information that cannot be traced back to the context.

<context>
{context}
</context>

<question>
{question}
</question>

<answer>
{answer}
</answer>

Score the faithfulness on a 1-5 scale:
  1 = Most claims are unsupported or fabricated
  2 = Multiple unsupported claims mixed with supported ones
  3 = Mostly faithful with one or two unsupported claims
  4 = Faithful with only minor extrapolations
  5 = Fully faithful — every claim is traceable to the context

Respond in JSON format only:
{{"score": <int>, "justification": "<brief explanation>"}}"""


RELEVANCE_PROMPT = """You are evaluating whether an AI-generated answer is relevant to the question asked.

Relevance means the answer directly addresses what was asked, provides the information
the user was seeking, and doesn't go off on tangents.

<question>
{question}
</question>

<answer>
{answer}
</answer>

Score the relevance on a 1-5 scale:
  1 = Completely off-topic or doesn't address the question
  2 = Tangentially related but misses the core question
  3 = Partially relevant — addresses part of the question
  4 = Relevant with minor gaps or unnecessary tangents
  5 = Directly and completely addresses the question

Respond in JSON format only:
{{"score": <int>, "justification": "<brief explanation>"}}"""


class LLMJudge:
    """Uses Claude as an evaluation judge for RAG output quality."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: Optional[str] = None):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def _call_judge(self, prompt: str) -> dict:
        """Make a single judge call and parse the JSON response."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=300,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        # Handle potential markdown wrapping
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)

    def score_faithfulness(self, question: str, context: str, answer: str) -> JudgeResult:
        """Score how faithful the answer is to the retrieved context."""
        prompt = FAITHFULNESS_PROMPT.format(
            context=context, question=question, answer=answer
        )
        result = self._call_judge(prompt)
        return JudgeResult(
            score=int(result["score"]),
            justification=result["justification"],
            dimension="faithfulness",
        )

    def score_relevance(self, question: str, answer: str) -> JudgeResult:
        """Score how relevant the answer is to the question."""
        prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
        result = self._call_judge(prompt)
        return JudgeResult(
            score=int(result["score"]),
            justification=result["justification"],
            dimension="relevance",
        )
