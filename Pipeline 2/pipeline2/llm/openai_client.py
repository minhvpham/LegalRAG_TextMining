from __future__ import annotations

import asyncio
import json
import os

from pipeline2.llm.prompts import build_answer_prompt, build_domain_prompt


class OpenAILegalClient:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_concurrency: int = 20,
    ):
        from openai import AsyncOpenAI

        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing OpenAI API key. Set environment variable {api_key_env}.")
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.sem = asyncio.Semaphore(max_concurrency)

    async def classify_domain(self, query: str, unique_laws: list[str], k_laws: int = 3) -> list[str]:
        async with self.sem:
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": build_domain_prompt(query, unique_laws, k_laws)}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                data = json.loads(response.choices[0].message.content or "{}")
            except Exception:
                return []
        predicted = data.get("predicted_laws", [])
        return predicted if isinstance(predicted, list) else []

    async def classify_domains(self, queries: list[str], unique_laws: list[str], k_laws: int = 3) -> list[list[str]]:
        if not queries:
            return []
        tasks = [self.classify_domain(query, unique_laws, k_laws) for query in queries]
        return await asyncio.gather(*tasks)

    async def generate_answer(self, query: str, question_type: str, choices: str, context: str) -> str:
        system_instruction, prompt = build_answer_prompt(query, question_type, choices, context)
        async with self.sem:
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                )
                return response.choices[0].message.content or ""
            except Exception:
                return ""

    async def generate_answers(self, requests: list[tuple[str, str, str, str]]) -> list[str]:
        if not requests:
            return []
        tasks = [self.generate_answer(query, qtype, choices, context) for query, qtype, choices, context in requests]
        return await asyncio.gather(*tasks)
