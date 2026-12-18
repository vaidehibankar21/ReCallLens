"""Pydantic schemas for all LLM structured outputs."""

from typing import Literal

from pydantic import BaseModel, Field


class ProductInfo(BaseModel):
    brand: str | None = None
    product: str | None = None
    model: str | None = None
    date: str | None = None

    def has_critical_info(self) -> bool:
        """We need at least one of brand or product to search."""
        return bool(self.product) or bool(self.brand)


class Verdict(BaseModel):
    verdict: Literal["Affected", "Not Affected", "Needs Info"]
    evidence: str = Field(default="", description="Verbatim quote from recall notice")
    explanation: str = Field(default="", description="Clear explanation for the user")


class RetrievalGrade(BaseModel):
    relevant: bool
    reasoning: str = ""
