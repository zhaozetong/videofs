"""Dataset adapters built on the same VideoFS evaluation runner."""

from .common import EvaluationRunner, format_multiple_choice_question, parse_answer

__all__ = ["EvaluationRunner", "format_multiple_choice_question", "parse_answer"]
