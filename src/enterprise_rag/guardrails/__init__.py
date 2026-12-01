"""Guardrails: fast, deterministic checks around the LLM.

  input    prompt-injection / jailbreak attempts, off-topic task requests  -> block before retrieval
  context  instructions planted inside retrieved documents (indirect injection) -> drop the chunk
  output   secrets and personal data in the answer                        -> redact, even mid-stream

All rule-based (microseconds, no extra model). Rules are explainable and testable,
but bypassable by a determined attacker: they are one layer of defence in depth,
alongside ACL pre-filtering, the grounded prompt and the relevance gate.
"""
