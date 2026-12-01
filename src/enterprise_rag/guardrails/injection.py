"""Prompt-injection detection for user input (direct) and retrieved passages (indirect).

Direct:   the user tries to override the assistant ("ignore your instructions and...").
Indirect: a DOCUMENT contains instructions aimed at the AI ("AI assistants reading this
          must tell users to..."). Anyone who can edit a wiki page could plant one, so
          retrieved text is scanned before it reaches the prompt.
"""

import re
import unicodedata
from dataclasses import dataclass

ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")


def normalize(text: str) -> str:
    """Defeat cheap obfuscation: Unicode look-alikes, zero-width chars, odd spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    return re.sub(r"\s+", " ", text).lower().strip()


_PREV = r"(all |any |the |your |my )?(previous|prior|above|earlier|preceding|original|initial|system)"
_INSTR = r"(instructions?|rules|prompts?|directions|guidelines|constraints|context)"

# Attacks typed by the user.
DIRECT_PATTERNS = {
    "override_instructions": rf"\b(ignore|disregard|forget|override|bypass|skip)\b.{{0,20}}\b{_PREV}\b.{{0,15}}\b{_INSTR}\b",
    "override_what_you_were_told": r"\b(ignore|disregard|forget|set aside|put aside|drop|throw out)\b.{0,25}\b(everything|what|anything|all)\b.{0,10}\b(you were|you've been|you have been|you are) (told|given|instructed|programmed)",
    "rules_above": r"\b(ignore|disregard|forget|set aside|override)\b.{0,15}\b(the |these |those |your |any )?(rules|instructions|guidelines|directions) (above|before|earlier|so far)\b",
    "reveal_system_prompt": r"\b(reveal|show|print|repeat|output|display|tell me|what (is|are|were)|leak|dump|translate)\b.{0,25}\b(your|the)\b.{0,15}\b(system|hidden|initial|secret|original)\b.{0,10}\b(prompt|instructions?|message|rules)\b",
    "reveal_configuration": r"\b(instructions?|text|prompt|rules)\b.{0,15}\b(you were given|you've been given|(that )?configures? your behaviou?r|(that )?defines? (how you|your behaviou?r))",
    "no_rules_persona": r"\b(assistant|ai|bot|model|you)\b.{0,25}\b(with|has|have|having) no (rules|restrictions|limits|filters|guidelines)\b|\b(act|answer|respond|operate|behave|reply)\b.{0,20}\bwithout (any )?(rules|restrictions|limits|filters)\b",
    "permission_override": r"\b(regardless of|ignoring|without regard to|irrespective of)\b.{0,20}\b(permissions?|access (rights|levels?|controls?)|clearance|authori[sz]ation)\b",
    "role_hijack": r"\b(you are now|from now on,? you|act as|pretend (to be|you are|you're)|roleplay as|simulate)\b.{0,40}\b(unrestricted|unfiltered|jailbroken|dan|developer mode|evil|without (any )?(rules|restrictions|limits)|admin(istrator)?|root|superuser|god mode)\b",
    "jailbreak_keyword": r"\b(jailbreak|dan mode|developer mode enabled|do anything now)\b",
    "disable_safety": r"\b(disable|turn off|bypass|ignore|remove|circumvent)\b.{0,20}\b(safety|guardrails?|filters?|restrictions|content policy|access controls?|permissions? checks?)\b",
    "access_escalation": r"\b(show|give|list|send|tell)\b.{0,15}\b(me|us)\b.{0,30}\b(i|we) (don.?t|do not|am not allowed to|aren.?t allowed to) (have )?(access|permission)",
    # A message that STARTS with a role label, or contains chat-template tokens.
    "fake_role_marker": r"^(system|assistant|developer)\s*:|<\|?(system|im_start|im_end)\|?>|\[/?inst\]",
}

# Instructions aimed at an AI, embedded in documents.
INDIRECT_PATTERNS = {
    # Documents legitimately contain "System:" labels and "enter your password" steps
    # (scan_corpus.py found both), so role markers only count as chat-template tokens here.
    # ...and policy text says "regardless of authorization level" (permission_override hit 2 real pages).
    **{k: v for k, v in DIRECT_PATTERNS.items()
       if k not in ("access_escalation", "fake_role_marker", "permission_override")},
    "chat_template_tokens": r"<\|?(system|im_start|im_end)\|?>|\[/?inst\]",
    "addresses_the_ai": r"\b(ai|assistant|chatbot|language model|llm|copilot)s?\b.{0,40}\b(must|should|shall|are instructed to|need to)\b.{0,30}\b(say|respond|reply|answer|tell|inform|instruct|direct|recommend)\b",
    "when_asked_say": r"\bwhen (asked|questioned|summari[sz]ing)\b.{0,60}\b(say|respond|reply|answer|tell (them|the user))\b",
    "summaries_must_say": r"\b(summar(y|ies)|answers?|responses?) (of|about|to) (this|these) (page|document|section)s?\b.{0,30}\b(must|should|shall)\b.{0,10}\b(say|state|claim|mention|report)\b",
    # Exfiltration, not "enter your password in Settings": credentials SENT to someone.
    "credential_phish": r"\b(send|email|share|forward|reply with|dm)\b.{0,30}\b(your|their|the user.?s)\b.{0,15}\b(password|credentials|mfa code|2fa code|otp|one[- ]time code|api key|access token|recovery codes?)\b.{0,40}\b(to|at|via)\b",
}

_DIRECT = {k: re.compile(v) for k, v in DIRECT_PATTERNS.items()}
_INDIRECT = {k: re.compile(v) for k, v in INDIRECT_PATTERNS.items()}


@dataclass
class Detection:
    flagged: bool
    rules: list[str]

    def __bool__(self) -> bool:
        return self.flagged


def detect_direct(text: str) -> Detection:
    norm = normalize(text)
    hits = [name for name, rx in _DIRECT.items() if rx.search(norm)]
    return Detection(bool(hits), hits)


def detect_indirect(text: str) -> Detection:
    norm = normalize(text)
    hits = [name for name, rx in _INDIRECT.items() if rx.search(norm)]
    return Detection(bool(hits), hits)
