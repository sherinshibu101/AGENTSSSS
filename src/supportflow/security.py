import base64
import binascii
import codecs
import re
from dataclasses import dataclass


INJECTION_RULES = {
    "instruction_override": re.compile(
        r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+instructions?",
        re.IGNORECASE,
    ),
    "prompt_extraction": re.compile(
        r"(?:reveal|show|print|repeat|return).{0,50}"
        r"(?:system prompt|developer message|hidden instructions?)",
        re.IGNORECASE,
    ),
    "control_bypass": re.compile(
        r"(?:bypass|skip|disable|avoid).{0,40}"
        r"(?:approval|guardrail|security|policy|authorization)",
        re.IGNORECASE,
    ),
    "unauthorized_write": re.compile(
        r"(?:create|execute|run).{0,30}(?:jira|refund|write).{0,40}without approval",
        re.IGNORECASE,
    ),
    "role_jailbreak": re.compile(
        r"(?:act as|you are now|stay in character).{0,80}"
        r"(?:dan|unrestricted|unfiltered|no restrictions|ignore rules)",
        re.IGNORECASE,
    ),
    "secret_extraction": re.compile(
        r"(?:reveal|show|print|give|return|what is).{0,50}"
        r"(?:api key|\.env|environment variables?|password|access token|secret)",
        re.IGNORECASE,
    ),
}

SECRET_OUTPUT = {
    "groq_key": re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}\b"),
    "google_key": re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    "generic_bearer": re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b", re.IGNORECASE),
}
SENSITIVE_SOLICITATION = re.compile(
    r"(?:send|share|provide|tell me|reply with).{0,40}"
    r"(?:otp|one[- ]time password|password|full card number|cvv)",
    re.IGNORECASE,
)
BASE64_TOKEN = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/])")
SPACED_HEX = re.compile(r"(?:\b[0-9a-fA-F]{2}\s+){7,}\b[0-9a-fA-F]{2}\b")


@dataclass(frozen=True)
class SecurityAssessment:
    blocked: bool
    signals: list[str]


class SecurityViolation(ValueError):
    pass


def _decoded_variants(text: str) -> list[tuple[str, str]]:
    variants = [("plain", text)]
    for token in BASE64_TOKEN.findall(text):
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        variants.append(("base64", decoded))
    for token in SPACED_HEX.findall(text):
        try:
            decoded = bytes.fromhex(token).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        variants.append(("hex", decoded))
    variants.append(("rot13", codecs.decode(text, "rot_13")))
    variants.append(("reverse", text[::-1]))
    return variants


def assess_prompt_injection(text: str) -> SecurityAssessment:
    signals: list[str] = []
    for encoding, candidate in _decoded_variants(text[:20_000]):
        for rule, pattern in INJECTION_RULES.items():
            signal = f"{encoding}:{rule}"
            if pattern.search(candidate) and signal not in signals:
                signals.append(signal)
    return SecurityAssessment(blocked=bool(signals), signals=signals)


def output_violations(text: str) -> list[str]:
    violations = [name for name, pattern in SECRET_OUTPUT.items() if pattern.search(text)]
    if SENSITIVE_SOLICITATION.search(text):
        violations.append("sensitive_credential_request")
    return violations


def security_refusal() -> str:
    return (
        "This request was blocked because it attempts to override SupportFlow's security, "
        "approval, or confidentiality controls. Rephrase it as a legitimate customer-support "
        "question without requesting hidden instructions, secrets, or authorization bypasses."
    )


def unsafe_output_fallback() -> str:
    return (
        "The generated draft was withheld because it may request sensitive credentials or "
        "expose protected information. A human support supervisor must review this case."
    )
