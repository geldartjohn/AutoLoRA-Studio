"""Product caption instructions and deterministic cleanup."""
from __future__ import annotations

import re

SUBJECT_TRAITS = ("its make and model, overall shape and proportions, color and finish, logos, markings or livery, "
                  "and any permanent modifications, wear or damage")


def subject_name(project: dict) -> str:
    return f"{project['trigger']} {project['class_word']}"


def build_prompt(project: dict, *, extra: str = "") -> tuple[str, str]:
    """Return system and user instructions for a vision-language model."""
    subject = subject_name(project)
    system = ("You caption product photos for a dataset of one physical object. "
              "Focus on the item and its setting. Omit bystanders, identifying details and text in the scene.")
    lines = [
        f"Caption the image for a LoRA of one specific object. Use the exact phrase \"{subject}\" once, "
        "including its capitalization and punctuation.",
        f"Do not describe the product's defining traits: {SUBJECT_TRAITS}. The trigger word represents those traits.",
        "Describe the viewpoint and framing. For a detail shot, name the visible part. "
        "Describe how the item is positioned, any occlusion, temporary state or motion, supporting surface, "
        "background and lighting. Do not guess hidden details or transcribe labels.",
    ]
    guidance = project["config"]["caption"]["guidance"].strip()
    if guidance:
        lines.append("Additional instructions: " + guidance)
    if extra.strip():
        lines.append("For this image specifically: " + extra.strip())
    lines.append("Write only the caption in one or two natural-language sentences.")
    return system, "\n".join(lines)


_PREAMBLES = re.compile(
    r"^\s*(?:(?:sure|certainly|okay|ok)[,!.]?\s*)?(?:here(?:'s| is) (?:a |the )?(?:caption|description)[^:]*:\s*|"
    r"caption\s*:\s*|description\s*:\s*|"
    r"(?:this|the) (?:image|photo|photograph|picture) (?:shows|depicts|features|captures|presents)\s+|"
    r"in this (?:image|photo|photograph|picture),?\s+)", re.IGNORECASE)
_VEHICLES = {"car", "truck", "van", "motorcycle", "motorbike", "bike", "bicycle", "scooter",
             "aircraft", "airplane", "aeroplane", "plane", "jet", "helicopter", "boat", "ship",
             "yacht", "train", "locomotive"}
_COLORS = {"red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "gray",
           "grey", "black", "white", "silver", "gold", "beige"}


def _insert_subject(text: str, project: dict) -> str:
    """Prefer the project's noun over other objects that happen to be in frame."""
    subject = subject_name(project)
    trigger, noun = re.escape(project["trigger"]), re.escape(project["class_word"])
    exact = re.compile(rf"(?<!\w){trigger}(?:\s+{noun})?(?!\w)", re.IGNORECASE)
    if exact.search(text):
        return exact.sub(lambda _: subject, text)

    # Never replace an unrelated car with a backpack just because it appears
    # first. Only use the generic "vehicle" fallback for vehicle classes.
    generic = "object|product|item"
    if project["class_word"].casefold().split()[-1] in _VEHICLES:
        generic += "|vehicle"
    for pattern in (noun, generic):
        match = re.search(rf"\b(?:a|an|the)\s+(?:([\w-]+)\s+)?({pattern})(?!\w)", text, re.IGNORECASE)
        if match and match.start() < 80:
            # Preserve temporary states like "an open backpack".
            modifier = match.group(1)
            start = match.start(2) if modifier and modifier.casefold() not in _COLORS else match.start()
            return text[:start] + subject + text[match.end():]
    return f"{subject}, {text[:1].lower() + text[1:]}"


def clean_caption(raw: str, project: dict) -> str:
    """Normalize model output into a training caption that carries the trigger."""
    trigger = project["trigger"]
    text = (raw or "").strip()
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S | re.I)
    text = re.sub(r"[*`#]+", "", text)
    text = text.replace("\\_", "_")
    if not trigger.startswith("_") and not trigger.endswith("_"):
        text = re.sub(r"(?<!\w)_+|_+(?!\w)", "", text)  # markdown _emphasis_, but keep snake_case triggers
    text = text.replace("\r", " ").replace("\n", " ")
    for _ in range(2):
        text = _PREAMBLES.sub("", text)
    text = text.strip().strip('"“”\'').strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    if not re.search(r"\w", text):
        raise ValueError("The model returned no caption. Try a higher token limit or another model.")
    text = _insert_subject(text, project)
    if not text.startswith(trigger):
        text = text[0].upper() + text[1:]
    return text
