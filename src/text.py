def clip_dialogue(text: str, head: int = 1500, tail: int = 2500) -> str:
    """Keep the farmer's opening message and the latest turns; drop the middle of long threads."""
    if len(text) <= head + tail:
        return text
    return text[:head] + "\n[... earlier turns omitted ...]\n" + text[-tail:]
