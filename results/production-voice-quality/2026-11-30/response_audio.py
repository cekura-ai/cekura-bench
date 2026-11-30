"""Choose complete recording VAD messages inside a validated interactive response window."""

import math


def response_spans(vad_segments, first_request, first_goodbye, recording_seconds):
    """Select native speech segments by scope, then merge complete messages.

    The opening message is outside the first-request window. Keeping actual VAD
    endpoints avoids cutting an in-progress phoneme at a transcript timestamp.
    A message already underway at caller goodbye keeps its actual speech end;
    a new closing message beginning after goodbye is excluded.
    """
    if not math.isfinite(first_request) or first_request < 0:
        raise ValueError("A validated first substantive request is required")
    if first_goodbye <= first_request or recording_seconds <= 0:
        raise ValueError("Invalid interaction or recording duration")
    messages = []
    for start, end in sorted(vad_segments):
        if not all(math.isfinite(v) for v in (start, end)) or start < 0 or end <= start:
            raise ValueError("Invalid VAD segment")
        if end > recording_seconds + 0.01:
            raise ValueError("VAD segment exceeds recording")
        end = min(end, recording_seconds)
        if not first_request <= start < first_goodbye:
            continue
        if messages and start - messages[-1][1] < 1.2:
            previous = messages[-1]
            previous[2] += max(0, end - max(start, previous[1]))
            previous[1] = max(previous[1], end)
        else:
            messages.append([start, end, end - start])
    return [[start, end] for start, end, speech in messages if speech > 0.1]
