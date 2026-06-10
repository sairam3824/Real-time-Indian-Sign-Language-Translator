from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from time import monotonic


@dataclass
class GlossBuffer:
    confidence_threshold: float = 0.8
    consecutive_frames: int = 5
    cooldown_seconds: float = 0.75
    glosses: list[str] = field(default_factory=list)
    _candidate: str | None = None
    _candidate_count: int = 0
    _last_added_at: float = 0.0

    def update(self, label: str, confidence: float) -> bool:
        if confidence < self.confidence_threshold:
            self._candidate = None
            self._candidate_count = 0
            return False

        if label == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = label
            self._candidate_count = 1

        now = monotonic()
        if (
            self._candidate_count >= self.consecutive_frames
            and (not self.glosses or self.glosses[-1] != label)
            and now - self._last_added_at >= self.cooldown_seconds
        ):
            self.glosses.append(label)
            self._last_added_at = now
            return True
        return False

    def clear(self) -> None:
        self.glosses.clear()
        self._candidate = None
        self._candidate_count = 0

    def text(self) -> str:
        return " ".join(self.glosses)


def smooth_with_mlx(
    glosses: list[str],
    model_name: str = "mlx-community/Phi-3-mini-4k-instruct-4bit",
) -> str:
    if not glosses:
        return ""
    prompt = (
        "Convert this sequence of ISL glosses into one grammatical English sentence. "
        "Preserve named letters and do not invent details.\n"
        f"Glosses: {' '.join(glosses)}\nSentence:"
    )
    command = [
        "python",
        "-m",
        "mlx_lm.generate",
        "--model",
        model_name,
        "--prompt",
        prompt,
        "--max-tokens",
        "48",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"[MLX-LM unavailable: {exc}] {' '.join(glosses)}"
    output = result.stdout.strip()
    return output.split("Sentence:")[-1].strip() if "Sentence:" in output else output


def speak(text: str) -> None:
    if text.strip():
        subprocess.Popen(["say", text])
