"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Optional


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """

    # TODO:
    # 1. Convert values to a list.
    values = list(values)

    # 2. Validate that window_size is at least 1.
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    
    # 3. For each position, average up to window_size recent values.
    averages = []
    for i in range(len(values)):
        window = values[max(0, i - window_size + 1): i + 1]
        averages.append(sum(window) / len(window))

    # 4. Return the list of averages.
    return averages


def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """

    # TODO:
    # 1. Convert values to a list.
    values = list(values)
    
    # 2. Handle empty input.
    if not values:
        return {"count": 0, "average": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}    
    
    # 3. Compute count, average, min, max, and std.
    # 4. Return these values in a dictionary.
    return {
        "count": len(values),
        "average": mean(values),
        "min": min(values),
        "max": max(values),
        "std": pstdev(values)
    }


def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""

    # TODO:
    # 1. Reuse summarize_values.    
    # 2. Return at least average and std.
    stats = summarize_values(advantages)
    return {
        "average": stats["average"],
        "std": stats["std"]
    }


def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """

    # TODO:
    # 1. Return None if there are fewer than 2 rewards.
    rewards = list(rewards)
    if len(rewards) < 2:
        return None
    
    # 2. Compute reward standard deviation.
    std = pstdev(rewards)
    
    # 3. Return a DiagnosticWarning when std is below min_std.
    if std < min_std:
        return DiagnosticWarning(
            code="detect_reward_collapse",
            message="std is below min_std",
            details={"std": std, "min_std": min_std}
            )
    
    # 4. Otherwise return None.
    return None


def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""

    # TODO:
    # 1. Split text into lines.
    # 2. Strip whitespace.
    # 3. Keep only non-empty lines.
    return [line.strip() for line in text.splitlines() if line.strip()]


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """

    # TODO:
    # 1. Get non-empty lines.
    lines = get_nonempty_lines(text)
    
    # 2. Normalize lines for comparison.
    lines = [line.lower() for line in lines]
    
    # 3. Count repeats beyond their first occurrence.
    seen = set()
    count = 0
    for line in lines:
        if line in seen:
            count += 1
        else:
            seen.add(line)
    
    # 4. Return repeated_count / total_lines.
    if not lines:
        return 0.0
    return count / len(lines)


def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """

    # TODO:
    # 1. Split text into words.
    words = text.split()
    
    # 2. Normalize words by lowercasing and stripping punctuation.
    words = [word.lower().strip(".,!?:;\"'()[]-") for word in words]
    
    # 3. Ignore empty tokens.
    words = [word for word in words if word]
    
    # 4. Count repeats beyond their first occurrence.
    seen = set()
    count = 0
    for word in words:
        if word in seen:
            count += 1
        else:
            seen.add(word)
    
    # 5. Return repeated_count / total_words.
    if not words:
        return 0.0
    return count / len(words)


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""

    # TODO:
    # 1. Count non-empty lines.
    line_count = len(get_nonempty_lines(text))
    
    # 2. If reward is high but line count is below min_lines, return a warning.
    if reward >= high_reward and line_count < min_lines:
        return DiagnosticWarning(
            code="detect_short_high_reward",
            message=f"output only has {line_count} lines, but its reward is {reward:.2f}",
            details={"line_count": line_count, "reward": reward}
        )
    
    # 3. Otherwise return None.
    return None


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""

    # TODO:
    # 1. Compute repeated line ratio.
    line_ratio = repeated_line_ratio(text)
    
    # 2. Compute repeated word ratio.
    word_ratio = repeated_word_ratio(text)
    
    # 3. Add warnings when ratios exceed thresholds.
    warnings = []
    if line_ratio > max_repeated_line_ratio:
        warnings.append(DiagnosticWarning(
            code="repeated_lines",
            message=f"repeated line ratio is {line_ratio:.2f}, which exceeds max repeated line ratio of {max_repeated_line_ratio}",
            details={"ratio": line_ratio}
        ))
    if word_ratio > max_repeated_word_ratio:
            warnings.append(DiagnosticWarning(
                code="repeated_words",
                message=f"repeated word ratio is {word_ratio:.2f}, which exceeds max repeated word ratio of {max_repeated_word_ratio}",
                details={"ratio": word_ratio}
            ))
        
    # 4. Return the warnings.
    return warnings


def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
    - 0.25 for non-empty output
    - 0.25 for line count within tolerance
    - 0.25 for most lines within length bounds
    - 0.25 for no explanation markers
    """

    # TODO:
    # 1. Get non-empty lines.
    lines = get_nonempty_lines(text)
    score = 0.0
    
    # 2. Award partial credit using the suggested scoring above.
    if lines:
        score += 0.25
        if abs(len(lines) - target_line_count) <= line_tolerance:
            score += 0.25
        in_bounds = sum(min_line_length <= len(line) <= max_line_length for line in lines)
        if in_bounds / len(lines) >= 0.8:
            score += 0.25
    
    # 3. Use default explanation markers such as "here are", "explanation:", and "revised lyrics:".
    if explanation_markers is None:
        explanation_markers = ["here are", "explanation:", "revised lyrics:"]
    lower = text.lower()
    if not any(marker in lower for marker in explanation_markers):
        score += 0.25

    # 4. Return a value clamped to [0.0, 1.0].
    return max(0.0, min(1.0, score))


def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""

    # TODO:
    # 1. Reject negative weights.
    if creative_weight < 0 or format_weight < 0:
        raise ValueError("weights must be non-negative")
    total = creative_weight + format_weight
    
    # 2. Return 0.0 if both weights are zero.
    if total == 0:
        return 0.0
    
    # 3. Compute weighted average.
    weighted = (creative_weight * creative_reward + format_weight * format_reward_value) / total
    
    # 4. Clamp the result to [0.0, 1.0].
    return max(0.0,  min(1.0, weighted))


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""

    # TODO:
    # 1. Check for short high-reward output.
    warnings = []
    short = detect_short_high_reward(text, reward, min_lines=min_lines, high_reward=high_reward)
    if short is not None:
            warnings.append(short)

    # 2. Check for repetition hacking.
    warnings.extend(detect_repetition_hacking(text))
    
    # 3. Return all warnings.
    return warnings


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""

    # TODO:
    # 1. Summarize rewards.
    rewards = list(rewards)
    reward_stats = summarize_values(rewards)
    
    # 2. Summarize advantages.
    advantages = advantage_statistics(advantages)
    
    # 3. Add reward collapse warning if needed.
    warnings = []
    collapse = detect_reward_collapse(rewards)
    if collapse is not None:
        warnings.append(collapse)
    
    # 4. If texts are provided, run rollout diagnostics for each text/reward pair.
    if texts is not None:
        for text, reward in zip(texts, rewards):
            warnings.extend(diagnose_rollout(text, reward))
    
    # 5. Return DiagnosticReport.
    return DiagnosticReport(
        reward_count=reward_stats["count"],
        reward_average=reward_stats["average"],
        reward_min=reward_stats["min"],
        reward_max=reward_stats["max"],
        reward_std=reward_stats["std"],
        advantage_average=reward_stats["average"],
        advantage_std=reward_stats["std"],
        warnings=warnings,
    )


def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""

    # TODO:
    # 1. Include reward count, average, min, max, and std.
    lines = [
        f"Rewards: count={report.reward_count}, average={report.reward_average:.3f}, "
        f"min={report.reward_min:.3f}, max={report.reward_max:.3f}, std={report.reward_std:.3f}"
    ]
    
    # 2. Include advantage average and std.
    lines.append(
        f"Advantages: average={report.advantage_average:.3f}, std={report.advantage_std:.3f}"
    )
    
    # 3. Include all warnings.
    for warning in report.warnings:
        lines.append(f"[{warning.severity}] {warning.code}: {warning.message}")
    
    # 4. If there are no warnings, say so.
    if not report.warnings:
        lines.append("No warnings to report.")

    return "\n".join(lines)