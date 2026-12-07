"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from statistics import pstdev
from typing import Any, Callable, Iterable, Optional, Protocol
import torch

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...


@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int


@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    # TODO: read score_key, convert to float, return 0.0 on failure.
    try:
        return float(evaluation[score_key])
    except(KeyError, TypeError, ValueError):
        return 0.0


def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    # TODO: handle empty input, subtract group mean, optionally divide by population std + epsilon.
    rewards = list(rewards)
    if not rewards:
        return []
    
    average = sum(rewards) / len(rewards)
    advantages = [r - average for r in rewards]
    if normalize:
        std = pstdev(rewards)
        advantages = [a / (std + epsilon) for a in advantages]
    return advantages


def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    # TODO: validate num_rollouts >= 1, call generation_func repeatedly, forward sampling args.
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1")

    return [generation_func(
        prompt,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        **kwargs
    ) for _ in range(num_rollouts)]


def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    # TODO: evaluate each text and extract rewards.
    evaluations = [evaluation_func(text) for text in texts]
    rewards = [extract_reward(e, score_key) for e in evaluations]
    return evaluations, rewards


def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    # TODO: support reduction='sum' and reduction='mean'; reject others.
    if reduction == "sum":
        return token_logprobs.sum()
    if reduction == "mean":
        return token_logprobs.mean()
    raise ValueError("reduction must be sum or mean")


def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    # TODO: validate shapes, log_softmax logits, gather selected token logprobs.
    if logits.dim() != 2 or target_token_ids.dim() != 1:
        raise ValueError("Invalid logits and/or token_ids")
    if logits.shape[0] != target_token_ids.shape[0]:
        raise ValueError("logits and tokenids must have the same length")
    log_probs = torch.log_softmax(logits, dim=1)
    return log_probs.gather(-1, target_token_ids.unsqueeze(-1)).squeeze(-1)


def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    # TODO: validate matching shapes, move advantages to logprobs dtype/device, compute loss.
    if logprobs.shape != advantages.shape:
        raise ValueError("logprobs and advantages must have the same shape")
    advantages = advantages.to(dtype=logprobs.dtype, device=logprobs.device)
    return -(advantages * logprobs).mean()


def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    # TODO: probs=softmax, log_probs=log_softmax, entropy=-(probs*log_probs).sum(dim=-1).mean().
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()


def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    # TODO: validate list lengths, build Rollout objects indexed from 1.
    lengths = {len(texts), len(evaluations), len(rewards), len(advantages), len(logprobs)}
    if len(lengths) != 1:
        raise ValueError("All input lusts must have the same length")
    return [
        Rollout(
            prompt=prompt,
            text=t,
            evaluation=e,
            reward=r,
            advantage=a,
            logprob=lp,
            index=i
        ) for i, (t, e, r, a, lp) in enumerate(
            zip(texts, evaluations, rewards, advantages, logprobs), start=1
        )
    ]


def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    # TODO: generate, evaluate, compute advantages, compute differentiable logprobs, compute loss,
    # zero_grad/backward/optional clip/optimizer.step, return MiniGRPOResult.
    texts = generate_rollouts(
        prompt, 
        generation_func, 
        num_rollouts=num_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        **kwargs)
    evaluations, rewards = evaluate_rollouts(
        texts,
        evaluation_func,
        score_key=score_key
    )
    advantages = compute_group_advantages (rewards, normalize=normalize_advantages)

    logprobs = torch.stack([logprob_func(prompt, text) for text in texts])
    advantage_tensor = torch.tensor(advantages, dtype=logprobs.dtype)
    loss = compute_policy_gradient_loss(logprobs, advantage_tensor)

    optimizer.zero_grad()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    loss.backward()
    optimizer.step()

    records = build_rollout_records(
        prompt, 
        texts, 
        evaluations, 
        rewards, 
        advantages,
        [lp.item() for lp in logprobs])

    return MiniGRPOResult(
        prompt=prompt,
        rollouts=records,
        loss=loss.item(),
        reward_average=sum(rewards) / len(rewards),
        advantage_average=sum(advantages) / len(advantages),
        optimizer_step_completed=True
    )


def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    # TODO: include prompt, loss, avg reward/advantage, rollout details, optimizer status.
    lines = [
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f}",
        f"Average reward: {result.reward_average:.4f}",
        f"Average advantage: {result.advantage_average:.4f}",
        "Rollouts:"
    ]
    for r in result.rollouts:
        lines.append(f" {r.index} - reward={r.reward:.3f} advantage{r.advantage:+.3f}"
                     f"logprob = {r.logprob:.3f} | {r.text[:60]}")
    lines.append(f"Optimizer step completed: {result.optimizer_step_completed}")
    return "\n".join(lines)
