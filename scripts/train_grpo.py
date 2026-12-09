import json
import shutil
import sys
from collections import Counter

import torch

from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.evaluate import evaluate_parody
from weird_ai.generation import generate_and_print_sample, text_to_token_ids, token_ids_to_text
from weird_ai.grpo import (mini_grpo_update, selected_token_logprobs,
                           sequence_logprob_from_token_logprobs, summarize_mini_grpo_result)
from weird_ai.model import WeirdAIModel
from weird_ai.reward_diagnostics import combine_rewards
from weird_ai.tokenizer import SimpleCharacterTokenizer

STEPS = 100
NUM_ROLLOUTS = 4
MAX_NEW_TOKENS = 120
LEARNING_RATE = 1e-5
PROMPT = "love is"
REAL_WORD_WEIGHT = 0.5

SOURCE_DIR = PROJECT_ROOT / "models" / "weird-ai-pretrained"
OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model_config = json.loads((SOURCE_DIR / "model_config.json").read_text())
    chars = json.loads((SOURCE_DIR / "character_tokenizer.json").read_text())["chars"]
    tokenizer = SimpleCharacterTokenizer("".join(chars))
    model = WeirdAIModel(**model_config).to(device)
    model.load_state_dict(torch.load(SOURCE_DIR / "model_state.pt", map_location=device))
    context = model_config["context_length"]

    def generate(prompt, temperature=1.0, top_p=None, max_new_tokens=MAX_NEW_TOKENS, **kwargs):
        ids = text_to_token_ids(prompt, tokenizer).to(device)
        start = ids.shape[1]
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(ids[:, -context:])[:, -1, :]
                probs = torch.softmax(logits / temperature, dim=-1)
                ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
        return token_ids_to_text(ids[:, start:], tokenizer)

    def sequence_logprob(prompt, text):
        ids = text_to_token_ids(prompt + text, tokenizer).to(device)[0]
        start = text_to_token_ids(prompt, tokenizer).shape[1]
        step_logits = [model(ids[max(0, i - context):i].unsqueeze(0))[0, -1]
                       for i in range(start, len(ids))]
        token_logprobs = selected_token_logprobs(torch.stack(step_logits), ids[start:])
        return sequence_logprob_from_token_logprobs(token_logprobs, reduction="mean")

    word_counts = Counter(word.lower().strip(".,!?:;\"'()[]-")
                          for word in SAMPLE_LYRICS_FILE.read_text(encoding="utf-8").split())
    known_words = {word for word, count in word_counts.items() if word and count >= 20}

    def evaluate_with_real_words(text):
        words = [word.lower().strip(".,!?:;\"'()[]-") for word in text.split()[:-1]]
        words = [word for word in words if word]
        real_word_ratio = sum(word in known_words for word in words) / len(words) if words else 0.0
        evaluation = evaluate_parody(text)
        evaluation["real_word_ratio"] = real_word_ratio
        evaluation["overall_score"] = combine_rewards(
            evaluation["overall_score"], real_word_ratio,
            creative_weight=1 - REAL_WORD_WEIGHT, format_weight=REAL_WORD_WEIGHT,
        )
        return evaluation

    print("BEFORE:")
    generate_and_print_sample(model, tokenizer, device, PROMPT, context, max_new_tokens=MAX_NEW_TOKENS)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(1, STEPS + 1):
        result = mini_grpo_update(
            prompt=PROMPT,
            model=model,
            optimizer=optimizer,
            generation_func=generate,
            evaluation_func=evaluate_with_real_words,
            logprob_func=sequence_logprob,
            num_rollouts=NUM_ROLLOUTS,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        print(f"step {step:3d}  loss: {result.loss:+.4f}  average reward: {result.reward_average:.3f}")

    print("\n" + summarize_mini_grpo_result(result) + "\n")

    print("AFTER:")
    generate_and_print_sample(model, tokenizer, device, PROMPT, context, max_new_tokens=MAX_NEW_TOKENS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE_DIR / "model_config.json", OUTPUT_DIR)
    shutil.copy(SOURCE_DIR / "character_tokenizer.json", OUTPUT_DIR)
    torch.save(model.state_dict(), OUTPUT_DIR / "model_state.pt")
    (OUTPUT_DIR / "training_metadata.json").write_text(json.dumps({
        "model_name": "Weird AI",
        "training_stage": f"Pretraining + {STEPS} mini-GRPO updates",
        "settings": {"learning_rate": LEARNING_RATE, "num_rollouts": NUM_ROLLOUTS, "prompt": PROMPT,
                     "real_word_weight": REAL_WORD_WEIGHT},
    }, indent=4))
    print("Saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()