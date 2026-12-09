import json
import sys

import torch
from torch.utils.data import DataLoader

from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.config import SAMPLE_LYRICS_FILE
from weird_ai.config import PROJECT_ROOT
from weird_ai.dataset import LyricsDataset
from weird_ai.trainer import train_model_simple, save_checkpoint

# Settings from notebooks/05_pretraining.ipynb, realized I was missing them here
EMB_DIM = 64
CONTEXT_LENGTH = 64
NUM_HEADS = 4
NUM_LAYERS = 2
TRAIN_RATIO = 0.9
BATCH_SIZE = 512
LEARNING_RATE = 3e-4
NUM_EPOCHS = 1

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "weird-ai-pretrained.pt"
DEPLOY_DIR = PROJECT_ROOT / "models" / "weird-ai-pretrained"

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Starting training...")

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(text)

    vocab_size = len(tokenizer.stoi)
    model = WeirdAIModel(vocab_size=vocab_size, emb_dim=EMB_DIM, context_length=CONTEXT_LENGTH, num_heads=NUM_HEADS, num_layers=NUM_LAYERS)
    model.to(device)

    # TODO:
    # 1. Load training data
    split_idx = int(TRAIN_RATIO * len(text))
    train_tokens = tokenizer.encode(text[:split_idx])
    val_tokens = tokenizer.encode(text[split_idx:])

    train_dataset = LyricsDataset(train_tokens, block_size=CONTEXT_LENGTH)
    val_dataset = LyricsDataset(val_tokens, block_size=CONTEXT_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # 3. Implement training loop
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=200,
        eval_iter=10,
        start_context="love is",
        tokenizer=tokenizer,
        context_size=CONTEXT_LENGTH,
    )
    
    # 4. Save checkpoints
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=NUM_EPOCHS,
        train_losses=train_losses,
        val_losses=val_losses,
        track_tokens_seen=tokens_seen,
        checkpoint_path=CHECKPOINT_PATH,
    )
    print("Checkpoint saved to", CHECKPOINT_PATH)

    model_config = {
        "vocab_size": vocab_size,
        "emb_dim": EMB_DIM,
        "context_length": CONTEXT_LENGTH,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
    }
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), DEPLOY_DIR / "model_state.pt")
    (DEPLOY_DIR / "model_config.json").write_text(json.dumps(model_config, indent=4))
    (DEPLOY_DIR / "character_tokenizer.json").write_text(json.dumps({"chars": tokenizer.chars}))
    (DEPLOY_DIR / "training_metadata.json").write_text(json.dumps({
        "model_name": "Weird AI",
        "training_stage": "Pretraining",
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
    }, indent=4))
    print("Deployment package saved to", DEPLOY_DIR)

    print("Training complete.")

if __name__ == "__main__":
    main()