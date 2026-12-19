import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from diffusion_decoding.data import VOCAB_SIZE, MASK_ID, sample_hands, sample_sentences

class Config:
    task: str = "hands"
    seq_len: int = 2
    vocab_size: int = VOCAB_SIZE
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 256
    batch_size: int = 256
    lr: float = 3e-3
    steps: int = 2000
    seed: int = 0
    log_every: int = 50

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError
        if self.task not in ("hands", "sentences"):
            raise ValueError

Config = dataclass(Config)

class InputEmbedding(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.seq_len = cfg.seq_len
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        L = ids.shape[1]
        if L > self.seq_len:
            raise ValueError(f"sequence length {L} is longer than the model's seq_len {self.seq_len}")
        positions = torch.arange(L)
        return self.token_emb(ids) + self.pos_emb(positions)

def build_encoder(cfg: Config) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=cfg.d_model,
        nhead=cfg.n_heads,
        dim_feedforward=cfg.d_ff,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)

class DiffusionLM(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.embedding = InputEmbedding(cfg)
        self.encoder = build_encoder(cfg)
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        x = self.encoder(x)
        x = self.final_norm(x)
        return self.head(x)

def mask_tokens(ids: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    B, L = ids.shape
    t = torch.rand((B, 1), generator=generator)
    draws = torch.rand((B, L), generator=generator)
    mask = draws < t
    noisy = torch.where(mask, MASK_ID, ids)
    return noisy, mask

def masked_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    hidden_logits = logits[mask]
    hidden_targets = targets[mask]
    total = F.cross_entropy(hidden_logits, hidden_targets, reduction="sum")
    count = mask.sum().clamp(min=1)
    return total / count

def cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        raise ValueError
    if step < 0 or step > total_steps:
        raise ValueError
    return base_lr * 0.5 * (1 + math.cos(math.pi * step / total_steps))

def sample_batch(task: str, n: int, generator: torch.Generator) -> torch.Tensor:
    if task == "hands":
        return sample_hands(n, generator)
    elif task == "sentences":
        return sample_sentences(n, generator)
    else:
        raise ValueError

def train(cfg: Config) -> tuple[DiffusionLM, list[dict]]:
    generator = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = DiffusionLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    history: list[dict] = []
    running_total = 0.0
    for step in range(cfg.steps):
        lr = cosine_lr(step, cfg.steps, cfg.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        ids = sample_batch(cfg.task, cfg.batch_size, generator)
        noisy, mask = mask_tokens(ids, generator)
        logits = model(noisy)
        loss = masked_loss(logits, ids, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_total += loss.item()
        if (step + 1) % cfg.log_every == 0:
            history.append({"step": step + 1, "loss": running_total / cfg.log_every, "lr": lr})
            running_total = 0.0
    model.eval()
    return model, history

def evaluate(model: DiffusionLM, task: str, n: int = 10_000, seed: int = 12345) -> float:
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    ids = sample_batch(task, n, generator)
    noisy, mask = mask_tokens(ids, generator)
    with torch.no_grad():
        logits = model(noisy)
        loss = masked_loss(logits, ids, mask)
    model.train(was_training)
    return loss.item()

def save_checkpoint(model: DiffusionLM, cfg: Config, name: str, root: Path = Path("checkpoints")) -> None:
    root.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), root / f"{name}.pt")
    with open(root / f"{name}.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

def load_checkpoint(name: str, root: Path = Path("checkpoints")) -> tuple[DiffusionLM, Config]:
    with open(root / f"{name}.json") as f:
        cfg = Config(**json.load(f))
    model = DiffusionLM(cfg)
    weights = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model, cfg
