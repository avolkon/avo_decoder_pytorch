"""Решения восьми TODO шаблона ДЗ 1 «Собственная decoder-модель на PyTorch».

Каждый класс и функция этого модуля один в один переносится в соответствующую
TODO-ячейку ноутбука. Остальные имена (DEVICE, sinusoidal_positions)
определяются готовыми ячейками шаблона.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Многоголовое причинное самовнимание decoder-модели."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config['n_heads']
        self.head_dim = config['d_model'] // self.n_heads
        self.pos_type = config['pos_type']

        width = config['d_model']
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        # Модуль, а не F.dropout: model.eval() выключает его автоматически
        self.attn_dropout = nn.Dropout(config['dropout'])

    def forward(self, x):
        """x: (B, T, C), результат: (B, T, C)."""

        batch, length, width = x.shape
        # Проекции и разбиение на головы: (B, T, C) -> (B, H, T, D)
        q, k, v = [
            proj(x)
            .reshape(batch, length, self.n_heads, self.head_dim)
            .transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        # RoPE поворачивает только запросы и ключи, значения не меняются
        if self.pos_type == 'rope':
            q, k = apply_rope(q), apply_rope(k)

        # Масштабированные оценки и маска будущего: запрещены только j > i
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        future = torch.ones(
            length, length, dtype=torch.bool, device=x.device
        ).triu(1)
        scores = scores.masked_fill(future, float('-inf'))

        # Softmax по ключам, dropout весов внимания и взвешивание значений
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v

        # Объединение голов: сначала transpose, затем reshape в (B, T, C)
        out = out.transpose(1, 2).reshape(batch, length, width)
        return self.out_proj(out)


class DecoderBlock(nn.Module):
    """Pre-LN блок decoder: внимание и FFN с residual-связями."""

    def __init__(self, config):
        super().__init__()
        width = config['d_model']

        norm = nn.LayerNorm if config['norm_type'] == 'layernorm' else RMSNorm
        self.norm1, self.norm2 = norm(width), norm(width)

        self.attention = CausalSelfAttention(config)
        self.ffn = (
            nn.Sequential(
                nn.Linear(width, 4 * width, bias=False),
                nn.ReLU(),
                nn.Linear(4 * width, width, bias=False)
            )
            if config['ffn_type'] == 'relu' else SwiGLU(width)
        )
        self.dropout = nn.Dropout(config['dropout'])

    def forward(self, x):
        """x: (B, T, C); FFN получает уже обновлённый вниманием поток."""

        u = x + self.dropout(self.attention(self.norm1(x)))
        return u + self.dropout(self.ffn(self.norm2(u)))


class DecoderLM(nn.Module):
    """Decoder-only языковая модель: токены (B, T) -> логиты (B, T, V)."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        width = config['d_model']

        self.embedding = nn.Embedding(config['vocab_size'], width)
        self.register_buffer('positions', sinusoidal_positions(config['max_seq_len'], width))

        self.dropout = nn.Dropout(config['dropout'])

        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config['n_layers'])]
        )

        norm = nn.LayerNorm if config['norm_type'] == 'layernorm' else RMSNorm
        self.final_norm = norm(width)

        self.lm_head = nn.Linear(width, config['vocab_size'], bias=False)

    def forward(self, input_ids):
        """input_ids: LongTensor (B, T), T <= max_seq_len; возвращает логиты (B, T, V)."""
        assert input_ids.shape[1] <= self.config['max_seq_len'], 'Обрежьте вход до max_seq_len.'

        h = self.embedding(input_ids)
        # Синусоиды добавляются только в режиме sinusoidal; при RoPE
        # позиционная информация входит через поворот Q и K
        if self.config['pos_type'] == 'sinusoidal':
            h = h + self.positions[:input_ids.shape[1]]
        h = self.dropout(h)
        for block in self.blocks:
            h = block(h)
        # Сырые логиты без softmax: его выполняет cross-entropy
        return self.lm_head(self.final_norm(h))


def train_step(model, optimizer, x, y):
    """Один шаг обновления весов; вернуть loss как float."""

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    if not torch.isfinite(loss):
        raise ValueError(f'Loss не конечен: {loss.item()}')
    loss.backward()
    # Ограничиваем норму градиентов и останавливаемся на nan/inf
    nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.item()


class RMSNorm(nn.Module):
    """Нормализация по среднеквадратичному без вычитания среднего."""

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        """x: (..., C); RMS по последней оси и обучаемый масштаб."""

        rms = torch.sqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """FFN с управляющей ветвью: down(SiLU(gate(x)) * up(x))."""

    def __init__(self, width):
        super().__init__()

        hidden = 8 * width // 3
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        """x: (..., C); результат той же формы."""

        return self.down(F.silu(self.gate(x)) * self.up(x))


def apply_rope(x, offset=0):
    """Поворот соседних пар: (B, H, T, D) → (B, H, T, D); позиция токена t равна offset + t."""

    length, dim = x.shape[-2], x.shape[-1]
    # Частота пары i: theta_i = 10000^(-2i/D), всё на устройстве входа
    pair_index = torch.arange(0, dim, 2, device=x.device, dtype=x.dtype)
    inv_freq = 10000.0 ** (-pair_index / dim)
    positions = torch.arange(length, device=x.device, dtype=x.dtype)
    angles = (positions + offset)[:, None] * inv_freq[None, :]
    cos, sin = angles.cos(), angles.sin()

    # Поворот пар (2i, 2i+1) и сборка обратно в исходный порядок координат
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    )
    return rotated.flatten(-2)


@torch.no_grad()
def generate(model, input_ids, max_new_tokens=80, temperature=1.0):
    """Дописывает max_new_tokens токенов к префиксу (B, T); temperature=0 — greedy."""
    model.eval()

    context = model.config['max_seq_len']
    generated = input_ids
    for _ in range(max_new_tokens):
        # Модель видит только последние max_seq_len токенов,
        # следующий токен берём по логитам последней позиции
        logits = model(generated[:, -context:])[:, -1, :]
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)
    return generated
