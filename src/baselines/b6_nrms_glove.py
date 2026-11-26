"""NRMS content model with GloVe title embeddings."""

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def glove_inputs(news, training_ids, glove_path, *, title_length, seed):
    tokens = {
        item: re.findall(r"[\w]+|[.,!?;|]", metadata.title.lower())[:title_length]
        for item, metadata in news.items()
    }
    vocabulary = {"<unknown>": 1}
    for word in sorted({word for item in training_ids for word in tokens.get(item, ())}):
        vocabulary[word] = len(vocabulary) + 1
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.05, (len(vocabulary) + 1, 300)).astype(np.float32)
    weights[0] = 0
    matches = 0
    with Path(glove_path).open(encoding="utf-8") as handle:
        for line in handle:
            word, _, values = line.rstrip().partition(" ")
            index = vocabulary.get(word)
            if index is not None:
                vector = np.asarray(values.split(), dtype=np.float32)
                if vector.shape != (300,) or not np.isfinite(vector).all():
                    raise ValueError("expected finite 300-dimensional GloVe vectors")
                weights[index] = vector
                matches += 1
    if not matches:
        raise ValueError("GloVe file contains no matching training vocabulary")
    indices = {}
    titles = np.zeros((len(news) + 1, title_length), dtype=np.int64)
    for item, words in tokens.items():
        if words:
            position = len(indices) + 1
            indices[item] = position
            titles[position, :len(words)] = [vocabulary.get(word, 1) for word in words]
    return indices, torch.from_numpy(titles[:len(indices) + 1]), torch.from_numpy(weights)


class AttentionEncoder(nn.Module):
    """Multi-head self-attention followed by additive attention pooling."""

    def __init__(self, input_dim, dimension, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(input_dim, 3 * dimension, bias=False)
        self.pool = nn.Sequential(nn.Linear(dimension, 200), nn.Tanh(), nn.Linear(200, 1, bias=False))
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, valid):
        # An unmasked dummy key keeps attention finite for empty rows.
        keys = valid.clone()
        keys[:, 0] |= ~valid.any(dim=1)
        batch, length, _ = values.shape
        projected = self.qkv(self.dropout(values)).reshape(batch, length, 3, self.heads, -1)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=keys[:, None, None, :])
        values = attended.transpose(1, 2).flatten(2)
        values = self.dropout(values)
        weights = self.pool(values).squeeze(-1).masked_fill(~keys, -torch.inf).softmax(dim=1)
        return (values * (weights * valid).unsqueeze(-1)).sum(dim=1)


class NRMS(nn.Module):
    def __init__(self, article_inputs, glove_weights, heads, dimension, dropout):
        super().__init__()
        self.register_buffer("article_inputs", article_inputs)
        self.words = None
        if glove_weights is not None:
            self.words = nn.Embedding.from_pretrained(glove_weights, freeze=False, padding_idx=0)
            self.news = AttentionEncoder(glove_weights.shape[1], dimension, heads, dropout)
        self.user = AttentionEncoder(dimension, dimension, heads, dropout)

    def encode_news(self, ids):
        inputs = self.article_inputs[ids]
        if self.words is None:
            return inputs
        return self.news(self.words(inputs), inputs.ne(0))

    def forward(self, histories, candidates):
        unique, inverse = torch.unique(torch.cat((histories, candidates), dim=1), return_inverse=True)
        vectors = self.encode_news(unique)[inverse]
        border = histories.shape[1]
        users = self.user(vectors[:, :border], histories.ne(0))
        return torch.einsum("bd,bcd->bc", users, vectors[:, border:])


def history_indices(row, indices, history_size):
    history = [indices[item] for item in row.history_ids if item in indices]
    history = history[-history_size:]
    return history + [0] * (history_size - len(history))


def fit_nrms(rows, indices, inputs, glove_weights, *, seed, device, heads, dimension,
             dropout, history_size, negative_ratio, epochs, batch_size, learning_rate):
    model = NRMS(inputs, glove_weights, heads, dimension, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    examples = []
    for row in rows:
        positive = [indices[item] for item, label in zip(row.candidate_ids, row.labels)
                    if label == 1 and item in indices]
        negative = [indices[item] for item, label in zip(row.candidate_ids, row.labels)
                    if label == 0 and item in indices]
        if positive and negative:
            history = history_indices(row, indices, history_size)
            if any(history):
                examples.extend((history, item, negative) for item in positive)
    if not examples:
        raise ValueError("NRMS needs training impressions with usable history, positives and negatives")

    for epoch in range(epochs):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[start:start + batch_size]]
            histories = torch.tensor([example[0] for example in batch], device=device)
            candidates = []
            for _, positive, negatives in batch:
                sampled = rng.choice(negatives, negative_ratio, replace=len(negatives) < negative_ratio)
                candidates.append([positive, *sampled.tolist()])
            logits = model(histories, torch.tensor(candidates, device=device))
            loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"NRMS epoch {epoch + 1}/{epochs}: last batch loss {loss.item():.4f}", flush=True)

    model.eval()
    with torch.inference_mode():
        vectors = torch.cat([
            model.encode_news(torch.arange(start, min(start + 512, len(inputs)), device=device))
            for start in range(0, len(inputs), 512)
        ])

    @torch.inference_mode()
    def score_rows(rows):
        histories = torch.tensor([history_indices(row, indices, history_size) for row in rows], device=device)
        users = model.user(vectors[histories], histories.ne(0))
        lengths = [len(row.candidate_ids) for row in rows]
        candidates = torch.tensor([indices.get(item, 0) for row in rows for item in row.candidate_ids],
                                  device=device)
        owners = torch.arange(len(rows), device=device).repeat_interleave(
            torch.tensor(lengths, device=device), output_size=len(candidates))
        scores = (users[owners] * vectors[candidates]).sum(dim=1).cpu().tolist()
        batches = []
        offset = 0
        for length in lengths:
            batches.append(scores[offset:offset + length])
            offset += length
        return batches

    return score_rows
