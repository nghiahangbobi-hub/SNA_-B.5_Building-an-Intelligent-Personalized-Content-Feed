"""ID-only LightGCN on the pre-cutoff user/news click graph."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.baselines.b2_popularity import PopularityBaseline


def normalized_graph(edges, node_count, device):
    links = torch.tensor(sorted(edges), dtype=torch.long, device=device).reshape(-1, 2).T
    endpoints = torch.cat((links, links.flip(0)), dim=1)
    degree = torch.bincount(endpoints[0], minlength=node_count).float()
    values = (degree[endpoints[0]] * degree[endpoints[1]]).rsqrt()
    return torch.sparse_coo_tensor(endpoints, values, (node_count, node_count),
                                   check_invariants=True).coalesce()


class LightGCN(nn.Module):
    def __init__(self, node_count, dimension, layers, device):
        super().__init__()
        self.embedding = nn.Embedding(node_count, dimension, device=device)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.layers = layers

    def forward(self, adjacency):
        current = self.embedding.weight
        combined = current
        for _ in range(self.layers):
            current = torch.sparse.mm(adjacency, current)
            combined = combined + current
        return combined / (self.layers + 1)


def fit_lightgcn(rows, click_index, *, seed, device, dimension, layers, epochs,
                 batch_size, learning_rate, regularization, negative_ratio):
    earliest = {}
    clicks = set()
    for row in rows:
        previous = earliest.get(row.user_id)
        if previous is None or row.timestamp < previous.timestamp:
            earliest[row.user_id] = row
        clicks.update((row.user_id, item) for item, label in zip(row.candidate_ids, row.labels)
                      if label == 1)
    history = {(user, item) for user, row in earliest.items() for item in row.history_ids}
    snapshot = history | clicks
    users = {user: i for i, user in enumerate(sorted({user for user, _ in snapshot}))}
    news = {item: i for i, item in enumerate(sorted({item for _, item in snapshot}), len(users))}
    node_count = len(users) + len(news)
    train_graph = normalized_graph({(users[user], news[item]) for user, item in history},
                                   node_count, device)
    score_graph = normalized_graph({(users[user], news[item]) for user, item in snapshot},
                                   node_count, device)
    popularity = PopularityBaseline(click_index)
    examples = []
    for row in rows:
        negatives = [news[item] for item, label in zip(row.candidate_ids, row.labels)
                     if label == 0 and item in news]
        if negatives:
            examples.extend((users[row.user_id], news[item], negatives)
                            for item, label in zip(row.candidate_ids, row.labels) if label == 1)
    if not examples:
        raise ValueError("LightGCN needs training impressions with clicks and graph-covered negatives")

    rng = np.random.default_rng(seed)
    model = LightGCN(node_count, dimension, layers, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[start:start + batch_size]]
            user = torch.tensor([example[0] for example in batch], device=device)
            positive = torch.tensor([example[1] for example in batch], device=device)
            negative = torch.tensor(np.stack([
                rng.choice(items, negative_ratio, replace=len(items) < negative_ratio)
                for _, _, items in batch
            ]), device=device)
            vectors = model(train_graph)
            margin = (vectors[user, None] * (vectors[positive, None] - vectors[negative])).sum(dim=-1)
            initial = model.embedding.weight
            penalty = (initial[user].square().sum() + initial[positive].square().sum()
                       + initial[negative].square().sum() / negative_ratio)
            loss = F.softplus(-margin).mean() + regularization * penalty / (2 * len(batch))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"B5 epoch {epoch + 1}/{epochs}: last batch loss {loss.item():.4f}", flush=True)

    with torch.no_grad():
        vectors = model(score_graph).cpu().numpy()

    def score(row):
        user = users.get(row.user_id)
        fallback = popularity.score(row.context())
        if user is None:
            return fallback
        scores = list(fallback)
        known = [(i, news[item]) for i, item in enumerate(row.candidate_ids) if item in news]
        if known:
            positions, indices = zip(*known)
            logits = vectors[list(indices)] @ vectors[user]
            for position, value in zip(positions, torch.from_numpy(logits).sigmoid().tolist()):
                scores[position] = value
        return scores

    return score
