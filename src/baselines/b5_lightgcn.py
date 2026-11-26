"""ID-only LightGCN on the pre-cutoff user/news click graph."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.baselines.b2_popularity import PopularityBaseline


class LightGCN(nn.Module):
    def __init__(self, edges, node_count, dimension, layers, device):
        super().__init__()
        links = torch.tensor(edges, dtype=torch.long, device=device).T
        endpoints = torch.cat((links, links.flip(0)), dim=1)
        degree = torch.bincount(endpoints[0], minlength=node_count).float()
        values = (degree[endpoints[0]] * degree[endpoints[1]]).rsqrt()
        adjacency = torch.sparse_coo_tensor(endpoints, values, (node_count, node_count))
        self.register_buffer("adjacency", adjacency.coalesce())
        self.embedding = nn.Embedding(node_count, dimension, device=device)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.layers = layers

    def forward(self):
        current = self.embedding.weight
        combined = current
        for _ in range(self.layers):
            current = torch.sparse.mm(self.adjacency, current)
            combined = combined + current
        return combined / (self.layers + 1)


def fit_lightgcn(rows, click_index, *, seed, device, dimension, layers, epochs,
                 batch_size, learning_rate, regularization):
    clicked = defaultdict(set)
    for row in rows:
        for news_id, label in zip(row.candidate_ids, row.labels):
            if label == 1:
                clicked[row.user_id].add(news_id)
    popularity = PopularityBaseline(click_index)
    users = {user: i for i, user in enumerate(sorted(clicked))}
    news = {item: i for i, item in enumerate(sorted(set().union(*clicked.values())), len(users))}
    if not news:
        raise ValueError("LightGCN needs training clicks")
    seen = {users[user]: {news[item] for item in items} for user, items in clicked.items()}
    edges = [(user, item) for user, items in seen.items() for item in sorted(items)]
    pairs = np.array([edge for edge in edges if len(seen[edge[0]]) < len(news)], dtype=np.int64)
    if not len(pairs):
        raise ValueError("LightGCN needs at least one user with an unclicked graph item")

    rng = np.random.default_rng(seed)
    model = LightGCN(edges, len(users) + len(news), dimension, layers, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        for start in range(0, len(order), batch_size):
            batch = pairs[order[start:start + batch_size]]
            negatives = rng.integers(len(users), len(users) + len(news), size=len(batch))
            for i, (user, _) in enumerate(batch):
                while negatives[i] in seen[user]:
                    negatives[i] = rng.integers(len(users), len(users) + len(news))
            user, positive = torch.as_tensor(batch.T, device=device)
            negative = torch.as_tensor(negatives, device=device)
            vectors = model()
            margin = (vectors[user] * (vectors[positive] - vectors[negative])).sum(dim=1)
            initial = model.embedding(torch.stack((user, positive, negative)))
            loss = F.softplus(-margin).mean() + regularization * initial.square().sum() / (2 * len(batch))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"B5 epoch {epoch + 1}/{epochs}: last batch loss {loss.item():.4f}", flush=True)

    with torch.no_grad():
        vectors = model().cpu().numpy()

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
