"""LightGCN: normalized sparse graph propagation and BPR training."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class LightGCN(nn.Module):
    def __init__(self, users, items, edges, dim=64, layers=2, device='cpu'):
        super().__init__()
        self.users, self.layers = users, layers
        self.embedding = nn.Embedding(users + items, dim, device=device)
        nn.init.normal_(self.embedding.weight, std=0.1)
        u, i = torch.as_tensor(edges.T, dtype=torch.long, device=device)
        i = i + users
        rows, cols = torch.cat([u, i]), torch.cat([i, u])
        degree = torch.bincount(rows, minlength=users + items).float().clamp(min=1)
        values = (degree[rows] * degree[cols]).rsqrt()
        graph = torch.sparse_coo_tensor(torch.stack([rows, cols]), values,
                                        (users + items, users + items)).coalesce()
        self.register_buffer('graph', graph)

    def forward(self):
        current = self.embedding.weight
        total = current
        for _ in range(self.layers):
            current = torch.sparse.mm(self.graph, current)
            total = total + current
        result = total / (self.layers + 1)
        return result[:self.users], result[self.users:]


def train_lightgcn(data, config, cache, device):
    path = cache / 'lightgcn.npz'
    if path.exists():
        saved = np.load(path)
        return saved['users'], saved['items'], pd.read_csv(cache / 'bpr_loss.csv')
    history = data['history']
    edges = np.array([(u, i) for u, h in enumerate(history) for i, y in h.items() if y == 1])
    model = LightGCN(len(history), len(data['meta']), edges, config['dim'], config['layers'], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    rng, log = np.random.default_rng(config['seed']), []
    n_items = len(data['meta'])
    positives = [{i for i, y in h.items() if y == 1} for h in history]
    negatives = [np.array([i for i, y in h.items() if y == 0]) for h in history]
    for epoch in range(config['epochs']):
        # Half explicit dislikes, half unobserved items. Never sample a known like.
        batch = edges[rng.integers(len(edges), size=config['bpr_samples'])]
        neg = rng.integers(n_items, size=len(batch))
        for j, (u, _) in enumerate(batch):
            if len(negatives[u]) and rng.random() < 0.5:
                neg[j] = rng.choice(negatives[u])
            while neg[j] in positives[u]:
                neg[j] = rng.integers(n_items)
        u, p, n = [torch.as_tensor(x, device=device) for x in (batch[:, 0], batch[:, 1], neg)]
        optimizer.zero_grad()
        ue, ie = model()
        difference = (ue[u] * (ie[p] - ie[n])).sum(1)
        bpr = F.softplus(-difference).mean()
        raw = model.embedding.weight
        reg = (raw[u].square().sum() + raw[p + len(history)].square().sum()
               + raw[n + len(history)].square().sum()) / (2 * len(u))
        loss = bpr + config['regularization'] * reg
        loss.backward()
        optimizer.step()
        log.append(dict(epoch=epoch + 1, bpr=float(bpr.detach()), loss=float(loss.detach())))
        if epoch % 10 == 0:
            print(f'LightGCN {epoch + 1}: BPR={log[-1]["bpr"]:.4f}', flush=True)
    with torch.no_grad():
        ue, ie = (x.cpu().numpy() for x in model())
    np.savez(path, users=ue, items=ie)
    pd.DataFrame(log).to_csv(cache / 'bpr_loss.csv', index=False)
    torch.save(model.state_dict(), cache / 'lightgcn.pt')
    return ue, ie, pd.DataFrame(log)
