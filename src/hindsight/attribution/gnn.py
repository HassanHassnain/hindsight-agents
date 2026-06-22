"""Graph-neural-network attributor (GPU tier; optional).

Treats each run's execution graph as a small graph-classification-per-node problem:
predict P(decisive) for every node using message passing over the trace topology,
then pick the argmax. This is the natural next step beyond the tabular learned
model — it lets the decision for one step depend on its neighbours' features
(e.g. a downstream value that contradicts an upstream one).

Requires ``pip install 'hindsight-agents[gnn]'`` (torch + torch_geometric). On the
3-x-RTX-3090 box this trains in seconds; it also runs on CPU for small corpora.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction import DictVectorizer

from ..graph.build import build_graph
from ..graph.features import featurize_run
from ..schema import Run
from .base import Attribution, Attributor


def _require_torch():
    try:
        import torch  # noqa: F401
        from torch_geometric.nn import SAGEConv  # noqa: F401
    except ImportError as e:  # pragma: no cover - optional dep
        raise ImportError(
            "The GNN attributor needs torch + torch_geometric. "
            "Install with: pip install 'hindsight-agents[gnn]'"
        ) from e


class GNNAttributor(Attributor):
    requires_training = True
    name = "gnn"

    def __init__(self, hidden: int = 64, layers: int = 2, epochs: int = 40,
                 lr: float = 1e-2, device: Optional[str] = None, seed: int = 0):
        _require_torch()
        import torch

        self.hidden = hidden
        self.layers = layers
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vec = DictVectorizer(sparse=False)
        self.model = None

    # -- graph construction -----------------------------------------------------
    def _edge_index(self, run: Run, id_to_idx):
        import torch

        g = build_graph(run)
        src, dst = [], []
        for u, v in g.edges():
            if u in id_to_idx and v in id_to_idx:
                a, b = id_to_idx[u], id_to_idx[v]
                src += [a, b]  # undirected message passing
                dst += [b, a]
        if not src:
            src, dst = [0], [0]
        return torch.tensor([src, dst], dtype=torch.long)

    def _run_to_data(self, run: Run, transform):
        import torch
        from torch_geometric.data import Data

        feats, events = featurize_run(run)
        X = transform([{k: v for k, v in f.items()} for f in feats])
        id_to_idx = {ev.id: i for i, ev in enumerate(events)}
        y = np.zeros(len(events), dtype=np.float32)
        if run.ground_truth and run.ground_truth.decisive_event_id in id_to_idx:
            y[id_to_idx[run.ground_truth.decisive_event_id]] = 1.0
        data = Data(
            x=torch.tensor(X, dtype=torch.float),
            edge_index=self._edge_index(run, id_to_idx),
            y=torch.tensor(y, dtype=torch.float),
        )
        data.event_ids = [ev.id for ev in events]
        data.agents = [ev.agent for ev in events]
        data.steps = [ev.step_index for ev in events]
        return data

    def _build_model(self, in_dim: int):
        import torch
        import torch.nn as nn
        from torch_geometric.nn import SAGEConv

        layers, hidden = self.layers, self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.convs = nn.ModuleList()
                d = in_dim
                for _ in range(layers):
                    self.convs.append(SAGEConv(d, hidden))
                    d = hidden
                self.head = nn.Linear(hidden, 1)

            def forward(self, x, edge_index):
                for conv in self.convs:
                    x = torch.relu(conv(x, edge_index))
                return self.head(x).squeeze(-1)

        return Net()

    # -- training ---------------------------------------------------------------
    def fit(self, runs: List[Run]) -> "GNNAttributor":
        import torch

        torch.manual_seed(self.seed)
        all_feats = []
        for run in runs:
            feats, _ = featurize_run(run)
            all_feats.extend(feats)
        self.vec.fit(all_feats)
        datas = [self._run_to_data(r, self.vec.transform) for r in runs if r.ground_truth]

        self.model = self._build_model(in_dim=len(self.vec.get_feature_names_out())).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # class imbalance: ~1 positive node per run
        pos_weight = torch.tensor([max(1.0, (sum(len(d.y) for d in datas) /
                                   max(1.0, sum(float(d.y.sum()) for d in datas))) - 1.0)])
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(self.device))

        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            total = 0.0
            for d in datas:
                d = d.to(self.device)
                logit = self.model(d.x, d.edge_index)
                loss = loss_fn(logit, d.y)
                loss.backward()
                total += float(loss)
            opt.step()
        return self

    def attribute(self, run: Run) -> Attribution:
        import torch

        if self.model is None:
            raise RuntimeError("GNNAttributor must be fit() before use.")
        t0 = time.time()
        self.model.eval()
        d = self._run_to_data(run, self.vec.transform).to(self.device)
        with torch.no_grad():
            scores = self.model(d.x, d.edge_index).cpu().numpy()
        if len(scores) == 0:
            return Attribution(run.run_id, self.name, overhead_s=time.time() - t0)
        best = int(np.argmax(scores))
        return Attribution(
            run_id=run.run_id, method=self.name,
            predicted_agent=d.agents[best],
            predicted_event_id=d.event_ids[best],
            predicted_step_index=d.steps[best],
            overhead_s=time.time() - t0,
        )
