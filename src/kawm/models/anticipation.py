"""Keypoint-subgoal anticipation models (GRU or causal Transformer).

Given image tokens and the initial keypoints P_0, predict P_1, P_2, ... autoregressively.
Each step predicts a residual: P_{j+1} = P_j + delta.
Optional auxiliary head (aux_goal=True): from the FIRST step's hidden state (which sees only the image tokens
and P_0) predict the FINAL keypoints as P_0 + offset. forward(..., return_goal=True) returns (pred, goal_pred).
"""
import torch
import torch.nn as nn


class AnticipationModel(nn.Module):
    def __init__(self, arch="gru", feat_dim=384, n_ctx=17, k=8, d=256, layers=2,
                 heads=8, dropout=0.1, max_steps=12, aux_goal=False):
        super().__init__()
        assert arch in ("gru", "transformer")
        self.arch, self.k, self.n_ctx, self.layers, self.d = arch, k, n_ctx, layers, d
        self.ctx_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.ctx_pos = nn.Parameter(torch.zeros(1, n_ctx, d))
        self.pt_in = nn.Sequential(nn.Linear(k * 2, d), nn.GELU(), nn.Linear(d, d))
        self.step_emb = nn.Embedding(max_steps, d)
        self.head = self._make_head(d, k)
        self.goal_head = self._make_head(d, k) if aux_goal else None
        if arch == "gru":
            self.h0 = nn.Linear(n_ctx * d, layers * d)
            self.rnn = nn.GRU(d, d, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        else:
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    @staticmethod
    def _make_head(d, k):
        head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, k * 2))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def forward(self, feats, p_in, return_goal=False):
        """feats (B,n_ctx,feat_dim); p_in (B,S,K,2) normalized -> predictions of the NEXT subgoal (B,S,K,2)."""
        B, S = p_in.shape[:2]
        ctx = self.ctx_proj(feats) + self.ctx_pos
        x = self.pt_in(p_in.flatten(2)) + self.step_emb(torch.arange(S, device=p_in.device))[None]
        if self.arch == "gru":
            h0 = torch.tanh(self.h0(ctx.flatten(1))).view(B, self.layers, self.d).transpose(0, 1).contiguous()
            out, _ = self.rnn(x, h0)
        else:
            n, T = self.n_ctx, self.n_ctx + S
            allow = torch.zeros(T, T, dtype=torch.bool, device=p_in.device)
            allow[:, :n] = True                                   # everyone sees the image tokens
            allow[n:, n:] = torch.tril(torch.ones(S, S, dtype=torch.bool, device=p_in.device))
            out = self.enc(torch.cat([ctx, x], 1), mask=~allow)[:, n:]
        pred = p_in + self.head(out).view(B, S, self.k, 2)
        if return_goal:
            assert self.goal_head is not None, "model was built without aux_goal=True"
            return pred, p_in[:, 0] + self.goal_head(out[:, 0]).view(B, self.k, 2)
        return pred


@torch.no_grad()
def rollout(model, feats, p0, steps):
    """Free-running prediction: feed the model its own outputs. p0 (B,K,2) -> (B,steps,K,2)."""
    seq = p0[:, None]
    for _ in range(steps):
        seq = torch.cat([seq, model(feats, seq)[:, -1:]], 1)
    return seq[:, 1:]
