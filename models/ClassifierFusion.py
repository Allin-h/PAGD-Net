import torch
from torch import nn
import torch.nn.functional as F


# class ClassifierFusion(nn.Module):
#     def __init__(self, n_classes, hidden_dim=64, num_heads=4):
#         super().__init__()
#
#         self.n_classes = n_classes
#         self.hidden_dim = hidden_dim
#
#         # 每个分类器预测映射到隐藏空间
#         self.proj = nn.Linear(n_classes * 3, 3 * hidden_dim)
#
#         # 分类器之间的注意力
#         self.attn = nn.MultiheadAttention(
#             embed_dim=hidden_dim,
#             num_heads=num_heads,
#             batch_first=True
#         )
#
#         # 融合权重计算
#         self.fuse_score = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#         # 映射回类别空间
#         self.out_proj = nn.Linear(hidden_dim, n_classes)
#
#     def forward(self, eeg, eye, fus):
#         # 1. 拼接
#         x = torch.cat([eeg, eye, fus], dim=-1)  # [B, 3C]
#
#         # 2. 映射到隐藏维度
#         x_proj = self.proj(x)
#
#         # 3. reshape 成 3 个分类器 token
#         tokens = x_proj.view(x_proj.size(0), 3, -1)  # [B, 3, C]
#
#         # 4. 分类器注意力交互
#         attn_out, _ = self.attn(tokens, tokens, tokens)  # [B, 3, H]
#
#         # 5. 为每个分类器计算重要性分数
#         scores = self.fuse_score(attn_out).transpose(1, 2)
#         weights = F.softmax(scores, dim=-1)
#
#         # 6. 加权融合
#         out = torch.matmul(weights, x.reshape(-1, 3, self.n_classes))
#
#         return out.squeeze()

class ClassifierFusion(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.n_classes = n_classes

        self.module = nn.Sequential(
            nn.BatchNorm1d(3 * n_classes),

            nn.Linear(3 * n_classes, 64),
            nn.ReLU(),

            nn.Linear(64, n_classes),
            # nn.Softmax(dim=1),
        )

    def forward(self, eeg, eye, fus):
        s = torch.cat((eeg, eye, fus), dim=1)
        out = self.module(s)
        return out
