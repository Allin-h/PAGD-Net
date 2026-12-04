import torch
from torch import nn


class MoCoCrossModalAlignment(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, queue_size=8192, momentum=0.999, temperature=0.1):
        super().__init__()
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature

        # 投影头
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
        )

        # 动量编码器
        self.momentum_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
        )

        # 初始化动量编码器参数
        for param_q, param_k in zip(self.projection.parameters(), self.momentum_projection.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # 注册队列
        self.register_buffer("queue_eeg", torch.randn(hidden_dim, queue_size))
        self.register_buffer("queue_eye", torch.randn(hidden_dim, queue_size))
        self.queue_eeg = nn.functional.normalize(self.queue_eeg, dim=0)
        self.queue_eye = nn.functional.normalize(self.queue_eye, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        # 动量更新动量编码器
        for param_q, param_k in zip(self.projection.parameters(), self.momentum_projection.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys_eeg, keys_eye):
        # 更新队列
        batch_size = keys_eeg.size(0)
        ptr = self.queue_ptr.item()

        # 替换队列中的样本
        if ptr + batch_size > self.queue_size:
            # 队列循环
            remainder = self.queue_size - ptr
            self.queue_eeg[:, ptr:] = keys_eeg[:remainder].T
            self.queue_eye[:, ptr:] = keys_eye[:remainder].T
            ptr = 0
        else:
            remainder = batch_size

        self.queue_eeg[:, ptr:ptr + remainder] = keys_eeg[:remainder].T
        self.queue_eye[:, ptr:ptr + remainder] = keys_eye[:remainder].T
        ptr = (ptr + batch_size) % self.queue_size

        self.queue_ptr[0] = ptr

    def forward(self, feat1, feat2):
        batch_size = feat1.size(0)

        # 投影特征
        q1 = self.projection(feat1)  # EEG查询
        q1 = nn.functional.normalize(q1, dim=1)

        q2 = self.projection(feat2)  # Eye查询
        q2 = nn.functional.normalize(q2, dim=1)

        # 动量编码器前向传播（不计算梯度）
        with torch.no_grad():
            self._momentum_update()

            k1 = self.momentum_projection(feat1)  # EEG键
            k1 = nn.functional.normalize(k1, dim=1)

            k2 = self.momentum_projection(feat2)  # Eye键
            k2 = nn.functional.normalize(k2, dim=1)

        # 计算模态内对比损失
        # EEG模态对比
        l_pos_eeg = torch.einsum("nc,nc->n", [q1, k2]).unsqueeze(-1)  # 正样本：同一样本的EEG-Eye对
        l_neg_eeg = torch.einsum("nc,ck->nk", [q1, self.queue_eye.clone().detach()])  # 负样本：队列中的Eye特征

        # 对数损失
        logits_eeg = torch.cat([l_pos_eeg, l_neg_eeg], dim=1) / self.temperature
        labels_eeg = torch.zeros(batch_size, dtype=torch.long).to(feat1.device)
        loss_eeg = nn.functional.cross_entropy(logits_eeg, labels_eeg)

        # Eye模态对比
        l_pos_eye = torch.einsum("nc,nc->n", [q2, k1]).unsqueeze(-1)  # 正样本：同一样本的Eye-EEG对
        l_neg_eye = torch.einsum("nc,ck->nk", [q2, self.queue_eeg.clone().detach()])  # 负样本：队列中的EEG特征

        logits_eye = torch.cat([l_pos_eye, l_neg_eye], dim=1) / self.temperature
        labels_eye = torch.zeros(batch_size, dtype=torch.long).to(feat2.device)
        loss_eye = nn.functional.cross_entropy(logits_eye, labels_eye)

        # 总对比损失
        contrastive_loss = (loss_eeg + loss_eye) / 2

        # 更新队列
        self._dequeue_and_enqueue(k1, k2)

        return contrastive_loss, q1, q2

class CrossModalAlignment(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, queue_size=8192, momentum=0.999, temperature=0.1):
        super().__init__()

        # 使用MOCO风格的对比对齐
        self.moco_align = MoCoCrossModalAlignment(input_dim, hidden_dim, queue_size, momentum, temperature)

    def forward(self, feat1, feat2):
        # MOCO对比对齐损失
        contrastive_loss, aligned_feat1, aligned_feat2 = self.moco_align(feat1, feat2)

        # 总对齐损失
        alignment_loss = contrastive_loss  # 调整权重

        return alignment_loss, aligned_feat1, aligned_feat2
