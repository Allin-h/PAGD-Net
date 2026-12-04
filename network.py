import torch
from torch import nn

from models.Classifier import Classifier
from models.ClassifierFusion import ClassifierFusion
from models.FeatureExtractor import EEGFeatureExtractor, EyeFeatureExtractor
from models.GRL import DomainClassifier
from models.MOCO import CrossModalAlignment


class Net(nn.Module):
    def __init__(self,
             eeg_input_size=(62, 5),
             d_model=64, n_heads=4, output_dim=128,
             eye_input_dim=31, n_classes=4, device="cpu",
             proto_dim=32, queue_size=8192, pseudo_threshold=0.95
        ):
        super().__init__()

        proj_dim = proto_dim
        self.n_classes = n_classes
        self.pseudo_threshold = pseudo_threshold

        self.proto = nn.Parameter(torch.randn(n_classes, proj_dim))
        self.proj = nn.Linear(output_dim, proj_dim)

        # 使用基于MOCO的跨模态对齐
        self.cross_modal_align = CrossModalAlignment(
            input_dim=output_dim,
            hidden_dim=proj_dim,
            queue_size=queue_size,
            momentum=0.999
        )

        self.encoder = Encoder(eeg_input_size, d_model, n_heads, output_dim, eye_input_dim, n_classes, device)
        self.gfn = FusionNet(input_dim1=proj_dim, input_dim2=proj_dim, output_dim=output_dim)
        self.domain = DomainClassifier(input_size=output_dim)
        self.classifier = Classifier(input_dim=output_dim, n_classes=n_classes)
        self.classifier_fusion = ClassifierFusion(n_classes=n_classes, )

    def forward(self, eeg, eye, y=None, batch_size=None, lambda_param=0):
        eeg, eye, eeg_domain, eye_domain, eeg_cls, eye_cls = self.encoder(eeg, eye)

        # 使用MOCO特征对齐
        align_loss, eeg_aligned, eye_aligned = self.cross_modal_align(eeg, eye)

        if y is not None:
            eeg_feat = self.proj(eeg)
            # eeg_feat= eeg_aligned
            eeg_src = eeg_feat[: batch_size]
            eeg_tgt = eeg_feat[batch_size: ]

            eeg_tgt, pseudo = pseudo_generator(
                eeg_tgt, eeg_cls[batch_size: ], k=self.pseudo_threshold
            )
            eeg_center = self.center(eeg_src, y[: batch_size]) + lambda_param * self.center(eeg_tgt, pseudo)

            eye_feat = self.proj(eye)
            eye_src = eye_feat[: batch_size]
            eye_tgt = eye_feat[batch_size: ]

            eye_tgt, pseudo = pseudo_generator(
                eye_tgt, eye_cls[batch_size: ], k=self.pseudo_threshold
            )
            eye_center = self.center(eye_src, y[: batch_size]) + lambda_param * self.center(eye_tgt, pseudo)

            center_loss = eeg_center + eye_center + align_loss
        else:
            center_loss = None

        gate_attn, fusion_out = self.gfn(eeg_aligned, eye_aligned)

        fusion_cls = self.classifier(fusion_out)

        cls = self.classifier_fusion(eeg_cls, eye_cls, fusion_cls)
        # return gate_attn, fusion_out, cls, eeg_domain, eye_domain, center_loss
        return {
            "gate_attn": gate_attn,
            "fusion_out": fusion_out,

            "cls": cls,
            "eeg_cls": eeg_cls,
            "eye_cls": eye_cls,
            "fusion_cls": fusion_cls,
            "center_loss": center_loss,

            "eeg_domain": eeg_domain,
            "eye_domain": eye_domain,
        }

    def center(self, features, labels):
        # 计算每个样本到对应类中心的距离
        centers_batch = self.proto[labels]
        if len(centers_batch) == 0:
            return 0
        else:
            center_loss = (features - centers_batch).pow(2).sum(1).mean()

            dists = []
            for i in range(self.n_classes):
                for j in range(i+1, self.n_classes):
                    dists.append(1. / (self.proto[i] - self.proto[j]).pow(2).sum())
            center_loss += sum(dists)
            return 0.5 * center_loss

class Encoder(nn.Module):
    def __init__(self, eeg_input_size=(62, 5), d_model=64, n_heads=4, output_dim=128, eye_input_dim=31, n_classes=4, device="cpu"):
        super().__init__()

        self.eeg_encoder = EEGFeatureExtractor(eeg_input_size, d_model, n_heads, output_dim, device)
        self.eye_encoder = EyeFeatureExtractor(input_dim=eye_input_dim, output_dim=output_dim, device=device)

        self.eeg_domain_classifier = DomainClassifier(input_size=output_dim)
        self.eye_domain_classifier = DomainClassifier(input_size=output_dim)

        self.eeg_classifier = Classifier(input_dim=output_dim, n_classes=n_classes)
        self.eye_classifier = Classifier(input_dim=output_dim, n_classes=n_classes)

    def forward(self, eeg, eye):
        eeg = self.eeg_encoder(eeg)
        eye = self.eye_encoder(eye)

        eeg_domain = self.eeg_domain_classifier(eeg)
        eye_domain = self.eye_domain_classifier(eye)

        eeg_cls = self.eeg_classifier(eeg)
        eye_cls = self.eye_classifier(eye)

        return eeg, eye, eeg_domain, eye_domain, eeg_cls, eye_cls

class FusionNet(nn.Module):
    def __init__(self, input_dim1=128, input_dim2=128, output_dim=128):
        super().__init__()
        self.linear1 = nn.Linear(input_dim1, output_dim)
        self.linear2 = nn.Linear(input_dim2, output_dim)

        self.gate = nn.Sequential(
            nn.BatchNorm1d(2 * output_dim),
            nn.Linear(2 * output_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, eeg, eye):
        out1 = self.linear1(eeg)   # eeg 经对齐后的表征
        out2 = self.linear2(eye)

        # 门控融合
        gate = self.gate(torch.cat([out1, out2], dim=-1))
        out = gate * out1 + (1 - gate) * out2
        #
        # # 直接融合
        # add_fusion = out1 + out2
        #
        # # 路由权重：由对齐质量决定。
        # # 如果对齐的好，则两种模态权重应该相近，即可以选择直接融合。
        # # 如果对齐的差，则需要根据具体EEG和eye模态进行权重学习。
        # sim = nn.functional.cosine_similarity(out1, out2, dim=-1)  # (B,)
        # route = torch.sigmoid(sim)
        # route = route.view(-1, 1)
        # out = route * add_fusion + (1 - route) * gate_fusion

        return gate, out

def pseudo_generator(tgt_feat, tgt_pre, k=0.95):
    tgt_pre = tgt_pre.softmax(-1)
    belief, idx = torch.max(tgt_pre, dim=-1).values, torch.max(tgt_pre, dim=-1).indices
    mask = belief >= k

    high_belief_feat = tgt_feat[mask]
    high_belief_label = idx[mask]
    # print(high_belief_feat.shape, high_belief_label.shape)
    return high_belief_feat, high_belief_label
