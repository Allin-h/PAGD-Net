from torch import nn
from torch.autograd import Function


# 梯度反转
class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, alpha=2.):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class DomainClassifier(nn.Module):
    def __init__(self, input_size=128, hidden_size=64, n_classes=2):
        super(DomainClassifier, self).__init__()

        self.grl = GradientReversal.apply
        self.module = nn.Sequential(
            nn.Linear(input_size, hidden_size, bias=True),
            nn.ReLU(),

            nn.Linear(hidden_size, n_classes, bias=True),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.module(self.grl(x))
