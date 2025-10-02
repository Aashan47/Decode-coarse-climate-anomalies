
import torch
import torch.nn as nn

def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GELU(),
    )

class SmallUNet(nn.Module):
    def __init__(self, in_ch=4, base=32):
        super().__init__()
        self.d1 = conv_block(in_ch, base)
        self.p1 = nn.MaxPool2d(2)
        self.d2 = conv_block(base, base*2)
        self.p2 = nn.MaxPool2d(2)
        self.bott = conv_block(base*2, base*4)
        self.u2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.u1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.u2c = conv_block(base*4, base*2)
        self.u1c = conv_block(base*2+base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        d1 = self.d1(x)
        p1 = self.p1(d1)
        d2 = self.d2(p1)
        p2 = self.p2(d2)
        b = self.bott(p2)
        u2 = self.u2(b)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.u2c(u2)
        u1 = self.u1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.u1c(u1)
        return self.out(u1).squeeze(1)
