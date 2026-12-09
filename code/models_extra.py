# -*- coding: utf-8 -*-
"""Pembanding efisien tambahan (README 30.3): MobileNetV2, ShuffleNetV2, GhostNet versi CIFAR dengan satu pengali lebar `size/100`.

Adaptasi CIFAR (sama untuk ketiganya, mengikuti praktik umum untuk gambar 32x32): stem berlangkah 1; tidak ada maxpool (ShuffleNetV2); satu tahap
berlangkah 2 di awal diubah menjadi 1, sehingga total langkah = 8 (peta akhir 4x4), sama dengan versi MobileNetV3-small kami (models.make_mbv3small).
Pengali lebar `w` mengalikan SEMUA lebar kanal (termasuk lebar konvolusi akhir 1x1 dan kepala) dan dibulatkan ke kelipatan 4 (aturan _make_divisible
torchvision), agar kecocokan anggaran parameter dicapai oleh satu bilangan (README 30.3). Tanpa dropout. Bobot diinisialisasi bawaan PyTorch.
Referensi: MobileNetV2 (Sandler dkk., arXiv 1801.04381); ShuffleNetV2 (Ma dkk., arXiv 1807.11164; torchvision.models.shufflenetv2); GhostNet (Han dkk.,
arXiv 1911.11907; konfigurasi dan bagian-bagiannya mengikuti kode resmi huawei-noah/Efficient-AI-Backbones, ditulis ulang di sini).
Semua pasangan (Conv2d, BatchNorm2d) didaftarkan berurutan sehingga models.fuse_conv_bn dapat melipatnya saat penyebaran (parameter inferensi dihitung seperti model lain).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _div(v: float, d: int = 4) -> int:
    nv = max(d, int(v + d / 2) // d * d)
    if nv < 0.9 * v:
        nv += d
    return nv


# ------------------------------------------------------------------------------------------------ MobileNetV2
class _IR(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, t: int):
        super().__init__()
        hid = cin * t
        L = []
        if t != 1:
            L += [nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True)]
        L += [nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
              nn.Conv2d(hid, cout, 1, bias=False), nn.BatchNorm2d(cout)]
        self.block = nn.Sequential(*L)
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        y = self.block(x)
        return x + y if self.res else y


class MobileNetV2C(nn.Module):
    CFG = ((1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))   # (t, c, n, s); s=1 pada tahap 24 (CIFAR)

    def __init__(self, in_ch: int, nc: int, width: float):
        super().__init__()
        c0 = _div(32 * width)
        F = [nn.Conv2d(in_ch, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU6(inplace=True)]
        cin = c0
        for t, c, n, s in self.CFG:
            cout = _div(c * width)
            for i in range(n):
                F.append(_IR(cin, cout, s if i == 0 else 1, t))
                cin = cout
        last = _div(1280 * width)
        F += [nn.Conv2d(cin, last, 1, bias=False), nn.BatchNorm2d(last), nn.ReLU6(inplace=True)]
        self.features = nn.Sequential(*F)
        self.classifier = nn.Linear(last, nc)

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


# ------------------------------------------------------------------------------------------------ ShuffleNetV2
def make_shufflenetv2c(in_ch: int, nc: int, width: float) -> nn.Module:
    from torchvision.models.shufflenetv2 import ShuffleNetV2

    ch = [_div(c * width, 4) for c in (24, 116, 232, 464, 1024)]       # 1,0x = (24, 116, 232, 464, 1024); torchvision 0,5x = (24, 48, 96, 192, 1024)
    m = ShuffleNetV2([4, 8, 4], ch, num_classes=nc)
    m.conv1[0] = nn.Conv2d(in_ch, ch[0], 3, 1, 1, bias=False)           # langkah 1 (torchvision: 2)
    m.maxpool = nn.Identity()                                           # tanpa maxpool
    return m


# ------------------------------------------------------------------------------------------------ GhostNet
class _GM(nn.Module):
    """Modul Ghost (rasio 2, dw 3x3): setengah kanal dari konvolusi biasa, setengah dari konvolusi depthwise murah, digabung."""

    def __init__(self, cin: int, cout: int, k: int, relu: bool):
        super().__init__()
        self.cout = cout
        init = math.ceil(cout / 2)
        new = init                                                      # rasio 2: init * (rasio - 1)
        A = [nn.Conv2d(cin, init, k, 1, k // 2, bias=False), nn.BatchNorm2d(init)]
        B = [nn.Conv2d(init, new, 3, 1, 1, groups=init, bias=False), nn.BatchNorm2d(new)]
        if relu:
            A.append(nn.ReLU(inplace=True))
            B.append(nn.ReLU(inplace=True))
        self.primary_conv, self.cheap_operation = nn.Sequential(*A), nn.Sequential(*B)

    def forward(self, x):
        x1 = self.primary_conv(x)
        return torch.cat([x1, self.cheap_operation(x1)], 1)[:, :self.cout]


class _SE(nn.Module):
    def __init__(self, c: int, ratio: float = 0.25):
        super().__init__()
        r = _div(c * ratio, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(c, r, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.expand = nn.Conv2d(r, c, 1, bias=True)
        self.gate = nn.Hardsigmoid()

    def forward(self, x):
        return x * self.gate(self.expand(self.act(self.reduce(self.pool(x)))))


class _GB(nn.Module):
    def __init__(self, cin: int, mid: int, cout: int, k: int, stride: int, se: float):
        super().__init__()
        self.ghost1 = _GM(cin, mid, 1, True)
        self.stride = stride
        if stride > 1:
            self.conv_dw = nn.Conv2d(mid, mid, k, stride, k // 2, groups=mid, bias=False)
            self.bn_dw = nn.BatchNorm2d(mid)
        self.se = _SE(mid, se) if se > 0 else nn.Identity()
        self.ghost2 = _GM(mid, cout, 1, False)
        if cin == cout and stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cin, k, stride, k // 2, groups=cin, bias=False), nn.BatchNorm2d(cin),
                                          nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        r = x
        x = self.ghost1(x)
        if self.stride > 1:
            x = self.bn_dw(self.conv_dw(x))
        x = self.ghost2(self.se(x))
        return x + self.shortcut(r)


class GhostNetC(nn.Module):
    # (k, tengah, keluar, rasio SE, langkah); tahap (3, 48, 24) berlangkah 1 (asli 2) untuk 32x32
    CFG = ((3, 16, 16, 0, 1), (3, 48, 24, 0, 1), (3, 72, 24, 0, 1), (5, 72, 40, .25, 2), (5, 120, 40, .25, 1), (3, 240, 80, 0, 2), (3, 200, 80, 0, 1), (3, 184, 80, 0, 1),
           (3, 184, 80, 0, 1), (3, 480, 112, .25, 1), (3, 672, 112, .25, 1), (5, 672, 160, .25, 2), (5, 960, 160, 0, 1), (5, 960, 160, .25, 1), (5, 960, 160, 0, 1), (5, 960, 160, .25, 1))

    def __init__(self, in_ch: int, nc: int, width: float):
        super().__init__()
        c0 = _div(16 * width)
        F = [nn.Conv2d(in_ch, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU(inplace=True)]
        cin = c0
        for k, mid, out, se, s in self.CFG:
            cout = _div(out * width)
            F.append(_GB(cin, _div(mid * width), cout, k, s, se))
            cin = cout
        h1 = _div(960 * width)
        F += [nn.Conv2d(cin, h1, 1, bias=False), nn.BatchNorm2d(h1), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*F)
        h2 = _div(1280 * width)
        self.conv_head = nn.Conv2d(h1, h2, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(h2, nc)

    def forward(self, x):
        x = self.features(x).mean((2, 3), keepdim=True)
        return self.classifier(self.act(self.conv_head(x)).flatten(1))


# ------------------------------------------------------------------------------------------------ PLS-Net (Pyramid, Late-Share): rancangan baru milik kami (README 30.36)
# Prinsip dari temuan kami: (1) waktu latih mengikuti VOLUME AKTIVASI (terutama tahap beresolusi tinggi); (2) konvolusi padat 3x3 efisien, depthwise/elementwise terbatas memori;
# (3) berbagi bobot ala ECN murah HANYA di resolusi rendah (aktivasi per iterasi 16x lebih kecil di 8x8 daripada di 32x32). Maka: lebar kecil di resolusi tinggi, lebar besar di resolusi rendah,
# dan satu blok residual BERBAGI-BOBOT (BN terpisah per iterasi) diulang n kali di 8x8: kedalaman efektif tanpa tambahan parameter dan dengan aktivasi murah.
class _SharedRes(nn.Module):
    """Satu blok residual (kind 'basic': dua konv 3x3; 'bott': 1x1 - 3x3 - 1x1 dengan lebar tengah c/2) dengan BOBOT dipakai n kali; BN terpisah per iterasi, gamma BN terakhir diinisialisasi nol
    (blok = identitas di awal; stabil untuk n iterasi). BN per iterasi tidak dapat dilipat ke konvolusi bersama, sehingga dihitung sebagai parameter inferensi (seperti ECN)."""

    def __init__(self, c: int, n: int, kind: str = "basic", se: float = 0.0, dwit: bool = False, act: str = "relu", ir_e: int = 2, avgit: bool = False, anytime: bool = False):
        super().__init__()
        self.n, self.kind, self.avgit = n, kind, avgit
        # XA (README 30.124): profundidade variavel. anytime=True: no TREINO cada lote usa k ~ U{1..n} iteracoes (mesmo k para o lote); na AVALIACAO usa k_eval iteracoes (padrao n). Os BN por iteracao tornam a iteracao j
        # identica para qualquer profundidade total; o classificador e compartilhado entre profundidades. anytime=False: comportamento anterior bit a bit.
        self.anytime, self.k_eval = anytime, n
        self.act = torch.nn.functional.silu if act == "silu" else torch.relu       # XI (README 30.55): 'silu' so quando pedido; o padrao e identico ao anterior
        bnl = lambda ch: nn.ModuleList([nn.BatchNorm2d(ch) for _ in range(n)])  # noqa: E731
        if kind == "basic":
            self.conv1, self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.Conv2d(c, c, 3, 1, 1, bias=False)
            self.bn1, self.bn2 = bnl(c), bnl(c)
            last = self.bn2
        elif kind == "bott":
            h = c // 2
            self.conv1, self.conv2, self.conv3 = nn.Conv2d(c, h, 1, bias=False), nn.Conv2d(h, h, 3, 1, 1, bias=False), nn.Conv2d(h, c, 1, bias=False)
            self.bn1, self.bn2, self.bn3 = bnl(h), bnl(h), bnl(c)
            last = self.bn3
        elif kind == "single":  # XJ (README 30.71): UMA conv 3x3 por iteracao (residual), BN por iteracao, gamma da BN = 0; metade do custo por iteracao do bloco 'basic'
            self.conv1 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
            self.bn1 = bnl(c)
            last = self.bn1
        elif kind == "ir":      # XI: residual invertido (1x1 expande c -> c*ir_e, depthwise 3x3, 1x1 projeta), BN por iteracao, gamma da ultima BN = 0
            h = c * ir_e
            self.conv1, self.conv2, self.conv3 = nn.Conv2d(c, h, 1, bias=False), nn.Conv2d(h, h, 3, 1, 1, groups=h, bias=False), nn.Conv2d(h, c, 1, bias=False)
            self.bn1, self.bn2, self.bn3 = bnl(h), bnl(h), bnl(c)
            last = self.bn3
        elif kind in ("sfast", "bfast", "irfast"):
            # XL (README 30.109): variantes 'rapidas' = BN COMPARTILHADA entre as iteracoes (dobravel na conv na inferencia: uma conv com vies) + escala por canal e por iteracao `g_k` (inicio 0 = identidade) aplicada na soma
            # residual por UM unico kernel (torch.addcmul): menos operacoes por iteracao (sfast 3, bfast 5, irfast 7 contra 4, 7 e 10); registro conv1, bn1, conv2, bn2, ... CONSECUTIVO para que fuse_conv_bn os dobre
            self.conv1, self.bn1 = nn.Conv2d(c, c if kind != "irfast" else c * ir_e, 3 if kind == "sfast" else (3 if kind == "bfast" else 1), 1, 1 if kind != "irfast" else 0, bias=False), nn.BatchNorm2d(c if kind != "irfast" else c * ir_e)
            if kind == "bfast":
                self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
            if kind == "irfast":
                h = c * ir_e
                self.conv2, self.bn2 = nn.Conv2d(h, h, 3, 1, 1, groups=h, bias=False), nn.BatchNorm2d(h)
                self.conv3, self.bn3 = nn.Conv2d(h, c, 1, bias=False), nn.BatchNorm2d(c)
            self.g = nn.ParameterList([nn.Parameter(torch.zeros(1, c, 1, 1)) for _ in range(n)])
            last = ()
        else:
            raise ValueError(kind)
        for b in last:
            nn.init.zeros_(b.weight)
        # XI (README 30.55): opcoes novas, criadas SO quando pedidas (as variantes antigas ficam identicas bit a bit): depthwise 3x3 SEM compartilhamento por iteracao (dwit) e SE (canal) compartilhado
        self.dw = nn.ModuleList([nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False) for _ in range(n)]) if dwit else None
        self.se = _SE(c, se) if se > 0 else None

    def forward(self, x):
        act = self.act
        acc = None
        n_use = self.n
        if self.anytime:
            n_use = int(torch.randint(1, self.n + 1, (1,)).item()) if self.training else self.k_eval
        for k in range(n_use):
            if self.kind in ("sfast", "bfast", "irfast"):
                y = self.bn1(self.conv1(x))
                if self.kind != "sfast":
                    y = self.bn2(self.conv2(act(y)))
                if self.kind == "irfast":
                    y = self.bn3(self.conv3(act(y)))
                x = act(torch.addcmul(x, y, self.g[k]))
                continue
            if self.kind == "single":
                y = self.bn1[k](self.conv1(x))
            else:
                y = act(self.bn1[k](self.conv1(x)))
                if self.kind == "basic":
                    y = self.bn2[k](self.conv2(y))
                else:
                    y = act(self.bn2[k](self.conv2(y)))
                    y = self.bn3[k](self.conv3(y))
            if self.dw is not None:
                y = self.dw[k](y)
            if self.se is not None:
                y = self.se(y)
            x = act(x + y)
            if self.avgit:      # XJ: media das saidas de todas as iteracoes (sem custo de parametros)
                acc = x if acc is None else acc + x
        return acc / self.n if self.avgit else x


class PLSNet(nn.Module):
    """stem ('s1': konv 3x3 langkah 1 di 32x32; 's2d': PixelUnshuffle(2) tanpa kehilangan informasi lalu konv 3x3 di 16x16, satu langkah-2 lebih sedikit sesudahnya), tahap 1 (n1 blok dasar, c1),
    tahap 2 (blok dasar langkah 2, c2), masuk tahap 3 (konv 3x3, c3, hasil 8x8), blok berbagi-bobot (n kali) di 8x8, GAP, linear."""

    def __init__(self, in_ch: int, nc: int, c=(16, 32, 64), stem: str = "s1", share: int = 3, n1: int = 1, kind: str = "basic", share2: int = 0, share1: int = 0,
                 se: float = 0.0, dwit: bool = False, act: str = "relu", ir_e: int = 2, head: int = 0, fuse2: bool = False, rep12: bool = False, avgit: bool = False, anytime: bool = False):
        super().__init__()
        from models import BasicBlock, RepBlock

        c1, c2, c3 = c
        stem_stride = 1
        if stem == "s1":
            self.unshuffle, st_in, s3 = None, in_ch, 2
        elif stem == "s2d":
            self.unshuffle, st_in, s3 = nn.PixelUnshuffle(2), in_ch * 4, 1
        elif stem == "s2c":      # XS64 (README 30.165): entradas 64x64; conv 3x3 de passo 2 no stem, depois identico a "s1" em 32x32 (mesmos parametros; o bloco compartilhado fica em 8x8)
            self.unshuffle, st_in, s3, stem_stride = None, in_ch, 2, 2
        else:
            raise ValueError(stem)
        self.stem = nn.Sequential(nn.Conv2d(st_in, c1, 3, stem_stride, 1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True))
        # share1 > 0 (ablasi de posicao XP, README 30.48): o bloco do estagio 1 (32x32) vira um bloco compartilhado repetido share1 vezes (BN por iteracao); share1 = 0 mantem o comportamento anterior
        self.stage1 = _SharedRes(c1, share1, "basic") if share1 > 0 else nn.Sequential(*[BasicBlock(c1, c1, 1) for _ in range(n1)])
        self.stage2 = BasicBlock(c1, c2, 2)
        if rep12:       # XJ (README 30.71): estagios 1 e 2 em blocos reparametrizaveis (3x3 + 1x1 + identidade no treino; uma unica conv 3x3 na inferencia); so quando pedido (variantes antigas identicas bit a bit)
            self.stage1 = nn.Sequential(*[nn.Sequential(RepBlock(c1, c1, 1), RepBlock(c1, c1, 1)) for _ in range(n1)])
            self.stage2 = nn.Sequential(RepBlock(c1, c2, 2), RepBlock(c2, c2, 1))
        self.shared2 = _SharedRes(c2, share2, "basic") if share2 > 0 else nn.Identity()      # (putaran 2, XN3) bloco compartilhado tambem em 16x16
        self.entry = nn.Sequential(nn.Conv2d(c2, c3, 3, s3, 1, bias=False), nn.BatchNorm2d(c3), nn.ReLU(inplace=True))
        self.shared = _SharedRes(c3, share, kind, se=se, dwit=dwit, act=act, ir_e=ir_e, avgit=avgit, anytime=anytime)
        # XI (README 30.55): cabeca com expansao 1x1 (head > 0) e fusao multi-escala do GAP do estagio 2 (fuse2); criados SO quando pedidos (variantes antigas identicas bit a bit)
        d = c3
        self.head = None
        if head > 0:
            self.head = nn.Sequential(nn.Conv2d(c3, head, 1, bias=False), nn.BatchNorm2d(head), nn.ReLU(inplace=True))
            d = head
        self.fuse2 = fuse2
        self.fc = nn.Linear(d + (c2 if fuse2 else 0), nc)

    def deploy(self):       # XJ: unifica os RepBlock (no-op quando nao ha nenhum)
        from models import RepBlock
        for m in [m for m in self.modules() if isinstance(m, RepBlock) and not m.deployed]:
            m.deploy()

    def forward(self, x):
        if self.unshuffle is not None:
            x = self.unshuffle(x)
        x2 = self.shared2(self.stage2(self.stage1(self.stem(x))))
        x3 = self.shared(self.entry(x2))
        if self.head is not None:
            x3 = self.head(x3)
        f = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(x3, 1), 1)
        if self.fuse2:
            f = torch.cat([torch.flatten(torch.nn.functional.adaptive_avg_pool2d(x2, 1), 1), f], 1)
        return self.fc(f)


# id da variante -> configuracao (estudo XN, README 30.36). Todas <= 117.450 parametros de inferencia (verificado por tools de contagem antes de qualquer execucao).
PLS_VARIANTS = {
    1: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic"),     # A: desenho proposto
    2: dict(c=(16, 32, 64), stem="s1", share=1, n1=1, kind="basic"),     # controle: sem repeticao (mesmos parametros)
    3: dict(c=(16, 32, 64), stem="s1", share=2, n1=1, kind="basic"),
    4: dict(c=(16, 32, 64), stem="s1", share=3, n1=0, kind="basic"),     # sem bloco no estagio 1 (corte de volume)
    5: dict(c=(24, 32, 56), stem="s2d", share=3, n1=1, kind="basic"),    # S2D: volume menor
    6: dict(c=(16, 32, 128), stem="s1", share=3, n1=1, kind="bott"),     # bloco compartilhado em gargalo, largo (128) no estagio de 8x8
    7: dict(c=(16, 32, 128), stem="s2d", share=3, n1=1, kind="bott"),    # idem com S2D
    # putaran 2 (XN3, README 30.37): dirigido pelo ranking de VALIDACAO de XN1 (compartilhar ajuda; bloco de estagio 1 quase nao ajuda; S2D e bottleneck nao ajudam)
    8: dict(c=(16, 32, 64), stem="s1", share=4, n1=0, kind="basic"),
    9: dict(c=(16, 32, 64), stem="s1", share=5, n1=0, kind="basic"),
    10: dict(c=(16, 32, 64), stem="s1", share=4, n1=1, kind="basic"),
    11: dict(c=(24, 32, 64), stem="s1", share=3, n1=0, kind="basic"),
    12: dict(c=(16, 32, 56), stem="s1", share=3, n1=0, kind="basic", share2=2),   # compartilhamento tambem em 16x16 (c3 menor para caber no orcamento)
    # ablasi de POSICAO (XP, README 30.48): mesmos parametros e larguras (16, 32, 56); so muda ONDE o bloco compartilhado e repetido 3 vezes (nos tres estagios existe um bloco compartilhado, aplicado 1 ou 3 vezes)
    21: dict(c=(16, 32, 56), stem="s1", share=1, n1=0, kind="basic", share1=1, share2=1),   # P0: sem repeticao
    22: dict(c=(16, 32, 56), stem="s1", share=1, n1=0, kind="basic", share1=3, share2=1),   # P32: repeticao em 32x32
    23: dict(c=(16, 32, 56), stem="s1", share=1, n1=0, kind="basic", share1=1, share2=3),   # P16: repeticao em 16x16
    24: dict(c=(16, 32, 56), stem="s1", share=3, n1=0, kind="basic", share1=1, share2=1),   # P8: repeticao em 8x8
    # estudo XI de MELHORIA (README 30.55): 12 variantes novas, cada uma = v1 com UM mecanismo (31 a 35) ou realocacao de largura (36 a 40) ou combinacao (41, 42); todas <= 117.450 parametros em todos os datasets
    31: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", se=0.25),             # SE (canal) no bloco compartilhado
    32: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", dwit=True),           # depthwise 3x3 proprio por iteracao (compartilhamento parcial)
    33: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", act="silu"),          # SiLU no bloco compartilhado
    34: dict(c=(16, 32, 64), stem="s1", share=6, n1=1, kind="basic"),                      # 6 iteracoes em 8x8 (mais profundidade efetiva)
    35: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", fuse2=True),          # fusao multi-escala: GAP do estagio 2 + GAP do estagio 3
    36: dict(c=(16, 40, 56), stem="s1", share=3, n1=1, kind="basic"),                      # estagio 2 mais largo (40 = multiplo de 8; = 37 com c2 maior)
    37: dict(c=(16, 32, 56), stem="s1", share=3, n1=1, kind="basic"),                      # controle de 38 (c3 = 56 sem cabeca)
    38: dict(c=(16, 32, 56), stem="s1", share=3, n1=1, kind="basic", head=96),            # cabeca de expansao 1x1 (56 -> 96) antes do GAP
    39: dict(c=(16, 32, 96), stem="s1", share=3, n1=1, kind="ir", ir_e=3),                 # estagio final largo com bloco residual invertido compartilhado (expansao 3)
    40: dict(c=(16, 32, 112), stem="s1", share=3, n1=1, kind="ir", ir_e=2),                # idem, mais largo
    41: dict(c=(16, 40, 56), stem="s1", share=3, n1=1, kind="basic", se=0.25, dwit=True, fuse2=True),                  # = 36 + mecanismos baratos (SE, depthwise por iteracao, fusao)
    42: dict(c=(16, 40, 56), stem="s1", share=3, n1=1, kind="basic", head=96, se=0.25, fuse2=True),                   # = 36 + cabeca + SE + fusao
    # XJ: segunda rodada de MELHORIA (README 30.71), cada variante = v1 com UM mecanismo (51 a 53), combinacao (54) ou realocacao de largura que tambem cabe em 200 classes (55)
    51: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", rep12=True),                    # estagios 1 e 2 reparametrizaveis (custo de inferencia igual ou menor)
    52: dict(c=(16, 32, 80), stem="s1", share=4, n1=1, kind="single"),                               # iteracao de UMA conv 3x3, 4 iteracoes, estagio final 80 (alinhado a 16)
    53: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", avgit=True),                    # media das saidas das iteracoes
    54: dict(c=(16, 32, 64), stem="s1", share=3, n1=1, kind="basic", rep12=True, avgit=True),        # 51 + 53
    55: dict(c=(16, 48, 48), stem="s1", share=3, n1=1, kind="basic"),                                # larguras (16, 48, 48): cabe no teto em 200 classes (106.280 par.); usado tambem no Tiny-ImageNet (XD2)
    # XU (README 30.85): PLS-Net 'nano' no slot de 5 mil parametros (<= 5.250 par. de inferencia em 10 classes; ECN b5 do slot S5 tem 5.136). Larguras muito estreitas; mais iteracoes do bloco compartilhado em 8x8 (o custo em parametros e so a BN por iteracao)
    61: dict(c=(8, 8, 12), stem="s1", share=3, n1=1, kind="single"),     # 5.006 par.
    62: dict(c=(8, 8, 12), stem="s1", share=6, n1=1, kind="single"),     # 5.078: seis iteracoes
    63: dict(c=(8, 8, 12), stem="s1", share=3, n1=0, kind="basic"),      # 5.206: duas convs por iteracao, sem bloco no estagio 1
    64: dict(c=(8, 8, 16), stem="s1", share=3, n1=0, kind="single"),     # 5.202: topo mais largo
    65: dict(c=(8, 8, 16), stem="s1", share=6, n1=0, kind="ir"),         # 5.074: residual invertido (depthwise), seis iteracoes
    66: dict(c=(8, 12, 12), stem="s1", share=3, n1=0, kind="ir"),        # 5.106
    67: dict(c=(8, 8, 16), stem="s1", share=6, n1=1, kind="bott"),       # 5.186: gargalo, seis iteracoes
    68: dict(c=(12, 12, 8), stem="s1", share=6, n1=0, kind="single"),    # 4.742: largo no inicio, estreito no topo
    # XV (README 30.89): classes de peso 10 mil (1001-1020), 15 mil (1101-1120) e 445 mil em CIFAR-100 (1201-1211). Amostra com semente fixa (random.Random(20261113)) da grade enumerada (tipo do bloco, larguras, n1, iteracoes) com parametros de inferencia na janela da classe
    1001: dict(c=(12, 16, 12), stem="s1", share=6, n1=0, kind="basic"),     # XV S10: 9,358 par.
    1002: dict(c=(8, 12, 16), stem="s1", share=6, n1=0, kind="basic"),     # XV S10: 9,422 par.
    1003: dict(c=(12, 12, 12), stem="s1", share=3, n1=1, kind="basic"),     # XV S10: 9,898 par.
    1004: dict(c=(16, 16, 12), stem="s1", share=3, n1=0, kind="basic"),     # XV S10: 9,966 par.
    1005: dict(c=(12, 12, 12), stem="s1", share=6, n1=1, kind="basic"),     # XV S10: 10,042 par.
    1006: dict(c=(8, 8, 32), stem="s1", share=6, n1=1, kind="bott"),     # XV S10: 9,394 par.
    1007: dict(c=(8, 24, 8), stem="s1", share=6, n1=0, kind="bott"),     # XV S10: 9,626 par.
    1008: dict(c=(12, 12, 20), stem="s1", share=3, n1=1, kind="bott"),     # XV S10: 9,654 par.
    1009: dict(c=(12, 12, 20), stem="s1", share=6, n1=1, kind="bott"),     # XV S10: 9,894 par.
    1010: dict(c=(12, 16, 24), stem="s1", share=3, n1=0, kind="bott"),     # XV S10: 10,498 par.
    1011: dict(c=(8, 16, 16), stem="s1", share=3, n1=1, kind="ir"),     # XV S10: 9,306 par.
    1012: dict(c=(12, 16, 8), stem="s1", share=6, n1=1, kind="ir"),     # XV S10: 9,354 par.
    1013: dict(c=(12, 12, 24), stem="s1", share=3, n1=0, kind="ir"),     # XV S10: 9,430 par.
    1014: dict(c=(12, 12, 16), stem="s1", share=3, n1=1, kind="ir"),     # XV S10: 9,430 par.
    1015: dict(c=(8, 12, 24), stem="s1", share=3, n1=1, kind="ir"),     # XV S10: 10,006 par.
    1016: dict(c=(12, 12, 20), stem="s1", share=6, n1=0, kind="single"),     # XV S10: 9,338 par.
    1017: dict(c=(12, 16, 16), stem="s1", share=6, n1=0, kind="single"),     # XV S10: 9,594 par.
    1018: dict(c=(8, 24, 8), stem="s1", share=6, n1=0, kind="single"),     # XV S10: 9,898 par.
    1019: dict(c=(16, 16, 16), stem="s1", share=3, n1=0, kind="single"),     # XV S10: 10,250 par.
    1020: dict(c=(12, 16, 12), stem="s1", share=3, n1=1, kind="single"),     # XV S10: 10,462 par.
    1101: dict(c=(12, 24, 12), stem="s1", share=6, n1=0, kind="basic"),     # XV S15: 14,086 par.
    1102: dict(c=(12, 16, 16), stem="s1", share=3, n1=1, kind="basic"),     # XV S15: 14,514 par.
    1103: dict(c=(16, 24, 12), stem="s1", share=3, n1=0, kind="basic"),     # XV S15: 15,014 par.
    1104: dict(c=(16, 24, 12), stem="s1", share=6, n1=0, kind="basic"),     # XV S15: 15,158 par.
    1105: dict(c=(8, 8, 24), stem="s1", share=3, n1=1, kind="basic"),     # XV S15: 15,290 par.
    1106: dict(c=(8, 16, 32), stem="s1", share=6, n1=1, kind="bott"),     # XV S15: 14,090 par.
    1107: dict(c=(8, 12, 40), stem="s1", share=3, n1=1, kind="bott"),     # XV S15: 14,134 par.
    1108: dict(c=(16, 24, 16), stem="s1", share=3, n1=0, kind="bott"),     # XV S15: 14,210 par.
    1109: dict(c=(12, 24, 20), stem="s1", share=3, n1=0, kind="bott"),     # XV S15: 14,562 par.
    1110: dict(c=(16, 24, 20), stem="s1", share=3, n1=0, kind="bott"),     # XV S15: 15,634 par.
    1111: dict(c=(16, 16, 16), stem="s1", share=6, n1=1, kind="ir"),     # XV S15: 14,762 par.
    1112: dict(c=(16, 24, 16), stem="s1", share=3, n1=0, kind="ir"),     # XV S15: 14,978 par.
    1113: dict(c=(16, 24, 16), stem="s1", share=6, n1=0, kind="ir"),     # XV S15: 15,458 par.
    1114: dict(c=(8, 12, 40), stem="s1", share=3, n1=0, kind="ir"),     # XV S15: 15,606 par.
    1115: dict(c=(8, 24, 20), stem="s1", share=3, n1=1, kind="ir"),     # XV S15: 15,678 par.
    1116: dict(c=(12, 16, 20), stem="s1", share=3, n1=1, kind="single"),     # XV S15: 14,054 par.
    1117: dict(c=(12, 24, 16), stem="s1", share=6, n1=0, kind="single"),     # XV S15: 14,610 par.
    1118: dict(c=(8, 32, 8), stem="s1", share=3, n1=0, kind="single"),     # XV S15: 15,122 par.
    1119: dict(c=(8, 24, 20), stem="s1", share=3, n1=0, kind="single"),     # XV S15: 15,670 par.
    1120: dict(c=(16, 24, 16), stem="s1", share=6, n1=0, kind="single"),     # XV S15: 15,682 par.
    1201: dict(c=(40, 48, 128), stem="s1", share=6, n1=1, kind="basic"),     # XV big: 436,388 par.
    1202: dict(c=(32, 48, 128), stem="s1", share=3, n1=2, kind="basic"),     # XV big: 438,900 par.
    1203: dict(c=(40, 96, 96), stem="s1", share=6, n1=2, kind="basic"),     # XV big: 441,444 par.
    1204: dict(c=(24, 48, 256), stem="s1", share=3, n1=2, kind="bott"),     # XV big: 406,516 par.
    1205: dict(c=(32, 96, 192), stem="s1", share=6, n1=1, kind="bott"),     # XV big: 443,140 par.
    1206: dict(c=(32, 80, 192), stem="s1", share=3, n1=2, kind="ir"),     # XV big: 435,732 par.
    1207: dict(c=(32, 80, 192), stem="s1", share=6, n1=2, kind="ir"),     # XV big: 441,492 par.
    1208: dict(c=(24, 64, 160), stem="s1", share=6, n1=2, kind="single"),     # XV big: 414,660 par.
    1209: dict(c=(32, 64, 160), stem="s1", share=6, n1=1, kind="single"),     # XV big: 417,668 par.
    1210: dict(c=(40, 64, 160), stem="s1", share=3, n1=2, kind="single"),     # XV big: 461,316 par.
    1211: dict(c=(32, 64, 128), stem="s1", share=3, n1=1, kind="basic"),     # XV big: v1 com larguras x2 (referencia natural; 460.132 par. em 100 classes)
    # XZ (README 30.93): amostra com semente fixa (random.Random(20261114)) da grade de desenhos (tipo de bloco, ir_e, larguras, n1, iteracoes) com parametros de inferencia em 105.000-117.450 (ids 2001-2036) e 4.500-5.250 (ids 2101-2120), 10 classes
    2001: dict(c=(12, 32, 64), stem="s1", share=4, n1=0, kind="basic"),     # XZ 117: 107,386 par.
    2002: dict(c=(16, 32, 64), stem="s1", share=3, n1=0, kind="basic"),     # XZ 117: 108,522 par.
    2003: dict(c=(12, 32, 64), stem="s1", share=3, n1=1, kind="basic"),     # XZ 117: 109,746 par.
    2004: dict(c=(12, 32, 64), stem="s1", share=4, n1=1, kind="basic"),     # XZ 117: 110,002 par.
    2005: dict(c=(20, 32, 64), stem="s1", share=4, n1=0, kind="basic"),     # XZ 117: 110,170 par.
    2006: dict(c=(24, 24, 64), stem="s1", share=3, n1=1, kind="basic"),     # XZ 117: 111,138 par.
    2007: dict(c=(16, 48, 96), stem="s1", share=3, n1=1, kind="bott"),     # XZ 117: 107,290 par.
    2008: dict(c=(16, 32, 128), stem="s1", share=4, n1=0, kind="bott"),     # XZ 117: 108,458 par.
    2009: dict(c=(24, 40, 112), stem="s1", share=3, n1=0, kind="bott"),     # XZ 117: 108,466 par.
    2010: dict(c=(12, 32, 128), stem="s1", share=3, n1=1, kind="bott"),     # XZ 117: 109,170 par.
    2011: dict(c=(20, 64, 64), stem="s1", share=4, n1=1, kind="bott"),     # XZ 117: 109,570 par.
    2012: dict(c=(24, 64, 64), stem="s1", share=3, n1=1, kind="bott"),     # XZ 117: 115,162 par.
    2013: dict(c=(12, 32, 112), stem="s1", share=4, n1=1, kind="ir", ir_e=2),     # XZ 117: 106,274 par.
    2014: dict(c=(20, 64, 64), stem="s1", share=3, n1=0, kind="ir", ir_e=2),     # XZ 117: 107,450 par.
    2015: dict(c=(24, 32, 112), stem="s1", share=6, n1=0, kind="ir", ir_e=2),     # XZ 117: 110,074 par.
    2016: dict(c=(16, 24, 128), stem="s1", share=3, n1=1, kind="ir", ir_e=2),     # XZ 117: 114,930 par.
    2017: dict(c=(20, 24, 128), stem="s1", share=6, n1=0, kind="ir", ir_e=2),     # XZ 117: 115,202 par.
    2018: dict(c=(16, 24, 128), stem="s1", share=4, n1=1, kind="ir", ir_e=2),     # XZ 117: 116,210 par.
    2019: dict(c=(12, 32, 96), stem="s1", share=4, n1=0, kind="ir", ir_e=3),     # XZ 117: 105,466 par.
    2020: dict(c=(24, 32, 96), stem="s1", share=3, n1=0, kind="ir", ir_e=3),     # XZ 117: 108,298 par.
    2021: dict(c=(20, 48, 80), stem="s1", share=3, n1=0, kind="ir", ir_e=3),     # XZ 117: 110,410 par.
    2022: dict(c=(12, 32, 96), stem="s1", share=6, n1=1, kind="ir", ir_e=3),     # XZ 117: 110,770 par.
    2023: dict(c=(20, 48, 80), stem="s1", share=4, n1=0, kind="ir", ir_e=3),     # XZ 117: 111,530 par.
    2024: dict(c=(20, 32, 96), stem="s1", share=4, n1=1, kind="ir", ir_e=3),     # XZ 117: 115,490 par.
    2025: dict(c=(20, 32, 80), stem="s1", share=3, n1=1, kind="ir", ir_e=4),     # XZ 117: 105,842 par.
    2026: dict(c=(20, 32, 80), stem="s1", share=6, n1=1, kind="ir", ir_e=4),     # XZ 117: 110,162 par.
    2027: dict(c=(24, 48, 64), stem="s1", share=6, n1=1, kind="ir", ir_e=4),     # XZ 117: 113,834 par.
    2028: dict(c=(16, 40, 80), stem="s1", share=3, n1=1, kind="ir", ir_e=4),     # XZ 117: 114,098 par.
    2029: dict(c=(24, 40, 80), stem="s1", share=4, n1=0, kind="ir", ir_e=4),     # XZ 117: 114,322 par.
    2030: dict(c=(16, 40, 80), stem="s1", share=4, n1=1, kind="ir", ir_e=4),     # XZ 117: 115,538 par.
    2031: dict(c=(16, 40, 80), stem="s1", share=6, n1=0, kind="single"),     # XZ 117: 109,618 par.
    2032: dict(c=(24, 40, 80), stem="s1", share=4, n1=0, kind="single"),     # XZ 117: 112,722 par.
    2033: dict(c=(12, 24, 96), stem="s1", share=6, n1=0, kind="single"),     # XZ 117: 114,370 par.
    2034: dict(c=(20, 24, 96), stem="s1", share=6, n1=0, kind="single"),     # XZ 117: 116,514 par.
    2035: dict(c=(24, 24, 96), stem="s1", share=3, n1=0, kind="single"),     # XZ 117: 117,010 par.
    2036: dict(c=(24, 24, 96), stem="s1", share=4, n1=0, kind="single"),     # XZ 117: 117,202 par.
    2101: dict(c=(8, 8, 8), stem="s1", share=4, n1=1, kind="basic"),     # XZ 5k: 4,586 par.
    2102: dict(c=(6, 8, 12), stem="s1", share=4, n1=0, kind="basic"),     # XZ 5k: 5,038 par.
    2103: dict(c=(6, 8, 12), stem="s1", share=6, n1=0, kind="basic"),     # XZ 5k: 5,134 par.
    2104: dict(c=(6, 8, 20), stem="s1", share=6, n1=0, kind="bott"),     # XZ 5k: 4,698 par.
    2105: dict(c=(6, 12, 12), stem="s1", share=3, n1=1, kind="bott"),     # XZ 5k: 4,930 par.
    2106: dict(c=(6, 8, 20), stem="s1", share=3, n1=1, kind="bott"),     # XZ 5k: 5,118 par.
    2107: dict(c=(6, 8, 20), stem="s1", share=4, n1=1, kind="bott"),     # XZ 5k: 5,198 par.
    2108: dict(c=(8, 8, 16), stem="s1", share=3, n1=0, kind="ir", ir_e=2),     # XZ 5k: 4,594 par.
    2109: dict(c=(12, 12, 8), stem="s1", share=3, n1=0, kind="ir", ir_e=2),     # XZ 5k: 4,710 par.
    2110: dict(c=(12, 12, 8), stem="s1", share=6, n1=0, kind="ir", ir_e=2),     # XZ 5k: 4,950 par.
    2111: dict(c=(8, 12, 12), stem="s1", share=4, n1=0, kind="ir", ir_e=2),     # XZ 5k: 5,226 par.
    2112: dict(c=(8, 8, 8), stem="s1", share=6, n1=1, kind="ir", ir_e=3),     # XZ 5k: 4,578 par.
    2113: dict(c=(6, 8, 12), stem="s1", share=3, n1=1, kind="ir", ir_e=3),     # XZ 5k: 4,606 par.
    2114: dict(c=(6, 12, 8), stem="s1", share=3, n1=1, kind="ir", ir_e=3),     # XZ 5k: 4,778 par.
    2115: dict(c=(8, 12, 8), stem="s1", share=3, n1=0, kind="ir", ir_e=4),     # XZ 5k: 4,710 par.
    2116: dict(c=(10, 12, 8), stem="s1", share=3, n1=0, kind="ir", ir_e=4),     # XZ 5k: 5,006 par.
    2117: dict(c=(6, 12, 8), stem="s1", share=3, n1=1, kind="ir", ir_e=4),     # XZ 5k: 5,074 par.
    2118: dict(c=(12, 12, 8), stem="s1", share=4, n1=0, kind="single"),     # XZ 5k: 4,710 par.
    2119: dict(c=(6, 8, 16), stem="s1", share=4, n1=0, kind="single"),     # XZ 5k: 5,018 par.
    2120: dict(c=(6, 8, 16), stem="s1", share=6, n1=0, kind="single"),     # XZ 5k: 5,082 par.
    # XH (README 30.104): amostra com semente fixa (random.Random(20261115)) da grade 'ir' (ir_e 4, 5, 6; c1 16-24, c2 32-56, c3 64-112, n1 1-2, iteracoes 3-4) com parametros de inferencia em 105.000-117.450, 10 classes (ids 2201-2224)
    2201: dict(c=(20, 48, 64), stem="s1", share=3, n1=1, kind="ir", ir_e=4),     # XH 117: 105,170 par.
    2202: dict(c=(24, 48, 64), stem="s1", share=3, n1=1, kind="ir", ir_e=4),     # XH 117: 110,378 par.
    2203: dict(c=(24, 32, 80), stem="s1", share=4, n1=1, kind="ir", ir_e=4),     # XH 117: 111,850 par.
    2204: dict(c=(20, 48, 64), stem="s1", share=3, n1=2, kind="ir", ir_e=4),     # XH 117: 112,410 par.
    2205: dict(c=(20, 32, 80), stem="s1", share=3, n1=2, kind="ir", ir_e=4),     # XH 117: 113,082 par.
    2206: dict(c=(20, 40, 72), stem="s1", share=4, n1=2, kind="ir", ir_e=4),     # XH 117: 113,530 par.
    2207: dict(c=(16, 48, 72), stem="s1", share=4, n1=1, kind="ir", ir_e=4),     # XH 117: 114,802 par.
    2208: dict(c=(16, 32, 88), stem="s1", share=4, n1=1, kind="ir", ir_e=4),     # XH 117: 117,298 par.
    2209: dict(c=(24, 32, 64), stem="s1", share=3, n1=2, kind="ir", ir_e=5),     # XH 117: 105,706 par.
    2210: dict(c=(24, 40, 64), stem="s1", share=3, n1=1, kind="ir", ir_e=5),     # XH 117: 107,026 par.
    2211: dict(c=(24, 32, 64), stem="s1", share=4, n1=2, kind="ir", ir_e=5),     # XH 117: 107,114 par.
    2212: dict(c=(24, 40, 64), stem="s1", share=4, n1=1, kind="ir", ir_e=5),     # XH 117: 108,434 par.
    2213: dict(c=(24, 32, 72), stem="s1", share=4, n1=1, kind="ir", ir_e=5),     # XH 117: 111,034 par.
    2214: dict(c=(16, 40, 72), stem="s1", share=3, n1=1, kind="ir", ir_e=5),     # XH 117: 112,562 par.
    2215: dict(c=(16, 48, 64), stem="s1", share=4, n1=2, kind="ir", ir_e=5),     # XH 117: 116,122 par.
    2216: dict(c=(24, 40, 64), stem="s1", share=3, n1=2, kind="ir", ir_e=5),     # XH 117: 117,442 par.
    2217: dict(c=(16, 40, 64), stem="s1", share=3, n1=1, kind="ir", ir_e=6),     # XH 117: 107,362 par.
    2218: dict(c=(20, 32, 64), stem="s1", share=3, n1=2, kind="ir", ir_e=6),     # XH 117: 107,498 par.
    2219: dict(c=(16, 32, 72), stem="s1", share=3, n1=1, kind="ir", ir_e=6),     # XH 117: 112,770 par.
    2220: dict(c=(20, 40, 64), stem="s1", share=4, n1=1, kind="ir", ir_e=6),     # XH 117: 113,338 par.
    2221: dict(c=(16, 32, 72), stem="s1", share=4, n1=1, kind="ir", ir_e=6),     # XH 117: 114,642 par.
    2222: dict(c=(24, 40, 64), stem="s1", share=3, n1=1, kind="ir", ir_e=6),     # XH 117: 116,562 par.
    2223: dict(c=(24, 32, 64), stem="s1", share=4, n1=2, kind="ir", ir_e=6),     # XH 117: 116,906 par.
    2224: dict(c=(16, 32, 72), stem="s1", share=3, n1=2, kind="ir", ir_e=6),     # XH 117: 117,410 par.
    # XM (README 30.105): amostra com semente fixa (random.Random(20261115)) dos desenhos DENTRO da caixa de custo do ResNet-8 (parametros de inferencia 62.000-75.050 e MACs <= 12.239.488; 10 classes), estratificada por (stem, tipo de bloco), ids 2301-2340
    2301: dict(c=(16, 48, 32), stem="s1", share=3, n1=0, kind="basic"),     # XM caixa ResNet-8: 62,010 par., 12.1 M MAC
    2302: dict(c=(20, 24, 48), stem="s1", share=3, n1=0, kind="basic"),     # XM caixa ResNet-8: 63,570 par., 11.7 M MAC
    2303: dict(c=(12, 40, 40), stem="s1", share=3, n1=0, kind="basic"),     # XM caixa ResNet-8: 63,786 par., 11.7 M MAC
    2304: dict(c=(8, 32, 48), stem="s1", share=3, n1=0, kind="basic"),     # XM caixa ResNet-8: 68,506 par., 12.1 M MAC
    2305: dict(c=(24, 32, 80), stem="s1", share=3, n1=0, kind="bott"),     # XM caixa ResNet-8: 63,354 par., 10.5 M MAC
    2306: dict(c=(12, 32, 96), stem="s1", share=3, n1=0, kind="bott"),     # XM caixa ResNet-8: 73,306 par., 11.2 M MAC
    2307: dict(c=(20, 40, 80), stem="s1", share=3, n1=0, kind="bott"),     # XM caixa ResNet-8: 74,530 par., 12.1 M MAC
    2308: dict(c=(16, 32, 96), stem="s1", share=3, n1=0, kind="ir", ir_e=1),     # XM caixa ResNet-8: 64,618 par., 9.6 M MAC
    2309: dict(c=(24, 32, 96), stem="s1", share=3, n1=0, kind="ir", ir_e=1),     # XM caixa ResNet-8: 67,402 par., 10.5 M MAC
    2310: dict(c=(8, 48, 56), stem="s1", share=4, n1=0, kind="ir", ir_e=2),     # XM caixa ResNet-8: 65,554 par., 11.5 M MAC
    2311: dict(c=(8, 32, 80), stem="s1", share=4, n1=0, kind="ir", ir_e=2),     # XM caixa ResNet-8: 66,266 par., 11.6 M MAC
    2312: dict(c=(12, 48, 56), stem="s1", share=4, n1=0, kind="ir", ir_e=2),     # XM caixa ResNet-8: 67,586 par., 12.1 M MAC
    2313: dict(c=(8, 40, 56), stem="s1", share=3, n1=1, kind="ir", ir_e=3),     # XM caixa ResNet-8: 62,578 par., 11.1 M MAC
    2314: dict(c=(8, 48, 48), stem="s1", share=3, n1=0, kind="ir", ir_e=3),     # XM caixa ResNet-8: 63,354 par., 10.7 M MAC
    2315: dict(c=(20, 24, 64), stem="s1", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 62,402 par., 11.1 M MAC
    2316: dict(c=(24, 32, 56), stem="s1", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 62,978 par., 11.4 M MAC
    2317: dict(c=(24, 24, 64), stem="s1", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 63,474 par., 11.4 M MAC
    2318: dict(c=(24, 40, 48), stem="s1", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 63,634 par., 11.9 M MAC
    2319: dict(c=(8, 40, 40), stem="s2d", share=4, n1=1, kind="basic"),     # XM caixa ResNet-8: 64,050 par., 9.9 M MAC
    2320: dict(c=(12, 40, 40), stem="s2d", share=4, n1=0, kind="basic"),     # XM caixa ResNet-8: 64,918 par., 9.9 M MAC
    2321: dict(c=(20, 24, 48), stem="s2d", share=3, n1=0, kind="basic"),     # XM caixa ResNet-8: 65,190 par., 9.8 M MAC
    2322: dict(c=(20, 40, 40), stem="s2d", share=4, n1=0, kind="basic"),     # XM caixa ResNet-8: 68,990 par., 10.3 M MAC
    2323: dict(c=(20, 24, 48), stem="s2d", share=3, n1=1, kind="basic"),     # XM caixa ResNet-8: 72,430 par., 11.7 M MAC
    2324: dict(c=(24, 24, 80), stem="s2d", share=3, n1=1, kind="bott"),     # XM caixa ResNet-8: 63,978 par., 9.1 M MAC
    2325: dict(c=(24, 48, 40), stem="s2d", share=6, n1=1, kind="bott"),     # XM caixa ResNet-8: 69,322 par., 8.5 M MAC
    2326: dict(c=(20, 48, 48), stem="s2d", share=4, n1=1, kind="bott"),     # XM caixa ResNet-8: 69,430 par., 7.6 M MAC
    2327: dict(c=(20, 40, 64), stem="s2d", share=4, n1=1, kind="bott"),     # XM caixa ResNet-8: 70,030 par., 8.7 M MAC
    2328: dict(c=(24, 32, 96), stem="s2d", share=4, n1=0, kind="ir", ir_e=1),     # XM caixa ResNet-8: 69,922 par., 8.5 M MAC
    2329: dict(c=(20, 40, 80), stem="s2d", share=6, n1=0, kind="ir", ir_e=1),     # XM caixa ResNet-8: 70,790 par., 9.0 M MAC
    2330: dict(c=(16, 32, 80), stem="s2d", share=4, n1=0, kind="ir", ir_e=2),     # XM caixa ResNet-8: 70,346 par., 9.8 M MAC
    2331: dict(c=(16, 48, 40), stem="s2d", share=6, n1=0, kind="ir", ir_e=3),     # XM caixa ResNet-8: 62,074 par., 7.5 M MAC
    2332: dict(c=(16, 40, 56), stem="s2d", share=6, n1=0, kind="ir", ir_e=3),     # XM caixa ResNet-8: 68,482 par., 10.9 M MAC
    2333: dict(c=(16, 48, 40), stem="s2d", share=3, n1=1, kind="ir", ir_e=4),     # XM caixa ResNet-8: 69,074 par., 7.3 M MAC
    2334: dict(c=(24, 40, 40), stem="s2d", share=4, n1=1, kind="ir", ir_e=4),     # XM caixa ResNet-8: 69,122 par., 9.4 M MAC
    2335: dict(c=(8, 48, 48), stem="s2d", share=6, n1=0, kind="ir", ir_e=4),     # XM caixa ResNet-8: 72,210 par., 10.9 M MAC
    2336: dict(c=(12, 48, 40), stem="s2d", share=3, n1=1, kind="single"),     # XM caixa ResNet-8: 62,934 par., 6.6 M MAC
    2337: dict(c=(20, 48, 32), stem="s2d", share=6, n1=1, kind="single"),     # XM caixa ResNet-8: 63,686 par., 8.8 M MAC
    2338: dict(c=(20, 24, 64), stem="s2d", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 64,022 par., 9.2 M MAC
    2339: dict(c=(12, 40, 56), stem="s2d", share=3, n1=0, kind="single"),     # XM caixa ResNet-8: 69,974 par., 8.3 M MAC
    2340: dict(c=(20, 48, 40), stem="s2d", share=6, n1=1, kind="single"),     # XM caixa ResNet-8: 72,510 par., 11.0 M MAC
    # XL (README 30.109): amostra com semente fixa (random.Random(20261116)) dos desenhos RAPIDOS (kinds sfast, bfast, irfast: BN compartilhada + addcmul) dentro da caixa do ResNet-8 (62.000-75.050 par., MACs <= 12.239.488), ids 2401-2424
    2401: dict(c=(16, 24, 48), stem="s1", share=2, n1=0, kind="bfast"),     # XL caixa ResNet-8 rapida: 62,114 par., 8.7 M MAC
    2402: dict(c=(8, 32, 48), stem="s1", share=3, n1=0, kind="bfast"),     # XL caixa ResNet-8 rapida: 68,170 par., 12.1 M MAC
    2403: dict(c=(8, 16, 56), stem="s1", share=2, n1=1, kind="bfast"),     # XL caixa ResNet-8 rapida: 70,386 par., 10.1 M MAC
    2404: dict(c=(16, 32, 48), stem="s1", share=2, n1=0, kind="bfast"),     # XL caixa ResNet-8 rapida: 70,906 par., 10.3 M MAC
    2405: dict(c=(24, 40, 32), stem="s2d", share=4, n1=1, kind="bfast"),     # XL caixa ResNet-8 rapida: 67,658 par., 10.3 M MAC
    2406: dict(c=(12, 32, 48), stem="s2d", share=2, n1=0, kind="bfast"),     # XL caixa ResNet-8 rapida: 70,486 par., 7.4 M MAC
    2407: dict(c=(8, 16, 56), stem="s2d", share=2, n1=1, kind="bfast"),     # XL caixa ResNet-8 rapida: 71,034 par., 8.5 M MAC
    2408: dict(c=(16, 16, 56), stem="s2d", share=3, n1=0, kind="bfast"),     # XL caixa ResNet-8 rapida: 72,074 par., 12.1 M MAC
    2409: dict(c=(24, 48, 48), stem="s1", share=2, n1=0, kind="irfast", ir_e=2),     # XL caixa ResNet-8 rapida: 64,762 par., 11.5 M MAC
    2410: dict(c=(8, 24, 96), stem="s1", share=2, n1=0, kind="irfast", ir_e=2),     # XL caixa ResNet-8 rapida: 68,466 par., 8.3 M MAC
    2411: dict(c=(8, 24, 96), stem="s1", share=3, n1=0, kind="irfast", ir_e=2),     # XL caixa ResNet-8 rapida: 68,562 par., 10.8 M MAC
    2412: dict(c=(12, 24, 96), stem="s1", share=3, n1=0, kind="irfast", ir_e=2),     # XL caixa ResNet-8 rapida: 69,634 par., 11.1 M MAC
    2413: dict(c=(24, 32, 64), stem="s2d", share=4, n1=1, kind="irfast", ir_e=2),     # XL caixa ResNet-8 rapida: 67,282 par., 10.1 M MAC
    2414: dict(c=(8, 48, 48), stem="s2d", share=3, n1=0, kind="irfast", ir_e=3),     # XL caixa ResNet-8 rapida: 62,466 par., 6.0 M MAC
    2415: dict(c=(24, 48, 48), stem="s2d", share=3, n1=0, kind="irfast", ir_e=3),     # XL caixa ResNet-8 rapida: 71,890 par., 7.0 M MAC
    2416: dict(c=(20, 32, 56), stem="s2d", share=3, n1=1, kind="irfast", ir_e=4),     # XL caixa ResNet-8 rapida: 69,662 par., 9.6 M MAC
    2417: dict(c=(8, 40, 56), stem="s1", share=2, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 67,122 par., 9.6 M MAC
    2418: dict(c=(12, 40, 56), stem="s1", share=3, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 68,890 par., 12.0 M MAC
    2419: dict(c=(12, 32, 64), stem="s1", share=3, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 69,754 par., 11.9 M MAC
    2420: dict(c=(24, 32, 64), stem="s1", share=2, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 73,866 par., 10.9 M MAC
    2421: dict(c=(12, 32, 56), stem="s2d", share=4, n1=1, kind="sfast"),     # XL caixa ResNet-8 rapida: 62,334 par., 10.1 M MAC
    2422: dict(c=(16, 32, 56), stem="s2d", share=3, n1=1, kind="sfast"),     # XL caixa ResNet-8 rapida: 66,018 par., 9.0 M MAC
    2423: dict(c=(12, 40, 56), stem="s2d", share=3, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 69,862 par., 8.3 M MAC
    2424: dict(c=(20, 48, 48), stem="s2d", share=3, n1=0, kind="sfast"),     # XL caixa ResNet-8 rapida: 74,862 par., 7.8 M MAC
    # XA (README 30.124): profundidade variavel ("anytime"): 2501 = v2028 com largura final 76 e 6 iteracoes, treino com k ~ U{1..6} por lote; 2502 = MESMO desenho com 6 iteracoes FIXAS (controle); 2503 = Lite (v2309: ir e1, 24/32/96) com 6 iteracoes, anytime
    # XS64 (README 30.165): as mesmas redes v2028 e v2002 para entradas de 64x64 com stem de passo 2 (bloco compartilhado em 8x8); mesmos parametros de 2028 e 2002
    3028: dict(c=(16, 40, 80), stem="s2c", share=3, n1=1, kind="ir", ir_e=4),
    3002: dict(c=(16, 32, 64), stem="s2c", share=3, n1=0, kind="basic"),
    2501: dict(c=(16, 40, 76), stem="s1", share=6, n1=1, kind="ir", ir_e=4, anytime=True),     # XA: 111,366 par.
    2502: dict(c=(16, 40, 76), stem="s1", share=6, n1=1, kind="ir", ir_e=4),     # XA controle: 6 iteracoes fixas, 111,366 par.
    2503: dict(c=(24, 32, 96), stem="s1", share=6, n1=0, kind="ir", ir_e=1, anytime=True),     # XA Lite: 69,130 par.
}


def build_pls(in_ch: int, nc: int, size) -> nn.Module:
    return PLSNet(in_ch, nc, **PLS_VARIANTS[int(size)])


# controle de ALINHAMENTO (XN5, README 30.39): a mesma topologia do ResNet-tiny e do ResNet-8 (3 estagios, 1 bloco basico cada) com larguras EXPLICITAS multiplas de 16 (alinhadas ao tensor core em bf16),
# no orcamento de ~110 mil parametros. (16, 32, 64) = ResNet-8 (75.050 parametros); ResNet-tiny usa (19, 38, 76), nao alinhado.
ALRES_VARIANTS = {1: (16, 32, 80)}


def build_alres(in_ch: int, nc: int, size) -> nn.Module:
    from models import ResNetTiny

    return ResNetTiny(in_ch, nc, ALRES_VARIANTS[int(size)], (1, 1, 1))


EXTRA = ("mbv2", "shufflenetv2", "ghostnet", "pls", "alres")


def build_extra(name: str, in_ch: int, nc: int, size) -> nn.Module:
    """size = pengali lebar dalam perseratus (mis. 25 = 0,25x), bilangan bulat agar pencarian ukuran umum (g_size) dapat dipakai. Untuk 'pls', size = id da variante (PLS_VARIANTS); para 'alres', id (ALRES_VARIANTS)."""
    if name == "pls":
        return build_pls(in_ch, nc, size)
    if name == "alres":
        return build_alres(in_ch, nc, size)
    w = int(size) / 100.0
    if name == "mbv2":
        return MobileNetV2C(in_ch, nc, w)
    if name == "shufflenetv2":
        return make_shufflenetv2c(in_ch, nc, w)
    if name == "ghostnet":
        return GhostNetC(in_ch, nc, w)
    raise ValueError(name)
