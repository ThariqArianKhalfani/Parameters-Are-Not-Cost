# -*- coding: utf-8 -*-
"""Model tiny: resnettiny, thrifty (implementasi kami, terinspirasi ThriftyNets arXiv 2007.10106), repnet (gagasan RepVGG arXiv 2101.03697),
mbv3small (torchvision, disesuaikan 32x32), dan ResNet-18 gaya CIFAR (guru distilasi). Termasuk fusi BN dan re-parameterization (README bagian 5-6)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------------ blok dan model
class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + (x if self.shortcut is None else self.shortcut(x)))


class ResNetTiny(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, widths, blocks):
        super().__init__()
        self.stem_conv = nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(widths[0])
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(BasicBlock(cin, w, 2 if (i > 0 and j == 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        x = self.layers(x)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class ThriftyStyle(nn.Module):
    """SATU konvolusi 3x3 dipakai berulang (iters kali) dengan BN terpisah per iterasi dan shortcut; max-pool setelah iterasi tertentu.
    Terinspirasi ThriftyNets (arXiv 2007.10106) tetapi BUKAN kode atau rincian penulis."""

    def __init__(self, in_ch: int, num_classes: int, filters: int, iters: int = 15, pool_after=(3, 7, 11)):
        super().__init__()
        self.stem_conv = nn.Conv2d(in_ch, filters, 3, 1, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(filters)
        self.shared = nn.Conv2d(filters, filters, 3, 1, 1, bias=False)
        self.bns = nn.ModuleList([nn.BatchNorm2d(filters) for _ in range(iters)])
        self.iters, self.pool_after = iters, set(pool_after)
        self.fc = nn.Linear(filters, num_classes)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        for t in range(self.iters):
            x = F.relu(self.bns[t](self.shared(x)) + x)
            if t in self.pool_after:
                x = F.max_pool2d(x, 2)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


# Jadwal letak max-pool 2x2 pada iterasi ThriftyRes (README 16). Bobot = jumlah relatif iterasi yang dijalankan pada tiap tingkat resolusi (32,16,8,4,2); iterasi di resolusi
# rendah hampir gratis (MAC turun 4x per tingkat), jadi jadwal inilah yang menentukan MAC. 0 = berjarak sama (versi Fase 2, bobot sama).
POOL_WEIGHTS = {0: (1, 1, 1, 1, 1), 1: (1, 2, 3, 4, 5), 2: (1, 1, 2, 4, 7)}


def pool_schedule(iters: int, n_pool: int, sched: int = 0) -> set:
    """Himpunan indeks iterasi (0-based) yang diakhiri max-pool. sched=0 identik dengan versi lama ((t+1) % (iters//n_pool) == 0)."""
    if sched == 0:
        step = max(1, iters // n_pool)
        return {t for t in range(iters) if (t + 1) % step == 0}
    w = POOL_WEIGHTS[sched]
    assert len(w) == n_pool == 5 and iters >= n_pool, "jadwal selain 0 butuh n_pool=5 dan iters>=5"
    raw = [iters * x / sum(w) for x in w]
    cnt = [max(1, int(r)) for r in raw]
    while sum(cnt) < iters:                                   # metode sisa terbesar
        cnt[max(range(n_pool), key=lambda i: raw[i] - cnt[i])] += 1
    while sum(cnt) > iters:
        cnt[max(range(n_pool), key=lambda i: cnt[i] - raw[i])] -= 1
    ends, c = set(), 0
    for n in cnt:
        c += n
        ends.add(c - 1)
    return ends


class ThriftyRes(nn.Module):
    """ThriftyNet residual menurut PERSAMAAN (2) di arXiv 2007.10106 (implementasi KAMI dari persamaan, bukan kode penulis; Fase 2, README 14).
    Satu konvolusi 3x3 dipakai T kali; x0 = PAD(x) (kanal nol tanpa parameter, tanpa konvolusi stem); tiap iterasi:
    a = ReLU(W*x_t); b = D_t[a] + sum_i alpha[t,i] * D_t[x_{t-i}] (riwayat sampai h langkah, x0 tidak ikut); x_{t+1} = BN_t(b).
    D_t = max-pool 2x2 pada n_pool iterasi yang berjarak sama; keluaran = global max-pool lalu FC. alpha disimpan 1-D agar tidak kena weight decay."""

    def __init__(self, in_ch: int, num_classes: int, filters: int, iters: int = 15, hist: int = 5, n_pool: int = 5, exits: tuple = (), pool_sched: int = 0):
        super().__init__()
        assert filters >= in_ch, "PAD butuh filters >= kanal masukan"
        self.F, self.T, self.h = filters, iters, hist
        # Titik keluar dini (Fase 4, README 16): setelah iterasi e (0-based, e < T-1) keluaran dibaca lewat max-pool global -> skala/geser per kanal (2F parameter, 1-D agar
        # tidak kena weight decay) -> FC BERSAMA dengan keluaran akhir. exits=() memberi model identik dengan versi sebelumnya (parameter dan keluaran sama).
        self.exits = tuple(sorted({int(e) for e in exits if 0 <= int(e) < iters - 1}))
        self.exit_g = nn.ParameterList([nn.Parameter(torch.ones(filters)) for _ in self.exits])
        self.exit_b = nn.ParameterList([nn.Parameter(torch.zeros(filters)) for _ in self.exits])
        self.conv = nn.Conv2d(filters, filters, 3, 1, 1, bias=False)
        self.bns = nn.ModuleList([nn.BatchNorm2d(filters) for _ in range(iters)])
        a = torch.zeros(iters, hist + 1)
        a[:, 0] = 1.0                                   # awal: shortcut identitas penuh, riwayat lain nol
        self.alpha = nn.Parameter(a.flatten())
        self.pool_at = pool_schedule(iters, n_pool, pool_sched)
        self.fc = nn.Linear(filters, num_classes)

    def forward(self, x):
        return self._run(x, False)

    def forward_all(self, x):
        """Daftar logit [keluaran dini..., akhir] (urutan = self.exits lalu iterasi terakhir)."""
        return self._run(x, True)

    def _run(self, x, collect: bool):
        outs = []
        x = F.pad(x, (0, 0, 0, 0, 0, self.F - x.shape[1]))
        hist = []                                       # [x_{t-1}, x_{t-2}, ...] pada resolusi x_t
        k = self.h + 1
        for t in range(self.T):
            a = F.relu(self.conv(x))
            terms = ([x] if t > 0 else []) + hist       # x_t, x_{t-1}, ..., (indeks > 0 saja)
            if t in self.pool_at:
                a = F.max_pool2d(a, 2)
                terms = [F.max_pool2d(z, 2) for z in terms]
            al = self.alpha[t * k:(t + 1) * k]
            b = a
            for i, z in enumerate(terms):
                b = b + al[i].to(z.dtype) * z
            x = self.bns[t](b)
            hist = terms[:self.h]
            if collect and t in self.exits:
                i = self.exits.index(t)
                z = torch.flatten(F.adaptive_max_pool2d(x, 1), 1)
                outs.append(self.fc(z * self.exit_g[i].to(z.dtype) + self.exit_b[i].to(z.dtype)))
        final = self.fc(torch.flatten(F.adaptive_max_pool2d(x, 1), 1))
        return outs + [final] if collect else final


# ------------------------------------------------------------------------------------------------ MODEL PUBLIK (rekonstruksi, README 21)
class _BlockA(nn.Module):
    """Blok dasar ResNet-CIFAR He et al. 2016 (arXiv 1512.03385, bagian 4.2) dengan shortcut opsi A: identitas, subsampel spasial, kanal ditambah nol (tanpa parameter)."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.sub = stride != 1 or cin != cout
        self.padc = (cout - cin) // 2

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        s = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, self.padc, self.padc)) if self.sub else x
        return F.relu(y + s)


class CifarResNet(nn.Module):
    """ResNet-(6n+2) untuk CIFAR (He et al. 2016): conv3x3(16) + 3 tahap x n blok (16/32/64 filter, stride 2 di awal tahap 2 dan 3) + GAP + FC. Inisialisasi He (kaiming normal).
    Jumlah parameter (CIFAR-10): ResNet-20 = 0,27 juta, -32 = 0,46 juta, -44 = 0,66 juta, -56 = 0,85 juta, sesuai Tabel 6 makalah."""

    def __init__(self, in_ch: int, num_classes: int, depth: int):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth harus 6n+2"
        n = (depth - 2) // 6
        self.stem_conv = nn.Conv2d(in_ch, 16, 3, 1, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        layers, cin = [], 16
        for i, w in enumerate((16, 32, 64)):
            for j in range(n):
                layers.append(_BlockA(cin, w, 2 if (i > 0 and j == 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        x = self.layers(x)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class _ECNBlock(nn.Module):
    """Enam blok konvolusi ECN (Evenly Cascaded Convolutional Networks, arXiv 1807.00456, bagian 3.3). Urutan BN -> ReLU -> Conv. Struktur BN/konvolusi per blok DIDEKODE dari jumlah parameter
    Tabel 6 dan 7 makalah (semua 108 angka dicocokkan persis oleh `code/verify_public_params.py`); yang TIDAK terpastikan dari teks: cara iterasi digabung (di sini: keluaran semua iterasi dijumlahkan, 'mirip LSTM').
    1 konvolusi tunggal; 2 ganda (kanal antara = max(masuk, keluar)); 3 rekuren (bobot Blok 1 dipakai 3 iterasi, BN terpisah per iterasi, masukan iterasi berikutnya = IN kanal pertama keluaran);
    4 rekuren ganda; 5 rekursif (1x1 lintas-kanal lalu 3x3 per-kanal/depthwise, 3 iterasi); 6 rekursif empat konvolusi (1x1, dw3x3, 1x1, dw3x3, 3 iterasi)."""

    def __init__(self, kind: int, cin: int, cout: int, iters: int = 3):
        super().__init__()
        self.kind, self.cin = kind, cin
        self.iters = 1 if kind in (1, 2) else iters
        bnl = lambda c: nn.ModuleList([nn.BatchNorm2d(c) for _ in range(self.iters)])  # noqa: E731
        self.bnA = bnl(cin)
        if kind in (1, 3):
            self.A = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        elif kind in (2, 4):
            self.A = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
            self.bnB = bnl(cout)
            self.B = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        elif kind == 5:
            self.A = nn.Conv2d(cin, cout, 1, bias=False)
            self.bnB = bnl(cout)
            self.S = nn.Conv2d(cout, cout, 3, 1, 1, groups=cout, bias=False)
        elif kind == 6:
            self.A = nn.Conv2d(cin, cout, 1, bias=False)
            self.bnB = bnl(cout)
            self.S1 = nn.Conv2d(cout, cout, 3, 1, 1, groups=cout, bias=False)
            self.bnC = bnl(cout)
            self.B = nn.Conv2d(cout, cout, 1, bias=False)
            self.bnD = bnl(cout)
            self.S2 = nn.Conv2d(cout, cout, 3, 1, 1, groups=cout, bias=False)
        else:
            raise ValueError("kind harus 1..6")

    def _once(self, k, x):
        r = F.relu
        y = self.A(r(self.bnA[k](x)))
        if self.kind in (2, 4):
            y = self.B(r(self.bnB[k](y)))
        elif self.kind == 5:
            y = self.S(r(self.bnB[k](y)))
        elif self.kind == 6:
            y = self.S1(r(self.bnB[k](y)))
            y = self.B(r(self.bnC[k](y)))
            y = self.S2(r(self.bnD[k](y)))
        return y

    def forward(self, x):
        o = self._once(0, x)
        acc = o
        for k in range(1, self.iters):
            o = self._once(k, o[:, :self.cin])
            acc = acc + o
        return acc


class ECN(nn.Module):
    """Evenly Cascaded Convolutional Network (arXiv 1807.00456). conv3x3(init) lalu N lapisan kaskade [blok -> skala pecahan bilinear]; tiap blok mengubah IN menjadi IN+g kanal:
    IN kanal pertama = sinyal modulasi (DITAMBAHKAN ke fitur lama), g kanal sisanya = fitur tingkat tinggi baru (DISAMBUNG). g = init*2*(1-skala), N = 1,5/(1-skala) (3, 6, 12 untuk 1/2, 3/4, 7/8),
    sehingga kanal akhir selalu 4*init. Setelah N lapisan: BN -> ReLU -> GAP -> FC. Urutan [blok, skala] mengikuti Tabel 2 makalah; Gambar 3 dapat dibaca skala-dulu (tidak terpastikan,
    jumlah parameter sama). Ukuran peta setelah skala: round(ukuran * skala). Parameter dihitung TERMASUK BN (seperti makalah), jadi tidak ada fusi BN (no_fuse)."""
    no_fuse = True

    def __init__(self, in_ch: int, num_classes: int, init_ch: int, kind: int = 6, s_num: int = 3, s_den: int = 4, in_size: int = 32, iters: int = 3):
        # iters = jumlah iterasi rekuren per blok (makalah: 3). iters != 3 BUKAN model publik: varian milik kami (README 24); iters=3 identik dengan versi sebelumnya (parameter diverifikasi).
        super().__init__()
        s = s_num / s_den
        g = round(init_ch * 2 * (1 - s))
        n = round(1.5 / (1 - s))
        self.s = s
        self.in_size = in_size
        self.stem = nn.Conv2d(in_ch, init_ch, 3, 1, 1, bias=False)
        self.blocks = nn.ModuleList([_ECNBlock(kind, init_ch + i * g, init_ch + (i + 1) * g, iters) for i in range(n)])
        cf = init_ch + n * g
        self.bn_f = nn.BatchNorm2d(cf)
        self.fc = nn.Linear(cf, num_classes)

    def forward(self, x):
        x = self.stem(x)
        size = x.shape[-1]
        for blk in self.blocks:
            cin = x.shape[1]
            o = blk(x)
            x = torch.cat([x + o[:, :cin], o[:, cin:]], 1)
            size = max(1, round(size * self.s))
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = F.relu(self.bn_f(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class RepBlock(nn.Module):
    """Saat latih: conv3x3-BN + conv1x1-BN (+ identitas-BN bila bentuk sama). Saat inferensi: digabung menjadi satu conv3x3 (deploy())."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.cin, self.cout, self.stride, self.deployed = cin, cout, stride, False
        self.conv3 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 1, stride, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn_id = nn.BatchNorm2d(cin) if (cin == cout and stride == 1) else None

    def forward(self, x):
        if self.deployed:
            return F.relu(self.reparam(x))
        y = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        if self.bn_id is not None:
            y = y + self.bn_id(x)
        return F.relu(y)

    @staticmethod
    def _fuse(weight: torch.Tensor, bn: nn.BatchNorm2d):
        std = (bn.running_var + bn.eps).sqrt()
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        return weight * t, bn.bias - bn.running_mean * bn.weight / std

    @torch.no_grad()
    def deploy(self):
        k, b = self._fuse(self.conv3.weight, self.bn3)
        k1, b1 = self._fuse(self.conv1.weight, self.bn1)
        k, b = k + F.pad(k1, [1, 1, 1, 1]), b + b1
        if self.bn_id is not None:
            kid = torch.zeros(self.cin, self.cin, 3, 3, device=k.device, dtype=k.dtype)
            idx = torch.arange(self.cin, device=k.device)
            kid[idx, idx, 1, 1] = 1.0
            kk, bb = self._fuse(kid, self.bn_id)
            k, b = k + kk, b + bb
        self.reparam = nn.Conv2d(self.cin, self.cout, 3, self.stride, 1, bias=True).to(k.device)
        self.reparam.weight.data.copy_(k)
        self.reparam.bias.data.copy_(b)
        for n in ("conv3", "bn3", "conv1", "bn1", "bn_id"):
            if hasattr(self, n):
                delattr(self, n)
        self.deployed = True


class RepNet(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, width: int, blocks=(1, 2, 2)):
        super().__init__()
        widths = [width, 2 * width, 4 * width]
        self.stem = RepBlock(in_ch, widths[0], 1)
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(RepBlock(cin, w, 2 if (i > 0 and j == 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))

    def deploy(self):
        for m in [m for m in self.modules() if isinstance(m, RepBlock) and not m.deployed]:
            m.deploy()


def make_mbv3small(in_ch: int, num_classes: int, width_mult: float) -> nn.Module:
    """MobileNetV3-Small (torchvision) untuk 32x32: stride stem dan blok pertama diubah menjadi 1 (total stride 8, peta akhir 4x4)."""
    from torchvision.models import mobilenet_v3_small

    m = mobilenet_v3_small(weights=None, num_classes=num_classes, width_mult=width_mult)
    stem = m.features[0][0]
    m.features[0][0] = nn.Conv2d(in_ch, stem.out_channels, 3, 1, 1, bias=False)
    m.features[1].block[0][0].stride = (1, 1)
    return m


# ------------------------------------------------------------------------------------------------ fusi dan penyebaran (deploy)
def fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Gabungkan pasangan (Conv2d, BatchNorm2d) yang berurutan pada registrasi modul; BN diganti Identity. Hanya untuk mode eval."""
    for m in model.modules():
        names = list(m._modules.keys())
        for i in range(len(names) - 1):
            a, b = m._modules[names[i]], m._modules[names[i + 1]]
            if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                assert not b.training, "fusi BN hanya untuk mode eval"
                m._modules[names[i]] = fuse_conv_bn_eval(a, b)
                m._modules[names[i + 1]] = nn.Identity()
    return model


def to_deploy(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).eval()
    if hasattr(m, "deploy"):
        m.deploy()
    if getattr(m, "no_fuse", False):      # ECN: BN mendahului konvolusi dan dipakai per iterasi; tidak dilipat (parameter dihitung termasuk BN, seperti makalah)
        return m
    return fuse_conv_bn(m)


def deploy_params(model: nn.Module) -> int:
    return count_params(to_deploy(model))


# ------------------------------------------------------------------------------------------------ fabrik
def build(name: str, in_ch: int, num_classes: int, size, blocks=None) -> nn.Module:
    if name == "resnettiny":
        w = int(size)
        return ResNetTiny(in_ch, num_classes, (w, 2 * w, 4 * w), tuple(blocks or (1, 1, 1)))
    if name == "thrifty":
        return ThriftyStyle(in_ch, num_classes, int(size))
    if name == "thriftyres":
        bl = tuple(blocks or (15, 5))                   # 'blocks' membawa (iterasi T, riwayat h, [jadwal pool, [titik keluar dini e1, e2, ...]])
        return ThriftyRes(in_ch, num_classes, int(size), int(bl[0]), int(bl[1]), exits=bl[3:], pool_sched=int(bl[2]) if len(bl) > 2 else 0)
    if name == "repnet":
        return RepNet(in_ch, num_classes, int(size), tuple(blocks or (1, 2, 2)))
    if name == "mbv3small":
        return make_mbv3small(in_ch, num_classes, float(size))
    if name == "resnet18":
        return ResNetTiny(in_ch, num_classes, (64, 128, 256, 512), (2, 2, 2, 2))
    if name == "cifarresnet":                       # size = kedalaman (20, 32, 44, 56, ...)
        return CifarResNet(in_ch, num_classes, int(size))
    if name in ("resnettiny_s2c", "cifarresnet_s2c"):   # README 30.173 (R4a): mesma rede com stem conv 3x3 de passo 2 (entrada 64x64 -> 32x32), mesmos parametros; controle do confundimento do piloto XS64A
        m = build(name[:-4], in_ch, num_classes, size, blocks)
        m.stem_conv.stride = (2, 2)
        return m
    if name == "ecn":                               # size = kanal awal; blocks = (jenis blok 1..6, pembilang skala, penyebut skala)
        bl = tuple(blocks or (6, 3, 4))
        return ECN(in_ch, num_classes, int(size), int(bl[0]), int(bl[1]), int(bl[2]), iters=int(bl[3]) if len(bl) > 3 else 3)
    if name in ("mbv2", "shufflenetv2", "ghostnet", "pls", "alres"):    # pembanding efisien tambahan (README 30.3); size = pengali lebar dalam perseratus; 'pls' = rancangan kami (README 30.36), size = id varian; 'alres' = kontrol alinhamento (README 30.39)
        from models_extra import build_extra
        return build_extra(name, in_ch, num_classes, size)
    raise ValueError(f"model tidak dikenal: {name}")


_CANDIDATES = {"resnettiny": list(range(4, 100)), "thrifty": list(range(8, 200)), "thriftyres": list(range(8, 320)), "repnet": list(range(4, 100)),
               "mbv3small": [round(0.1 + 0.05 * i, 2) for i in range(0, 60)],
               "mbv2": list(range(3, 200)), "shufflenetv2": list(range(3, 200)), "ghostnet": list(range(3, 200))}


def make_model(name: str, in_ch: int, num_classes: int, budget=None, size=None, blocks=None):
    """Kembalikan (model, info). Bila budget diberikan, ukuran (lebar) terbesar dengan parameter INFERENSI <= budget dipilih otomatis."""
    if blocks is None and name == "resnettiny":
        blocks = (1, 1, 1) if (budget or 0) <= 100_000 else (2, 2, 2)
    if blocks is None and name == "thriftyres":
        blocks = (15, 5)
    if name == "resnet18":
        size = 64
    elif size is None:
        if budget is None:
            size = 1.0 if name == "mbv3small" else None
            if size is None:
                raise ValueError("model ini butuh budget atau size")
        else:
            best = None
            for c in _CANDIDATES[name]:
                p = deploy_params(build(name, in_ch, num_classes, c, blocks))
                if p <= budget:
                    best = c
                else:
                    break
            if best is None:
                raise ValueError(f"tidak ada ukuran {name} yang muat dalam budget {budget}")
            size = best
    m = build(name, in_ch, num_classes, size, blocks)
    info = {"name": name, "size": size, "blocks": list(blocks) if blocks else None, "in_ch": in_ch, "num_classes": num_classes,
            "params_train": count_params(m), "params_deploy": deploy_params(m)}
    return m, info
