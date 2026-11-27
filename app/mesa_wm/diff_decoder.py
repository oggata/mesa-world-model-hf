"""拡散で細部を描き込む復元器。colab/world_model_mesa_flow.ipynb の「共通の部品」と同じ形。

重みの名前 (state_dict のキー) がノートブックと一致していないと読めないので、クラスの中身は変えないこと。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embed(tau, dim=64):
    """混ざり具合 tau (B,) → (B,dim) の sin / cos の並び"""
    f = torch.exp(-math.log(1000.0) * torch.arange(dim // 2, device=tau.device, dtype=torch.float32) / (dim // 2))
    e = tau.float()[:, None] * 1000.0 * f[None]
    return torch.cat([e.sin(), e.cos()], 1)


class TResBlock(nn.Module):
    """残差ブロック (入れる幅 i → 出す幅 o)。混ざり具合 tau を、途中で足して伝える"""
    def __init__(self, i, o, tdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, 1, 1)
        self.t = nn.Linear(tdim, o)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, 1, 1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.gelu(self.n1(x)))
        h = h + self.t(t)[:, :, None, None].to(h.dtype)
        return self.skip(x) + self.c2(F.gelu(self.n2(h)))


class PixelFlowNet(nn.Module):
    """画素の上で、ノイズを取り除く部分 (U-Net)。
    受け取るもの: ノイズの混ざった「下書きとの差」(3,H,W)・混ざり具合 tau・下書き (ふつうの復元器の絵)・
                  手がかりの画像 (最後に本物を見たコマ)・DINO の特徴 (grid×grid)。
    返すもの: ノイズを取り除いた「下書きとの差」の予想 (x を当てる形。世界モデルの FlowHead と同じ)。
    画像を 2 分の 1 ずつ grid の大きさまで縮めて全体を見渡し、また広げながら細部を描く。DINO の特徴は、いちばん小さい所で足す"""
    def __init__(self, feat_dim, grid, out, ch=32):
        super().__init__()
        self.grid, self.out_px = grid, out
        n = round(math.log2(out / grid))
        self.chs = chs = [ch * min(2 ** k, 8) for k in range(n + 1)]     # 例 (256→16, ch=32): 32, 64, 128, 256, 256
        tdim = 4 * ch
        self.time = nn.Sequential(nn.Linear(64, tdim), nn.GELU(), nn.Linear(tdim, tdim))
        self.stem = nn.Conv2d(9, chs[0], 3, 1, 1)                        # ノイズの混ざった差 3 + 下書き 3 + 手がかり 3
        self.down = nn.ModuleList([TResBlock(chs[k], chs[k], tdim) for k in range(n)])
        self.pool = nn.ModuleList([nn.Conv2d(chs[k], chs[k + 1], 4, 2, 1) for k in range(n)])
        self.feat = nn.Conv2d(feat_dim, chs[-1], 1)
        self.mid = nn.ModuleList([TResBlock(chs[-1], chs[-1], tdim) for _ in range(2)])
        self.up = nn.ModuleList([nn.Conv2d(chs[k + 1], chs[k], 3, 1, 1) for k in range(n)])
        self.dec = nn.ModuleList([TResBlock(2 * chs[k], chs[k], tdim) for k in range(n)])
        self.head = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.GELU(), nn.Conv2d(chs[0], 3, 3, 1, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("r_sd", torch.ones(1))                       # 下書きとの差の大きさ (学習データから決める)

    def forward(self, x, tau, base, ctx, z):
        """x: (B,3,H,W) ノイズの混ざった差 / tau: (B,) / base: (B,3,H,W) 下書き / ctx: (B,3,H,W) 手がかり / z: (B,N,D)"""
        B = len(x)
        t = self.time(time_embed(tau))
        h = self.stem(torch.cat([x, base, ctx], 1))
        skips = []
        for blk, pool in zip(self.down, self.pool):
            h = blk(h, t); skips.append(h); h = pool(h)
        f = self.feat(z.transpose(1, 2).reshape(B, -1, self.grid, self.grid).float())
        h = h + f.to(h.dtype)
        for blk in self.mid:
            h = blk(h, t)
        for k in reversed(range(len(self.up))):
            h = self.up[k](F.interpolate(h, scale_factor=2, mode="nearest"))
            h = self.dec[k](torch.cat([h, skips[k].to(h.dtype)], 1), t)
        return self.head(h)


class DiffDecoder(nn.Module):
    """拡散で細部を描き込む復元器。ふつうの復元器 (base) の絵を「下書き」にして、そこからの差を拡散で描く。

    ふつうの復元器は 1 回で当てるので、DINO の特徴に残っていない細かい形 (窓の縁など) は、ありえる形の平均 = ぼやけた絵になる。
    この復元器は、ノイズから steps 回かけて差を描き、細かい形を「ありえる形の 1 つ」に決めて描き込む (ぼやけずに、くっきりする)。
    本物とぴったり同じ形になるとは限らない。temp = 0 なら、下書きに平均的な差を足すだけ (ほぼ下書きのまま)。
    使い方はふつうの復元器と同じ: dec(z) / dec(z, 手がかりの画像)。ctx・out_px も base と同じ"""
    def __init__(self, base, net, steps=4, temp=1.0):
        super().__init__()
        self.base, self.net = base, net
        self.ctx, self.out_px, self.grid = getattr(base, "ctx", False), base.out_px, base.grid
        self.steps, self.temp = steps, temp

    def _cond(self, z, ctx_img):
        """下書きと、手がかりの画像 (無ければ 0)"""
        if ctx_img is not None and ctx_img.shape[-1] != self.out_px:
            ctx_img = F.interpolate(ctx_img.float(), size=self.out_px, mode="bilinear", antialias=True)
        base = (self.base(z, ctx_img) if self.ctx else self.base(z)).float()
        c = ctx_img.float() if (self.ctx and ctx_img is not None) else torch.zeros_like(base)
        return base, c

    def loss(self, z, ctx_img, x):
        """z: (B,N,D) 本物の特徴 / ctx_img: 手がかり (B,3,H,W) か None / x: 本物の絵 (B,3,H,W) [0,1] → フローマッチングの損失。
        下書き (base) は学習しない (前の復元器のまま)"""
        with torch.no_grad():
            base, c = self._cond(z, ctx_img)
        x1 = (x.float() - base) / self.net.r_sd
        tau = torch.sigmoid(torch.randn(len(x1), device=x1.device))[:, None, None, None]
        eps = torch.randn_like(x1)
        xt = (1 - tau) * eps + tau * x1
        v = (self.net(xt, tau[:, 0, 0, 0], base, c, z).float() - xt) / (1 - tau).clamp_min(0.05)
        return F.mse_loss(v, x1 - eps)

    @torch.no_grad()
    def forward(self, z, ctx_img=None, steps=None, temp=None, gen=None):
        """z: (B,N,D) → (B,3,H,W) [0,1]。steps: ノイズを取り除く回数 (0 なら下書きのまま) / gen: 乱数 (同じなら同じ絵)"""
        steps = self.steps if steps is None else int(steps)
        temp = self.temp if temp is None else temp
        base, c = self._cond(z, ctx_img)
        if steps <= 0:
            return base
        x = torch.randn(base.shape, generator=gen).to(base.device) * temp
        for k in range(steps):
            tau = torch.full((len(x),), k / steps, device=x.device)
            x = x + (self.net(x, tau, base, c, z).float() - x) / (steps - k)
        return (base + self.net.r_sd * x).clamp(0, 1)
