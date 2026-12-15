"""Atlas v1 velocity field. Names and tensor layouts match the frozen EMA exports."""
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, mask):
        def split(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        k, v = self.key_value(x).chunk(2, -1)
        y = F.scaled_dot_product_attention(
            split(self.query(x)), split(k), split(v), attn_mask=mask
        )
        return self.out(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attention = Attention(width, heads)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Linear(width, 6 * width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 6 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(6 * width, width),
        )

    def forward(self, x, time, mask):
        a, b, g, c, d, h = self.modulation(time).chunk(6, -1)
        x = x + g * self.self_attention(self.norm(x) * (1 + b) + a, mask)
        return x + h * self.mlp(self.norm(x) * (1 + d) + c)


class AtlasDiT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["width"]
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16))
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.register_buffer("freq", torch.empty(width // 2))
        self.text = nn.Linear(cfg["text_width"], width)
        self.text_norm = nn.LayerNorm(width)
        self.image_norm = nn.LayerNorm(width)
        self.vision = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, width, 4, 2, 1),
        )
        self.sprite_pos = nn.Parameter(torch.empty(1, 64, width))
        self.text_pos = nn.Parameter(torch.empty(1, cfg["text_length"], width))
        self.image_pos = nn.Parameter(torch.empty(1, 64, width))
        self.nulls = nn.Parameter(torch.empty(2, 1, width))
        self.blocks = nn.ModuleList(Block(width, cfg["heads"]) for _ in range(cfg["depth"]))

    def condition(self, features, valid, image, use_text, use_image):
        """Encode once. One learned null token per missing modality keeps attention defined."""
        batch = len(features)
        caption = self.text_norm(self.text(features)) + self.text_pos[:, :features.shape[1]]
        tokens = [self.nulls[0].expand(batch, 1, -1), caption,
                  self.nulls[1].expand(batch, 1, -1)]
        masks = [~use_text[:, None], valid & use_text[:, None], ~use_image[:, None]]
        if image is not None:
            vision = self.vision(image).flatten(2).transpose(1, 2)
            tokens.append(self.image_norm(vision) + self.image_pos)
            masks.append(use_image[:, None].expand(-1, 64))
        mask = F.pad(torch.cat(masks, dim=1), (64, 0), value=True)
        return torch.cat(tokens, dim=1), mask[:, None, None, :]

    def forward(self, x, t, context):
        tokens, mask = context
        phase = t[:, None] * 1000 * self.freq
        time = self.time(torch.cat((phase.cos(), phase.sin()), -1).to(x.dtype))[:, None]
        patches = self.patch(x).flatten(2).transpose(1, 2) + self.sprite_pos
        state = torch.cat((patches, tokens), 1)
        for layer in self.blocks:
            state = layer(state, time, mask)
        v = self.output(state[:, :64]).transpose(1, 2).unflatten(-1, (8, 8))
        return F.pixel_shuffle(v, 2)


def sample(model, state, context, steps, cfg):
    """Fused positive/null guidance with FP32 Euler accumulation."""
    dtype = model.patch.weight.dtype
    last = min(1 - 1 / steps, 0.95)
    delta = last / max(1, steps - 1)
    for i in range(steps):
        x = state if cfg == 1 else torch.cat((state, state))
        t = x.new_full((len(x),), i * delta)
        v = model(x.to(dtype), t, context).float()
        if cfg != 1:
            positive, null = v.chunk(2)
            v = torch.lerp(null, positive, cfg)
        state = state + v * (1 - last if i == steps - 1 else delta)
    return state

