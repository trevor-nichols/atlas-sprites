"""Pinned, data-only Voyage 4 Nano loading. No custom code is downloaded."""
from hashlib import file_digest
from pathlib import Path

import torch
from safetensors.torch import load_file


REPO = "MongoDB/voyage-4-nano"
REVISION = "587d8d6dcaec029a9779c2098d6af020e4a07c01"
FILES = {
    "LICENSE.txt": "6128fb091df68c86035ebf80fde97956e9126c47ad90c19631f34cd98afbfe6c",
    "NOTICE.txt": "f30cf8ced2476cbd4ddea495156f33deaf1c2245c5bed0ea46dab895c3aa59d5",
    "config.json": "bcba1ed5644d9bc592aa6bf0e36e11c6642294b5aef0fe65fdc2d0c8cf098cae",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "3dae0c63c81dcab79ac213af331940a1bf2b8a53ec8646be878552890291ad30",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "58c4abbc36eeccd8b3c8453f262225e8f2803855c88790760b618f4cd9e43be9",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
}


def sha256(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def weights_directory(path):
    if path is None:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=REPO, revision=REVISION, allow_patterns=list(FILES), token=False,
        )
    root = Path(path)
    for name, expected in FILES.items():
        if sha256(root / name) != expected:
            raise ValueError(f"Incorrect Voyage revision or file checksum for {name}.")
    return root


class CaptionEncoder:
    def __init__(self, path, device, dtype):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

        root = weights_directory(path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False,
        )
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = Qwen3Config.from_pretrained(root, local_files_only=True)
        config.use_cache = False
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Qwen3Model(config)
        weights = load_file(root / "model.safetensors")
        projection = weights.pop("linear.weight")
        if projection.shape != (2048, 1024):
            raise ValueError("Unexpected Voyage projection.")
        model.load_state_dict(
            {k.removeprefix("model."): v for k, v in weights.items()}, strict=True, assign=True,
        )
        for layer in model.layers:
            layer.self_attn.is_causal = False
        # RoPE frequencies are derived FP32 buffers. Build them after the
        # parameter cast to preserve the pretrained encoder's phase precision.
        rope_type = type(model.rotary_emb)
        model.rotary_emb = torch.nn.Identity()
        self.model = model.eval().requires_grad_(False).to(device=device, dtype=dtype)
        self.model.rotary_emb = rope_type(config).to(device=device).eval()
        self.projection = projection.to(device=device, dtype=dtype)
        self.device = device

    def __call__(self, prompts):
        batch = self.tokenizer(
            prompts, padding=True, truncation=False, return_tensors="pt",
        ).to(self.device)
        if batch.input_ids.shape[1] > 64:
            raise ValueError("Shorten the prompt to at most 64 Voyage tokens.")
        valid = batch.attention_mask.bool()
        # Bidirectional attention over every valid token, excluding padding keys.
        mask = valid[:, None, None, :].expand(-1, 1, valid.shape[1], -1).contiguous()
        output = self.model(
            input_ids=batch.input_ids, attention_mask={"full_attention": mask}, use_cache=False,
        )
        return torch.nn.functional.linear(output.last_hidden_state, self.projection), valid

