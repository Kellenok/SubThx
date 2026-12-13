"""Export TUT-SLP-lab/KLab-ASR-v1.0 (.nemo FastConformer-CTC) to SubThx Kitsune ONNX format.

Usage:
    python tools/export_klab.py <path/to/KLab-ASR-v1.0.nemo> [models/klab-asr-v1.0]

Writes:
    <out_dir>/model.mixed16b.onnx   (fp16 weights/convs, fp32 attention scores, argmax in graph)
    <out_dir>/tokenizer.json        (vocab + <blank> at id 5403, compatible with src/kitsune.rs)

Inputs:  features [B, 80, T] float32 (NeMo log-mel, normalised), lengths [B] int64
Outputs: ids [B, T/8] int64 (frame-wise argmax), out_lengths [B] int64
"""

import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


class ConvSubsampling(nn.Module):
    """NeMo dw_striding 8x subsampling (3 stride-2 convs, k=3, pad=1)."""

    def __init__(self, feat_in=80, conv_ch=256, d_model=1024):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_ch, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(conv_ch, conv_ch, kernel_size=3, stride=2, padding=1, groups=conv_ch),
            nn.Conv2d(conv_ch, conv_ch, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(conv_ch, conv_ch, kernel_size=3, stride=2, padding=1, groups=conv_ch),
            nn.Conv2d(conv_ch, conv_ch, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        )
        f_out = feat_in
        for _ in range(3):
            f_out = (f_out + 2 - 3) // 2 + 1
        self.out = nn.Linear(conv_ch * f_out, d_model)

    def forward(self, x, lengths):
        # x: [B, T, F]
        x = self.conv(x.unsqueeze(1))  # [B, C, T', F']
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        out_len = lengths
        for _ in range(3):
            out_len = torch.div(out_len + 2 - 3, 2, rounding_mode="floor") + 1
        return x, out_len


class RelPositionalEncoding(nn.Module):
    def __init__(self, d_model=1024, max_len=5000):
        super().__init__()
        pe_pos = torch.zeros(max_len, d_model)
        pe_neg = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
        pe_pos[:, 0::2] = torch.sin(pos * div)
        pe_pos[:, 1::2] = torch.cos(pos * div)
        pe_neg[:, 0::2] = torch.sin(-pos * div)
        pe_neg[:, 1::2] = torch.cos(-pos * div)
        pe_pos = torch.flip(pe_pos, [0]).unsqueeze(0)
        pe_neg = pe_neg[1:].unsqueeze(0)
        self.register_buffer("pe", torch.cat([pe_pos, pe_neg], dim=1), persistent=False)
        self.max_len = max_len

    def forward(self, x):
        t = x.size(1)
        center = self.max_len - 1
        return self.pe[:, center - t + 1 : center + t].to(x.dtype)


class RelPosMHA(nn.Module):
    """NeMo RelPositionMultiHeadAttention with fp32 attention scores (mixed16b)."""

    def __init__(self, d_model=1024, n_heads=8):
        super().__init__()
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.s_d_k = 1.0 / math.sqrt(self.d_k)
        self.linear_q = nn.Linear(d_model, d_model, bias=False)
        self.linear_k = nn.Linear(d_model, d_model, bias=False)
        self.linear_v = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model, bias=False)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))

    def rel_shift(self, x):
        # x: [B, H, T, 2T-1]
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0))
        x = x.view(b, h, pos_len + 1, qlen)
        x = x[:, :, 1:, :].view(b, h, qlen, pos_len)
        return x[:, :, :, : (pos_len + 1) // 2]

    def forward(self, x, pos_emb, att_mask):
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)  # [B, H, T, D]
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)  # [B, H, T, D]
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)  # [1, H, 2T-1, D]

        q32 = q.float()
        q_u = (q32 + self.pos_bias_u.float()).transpose(1, 2)
        q_v = (q32 + self.pos_bias_v.float()).transpose(1, 2)
        matrix_ac = torch.matmul(q_u, k.float().transpose(-2, -1))
        matrix_bd = self.rel_shift(torch.matmul(q_v, p.float().transpose(-2, -1)))
        scores = (matrix_ac + matrix_bd) * self.s_d_k
        scores = scores.masked_fill(att_mask, -10000.0)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, -1)
        return self.linear_out(out)


class FeedForward(nn.Module):
    def __init__(self, d_model=1024, d_ff=4096):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class ConvModule(nn.Module):
    def __init__(self, d_model=1024, kernel_size=9):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1, bias=False)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model, bias=False
        )
        self.batch_norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

    def forward(self, x, pad_mask):
        # x: [B, T, D], pad_mask: [B, T] (True where padded)
        x = self.pointwise_conv1(x.transpose(1, 2))
        x = F.glu(x, dim=1)
        x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        return self.pointwise_conv2(x).transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, d_model=1024, d_ff=4096, n_heads=8, kernel_size=9):
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = FeedForward(d_model, d_ff)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPosMHA(d_model, n_heads)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConvModule(d_model, kernel_size)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = FeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x, pos_emb, att_mask, pad_mask):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, att_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class KLabCTC(nn.Module):
    def __init__(self, feat_in=80, d_model=1024, n_layers=24, n_heads=8, d_ff=4096, kernel_size=9, vocab_size=5404):
        super().__init__()
        self.pre_encode = ConvSubsampling(feat_in, 256, d_model)
        self.pos_enc = RelPositionalEncoding(d_model, 5000)
        self.layers = nn.ModuleList([ConformerLayer(d_model, d_ff, n_heads, kernel_size) for _ in range(n_layers)])
        self.ctc = nn.Conv1d(d_model, vocab_size, kernel_size=1, bias=True)

    def forward(self, features, lengths):
        # features: [B, 80, T] float32, lengths: [B] int64
        x, out_len = self.pre_encode(features.transpose(1, 2).half(), lengths)
        pos_emb = self.pos_enc(x)
        t = x.size(1)
        pad_mask = torch.arange(t, device=x.device).unsqueeze(0) >= out_len.unsqueeze(1)  # [B, T]
        att_mask = pad_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        for layer in self.layers:
            x = layer(x, pos_emb, att_mask, pad_mask)
        logits = self.ctc(x.transpose(1, 2))  # [B, V, T]
        ids = logits.argmax(dim=1)  # [B, T] int64
        return ids, out_len


def main():
    nemo_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("models/klab-asr-v1.0")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with tarfile.open(nemo_path) as tf:
        names = tf.getnames()
        cfg = yaml.safe_load(tf.extractfile("./model_config.yaml" if "./model_config.yaml" in names else "model_config.yaml").read())
        sd = torch.load(tf.extractfile("./model_weights.ckpt" if "./model_weights.ckpt" in names else "model_weights.ckpt"), map_location="cpu", weights_only=True)

    # Verify mel filterbank matches SubThx's nemo80_fbanks.npy
    fb_nemo = sd["preprocessor.featurizer.fb"].squeeze(0).numpy()
    fb_subthx = np.load("G:/subthx/models/nemo80_fbanks.npy")
    print(f"Mel filterbank max diff vs nemo80_fbanks.npy: {np.max(np.abs(fb_nemo.T - fb_subthx)):.2e}")

    enc = cfg["encoder"]
    vocab = cfg["decoder"]["vocabulary"]
    num_classes = len(vocab)
    model = KLabCTC(
        feat_in=enc["feat_in"],
        d_model=enc["d_model"],
        n_layers=enc["n_layers"],
        n_heads=enc["n_heads"],
        d_ff=enc["d_model"] * enc["ff_expansion_factor"],
        kernel_size=enc["conv_kernel_size"],
        vocab_size=num_classes + 1,
    )

    mapped = {}
    for k, v in sd.items():
        if k.startswith("preprocessor."):
            continue
        if k.startswith("encoder."):
            mapped[k[len("encoder."):]] = v
        elif k.startswith("decoder.decoder_layers.0."):
            mapped["ctc." + k[len("decoder.decoder_layers.0."):]] = v
        else:
            print("UNMAPPED:", k)

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    print(f"Loaded state_dict cleanly (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval().half()

    # Export tokenizer.json compatible with src/kitsune.rs
    tok_json = {
        "model": {"vocab": {tok: i for i, tok in enumerate(vocab)}},
        "added_tokens": [{"id": num_classes, "content": "<blank>"}],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export ONNX (external data not needed since fp16 0.6B is ~1.22 GB < 2 GB)
    onnx_path = out_dir / "model.mixed16b.onnx"
    feats = torch.randn(2, enc["feat_in"], 160, dtype=torch.float32)
    lens = torch.tensor([160, 120], dtype=torch.int64)
    print(f"Exporting {onnx_path} ...")
    torch.onnx.export(
        model,
        (feats, lens),
        str(onnx_path),
        input_names=["features", "lengths"],
        output_names=["ids", "out_lengths"],
        dynamic_axes={
            "features": {0: "batch", 2: "time"},
            "lengths": {0: "batch"},
            "ids": {0: "batch", 1: "out_time"},
            "out_lengths": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    mb = onnx_path.stat().st_size / 1e6
    print(f"Done: {onnx_path} ({mb:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
