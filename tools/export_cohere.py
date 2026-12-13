"""Export CohereLabs/cohere-transcribe-2.0-nano (or 2.0) to ONNX fp16 for SubThx.

Produces in --out (default: models/cohere-2.0-nano):
  - encoder.fp16.onnx (+ .data if >2GB):
      inputs : input_features [B, T_mel, 128] f32, attention_mask [B, T_mel] bool
      outputs: enc_mask [B, T_enc] bool, cross_k_0..L-1, cross_v_0..L-1 [B, H, T_enc, D] f16
  - decoder.fp16.onnx:
      inputs : input_ids [B, L_q] i64, position_ids [1, L_q] i64, enc_mask [B, T_enc] bool,
               past_k_0..L-1, past_v_0..L-1 [B, H_kv, P, D] f16,
               cross_k_0..L-1, cross_v_0..L-1 [B, H, T_enc, D] f16
      outputs: next_token [B] i64,
               present_k_0..L-1, present_v_0..L-1 [B, H_kv, P+L_q, D] f16
  - tokenizer.json (copied from HF)
  - cohere_config.json (minimal metadata for Rust)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import apply_rotary_pos_emb, repeat_kv


class OrtMultiHeadAttention(torch.autograd.Function):
    """Fused com.microsoft::MultiHeadAttention (FlashAttention / cuDNN SDPA in ORT CUDA)."""

    @staticmethod
    def forward(ctx, q_bsd, k_bsd, v_bsd, kpm_i32, num_heads: int, scale: float):
        # Eager fallback for PyTorch parity check
        b, sq, hd = q_bsd.shape
        sk = k_bsd.shape[1]
        d = hd // num_heads
        q = q_bsd.view(b, sq, num_heads, d).transpose(1, 2)
        k = k_bsd.view(b, sk, num_heads, d).transpose(1, 2)
        v = v_bsd.view(b, sk, num_heads, d).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if kpm_i32 is not None:
            mask = (kpm_i32 == 0)[:, None, None, :]
            scores = scores.masked_fill(mask, -1e4)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(probs, v).transpose(1, 2).reshape(b, sq, hd)

    @staticmethod
    def symbolic(g, q_bsd, k_bsd, v_bsd, kpm_i32, num_heads: int, scale: float):
        # 4th input (optional `bias`) is inserted as "" during ONNX post-processing below.
        return g.op(
            "com.microsoft::MultiHeadAttention",
            q_bsd,
            k_bsd,
            v_bsd,
            kpm_i32,
            num_heads_i=int(num_heads),
            scale_f=float(scale),
        ).setType(q_bsd.type())


def ort_mha_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    h = int(module.config.num_attention_heads)
    d = int(module.head_dim)
    b, _, sq, _ = query.shape
    sk = key_states.shape[2]
    q_bsd = query.transpose(1, 2).reshape(b, sq, h * d)
    k_bsd = key_states.transpose(1, 2).reshape(b, sk, h * d)
    v_bsd = value_states.transpose(1, 2).reshape(b, sk, h * d)
    # attention_mask from create_bidirectional_mask is [B, 1, 1, S] (0.0 for valid, -inf for pad) or bool
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            kpm = attention_mask[:, 0, 0, :].to(torch.int32)
        else:
            kpm = (attention_mask[:, 0, 0, :] >= -1.0).to(torch.int32)
    else:
        kpm = torch.ones((b, sk), dtype=torch.int32, device=query.device)
    out_bsd = OrtMultiHeadAttention.apply(q_bsd, k_bsd, v_bsd, kpm, h, float(scaling))
    return out_bsd.view(b, sq, h, d), None


ALL_ATTENTION_FUNCTIONS["ort_mha"] = ort_mha_attention_forward


class CohereEncoderOnnx(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        self.encoder = full_model.model.encoder
        self.projector = full_model.model.multi_modal_projector
        self.get_mask = full_model.model._get_output_attention_mask
        self.cross_layers = nn.ModuleList([layer.encoder_attn for layer in full_model.model.decoder.layers])

    def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor):
        x = input_features.to(torch.float16)
        enc_out = self.encoder(input_features=x, attention_mask=attention_mask)
        enc_proj = self.projector(enc_out.last_hidden_state)
        enc_mask = self.get_mask(attention_mask, target_length=enc_proj.shape[1])

        bsz, src_len, _ = enc_proj.shape
        outputs = [enc_mask]
        for attn in self.cross_layers:
            kv_shape = (bsz, src_len, -1, attn.head_dim)
            ck = attn.k_norm(attn.k_proj(enc_proj).view(*kv_shape)).transpose(1, 2)
            cv = attn.v_proj(enc_proj).view(*kv_shape).transpose(1, 2)
            outputs.append(ck)
            outputs.append(cv)
        return tuple(outputs)


class CohereDecoderOnnx(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        dec = full_model.model.decoder
        self.embed_tokens = dec.embed_tokens
        self.layers = dec.layers
        self.norm = dec.norm
        self.rotary_emb = dec.rotary_emb
        self.proj_out = full_model.proj_out
        self.num_layers = len(dec.layers)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, enc_mask: torch.Tensor, *kv_args):
        n = self.num_layers
        past_k = kv_args[0 : 2 * n : 2]
        past_v = kv_args[1 : 2 * n : 2]
        cross_k = kv_args[2 * n : 4 * n : 2]
        cross_v = kv_args[2 * n + 1 : 4 * n : 2]

        h = self.embed_tokens(input_ids)
        bsz, q_len, _ = h.shape
        cos, sin = self.rotary_emb(h, position_ids=position_ids)

        # Causal mask for self-attention: [1, 1, q_len, past_len + q_len]
        past_len = past_k[0].shape[2]
        total_k = past_len + q_len
        k_pos = torch.arange(total_k, device=h.device, dtype=position_ids.dtype)[None, :]  # [1, total_k]
        q_pos = position_ids[0, :, None]  # [q_len, 1]
        causal_bad = k_pos > q_pos  # [q_len, total_k]
        neg_inf = torch.tensor(-1e4, dtype=h.dtype, device=h.device)
        zero = torch.tensor(0.0, dtype=h.dtype, device=h.device)
        causal_bias = torch.where(causal_bad, neg_inf, zero)[None, None, :, :]

        # Cross-attention padding mask: [B, 1, 1, T_enc]
        cross_bias = torch.where(enc_mask, zero, neg_inf)[:, None, None, :]

        present_kvs = []
        for idx, layer in enumerate(self.layers):
            # 1. Self-attention (GQA + RoPE + QK-norm)
            residual = h
            x = layer.input_layernorm(h)
            sa = layer.self_attn
            q_shape = (bsz, q_len, -1, sa.head_dim)
            q = sa.q_norm(sa.q_proj(x).view(*q_shape)).transpose(1, 2)
            k = sa.k_norm(sa.k_proj(x).view(*q_shape)).transpose(1, 2)
            v = sa.v_proj(x).view(*q_shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            k_full = torch.cat([past_k[idx], k], dim=2)
            v_full = torch.cat([past_v[idx], v], dim=2)
            present_kvs.append(k_full)
            present_kvs.append(v_full)

            if sa.num_key_value_groups > 1:
                k_attn = k_full.repeat_interleave(sa.num_key_value_groups, dim=1)
                v_attn = v_full.repeat_interleave(sa.num_key_value_groups, dim=1)
            else:
                k_attn, v_attn = k_full, v_full

            scores = torch.matmul(q, k_attn.transpose(-2, -1)) * sa.scaling
            scores = scores + causal_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(probs, v_attn).transpose(1, 2).reshape(bsz, q_len, -1)
            h = residual + sa.o_proj(attn_out)

            # 2. Cross-attention (precomputed cross_k/cross_v + Q-norm)
            residual = h
            x = layer.post_attention_layernorm(h)
            ca = layer.encoder_attn
            q = ca.q_norm(ca.q_proj(x).view(*q_shape)).transpose(1, 2)
            scores = torch.matmul(q, cross_k[idx].transpose(-2, -1)) * ca.scaling
            scores = scores + cross_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(probs, cross_v[idx]).transpose(1, 2).reshape(bsz, q_len, -1)
            h = residual + ca.o_proj(attn_out)

            # 3. SwiGLU MLP
            residual = h
            h = residual + layer.mlp(layer.final_layernorm(h))

        h = self.norm(h)
        logits = self.proj_out(h[:, -1, :])  # [B, vocab]
        next_token = torch.argmax(logits.float(), dim=-1)  # [B] int64
        return (next_token, *present_kvs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--out", default=r"g:\subthx\models\cohere-2.0-nano")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} in float16 on CUDA...")
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="cuda",
        use_kernels=False,
    ).eval()
    # Use fused com.microsoft::MultiHeadAttention inside the 24-layer encoder!
    model.config.encoder_config._attn_implementation = "ort_mha"
    model.model.encoder.config._attn_implementation = "ort_mha"

    enc_wrap = CohereEncoderOnnx(model).eval()
    dec_wrap = CohereDecoderOnnx(model).eval()
    n_layers = dec_wrap.num_layers
    d_cfg = model.config.decoder_config
    head_dim = getattr(d_cfg, "head_dim", None) or d_cfg.hidden_size // d_cfg.num_attention_heads
    n_heads = d_cfg.num_attention_heads
    n_kv = d_cfg.num_key_value_heads

    # Quick parity check against HF generate on a real Japanese audio clip
    import wave
    smoke = Path(r"C:\Users\user\.gemini\antigravity\brain\29400577-8fc4-48e1-8eed-6360a1749aea\scratch\smoke_30s.wav")
    if smoke.exists():
        with wave.open(str(smoke), "rb") as w:
            wav = np.frombuffer(w.readframes(16000 * 6), dtype=np.int16).astype(np.float32) / 32768.0
        inp = proc.apply_transcription_request(wav, language="ja")
        with torch.inference_mode():
            hf_out = model.generate(**inp.to("cuda", dtype=torch.float16))
            hf_txt = proc.decode(hf_out, skip_special_tokens=True)[0]

            enc_outs = enc_wrap(inp["input_features"].cuda().float(), inp["attention_mask"].cuda())
            enc_mask = enc_outs[0]
            cross_kvs = enc_outs[1:]
            ids = inp["decoder_input_ids"].cuda()
            past_kvs = tuple(torch.empty((1, n_kv, 0, head_dim), dtype=torch.float16, device="cuda") for _ in range(2 * n_layers))
            pos = torch.arange(ids.shape[1], device="cuda", dtype=torch.int64)[None, :]
            gen = []
            for _ in range(128):
                dec_outs = dec_wrap(ids, pos, enc_mask, *past_kvs, *cross_kvs)
                tok = int(dec_outs[0].item())
                past_kvs = dec_outs[1:]
                if tok == proc.tokenizer.eos_token_id:
                    break
                gen.append(tok)
                ids = torch.tensor([[tok]], dtype=torch.int64, device="cuda")
                pos = torch.tensor([[past_kvs[0].shape[2]]], dtype=torch.int64, device="cuda")
            wrap_txt = proc.tokenizer.decode(gen, skip_special_tokens=True)
        print("HF   fp16:", hf_txt)
        print("Wrap fp16:", wrap_txt)
        assert hf_txt == wrap_txt, f"Mismatch!\nHF:   {hf_txt}\nWrap: {wrap_txt}"
        print("Parity check PASSED (exact match!)")

    # Export encoder.fp16.onnx
    print("Exporting encoder.fp16.onnx...")
    dummy_feat = torch.randn(2, 200, 128, dtype=torch.float32, device="cuda")
    dummy_mask = torch.ones(2, 200, dtype=torch.bool, device="cuda")
    dummy_mask[1, 150:] = False
    enc_out_names = ["enc_mask"]
    enc_dyn = {
        "input_features": {0: "batch", 1: "mel_len"},
        "attention_mask": {0: "batch", 1: "mel_len"},
        "enc_mask": {0: "batch", 1: "enc_len"},
    }
    for i in range(n_layers):
        enc_out_names += [f"cross_k_{i}", f"cross_v_{i}"]
        enc_dyn[f"cross_k_{i}"] = {0: "batch", 2: "enc_len"}
        enc_dyn[f"cross_v_{i}"] = {0: "batch", 2: "enc_len"}

    enc_path = out_dir / "encoder.fp16.onnx"
    tmp_enc_dir = out_dir / "_tmp_enc"
    if tmp_enc_dir.exists():
        shutil.rmtree(tmp_enc_dir)
    tmp_enc_dir.mkdir(parents=True, exist_ok=True)
    tmp_enc_path = tmp_enc_dir / "encoder.fp16.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            enc_wrap,
            (dummy_feat, dummy_mask),
            str(tmp_enc_path),
            input_names=["input_features", "attention_mask"],
            output_names=enc_out_names,
            dynamic_axes=enc_dyn,
            opset_version=18,
            dynamo=False,
        )
    # Fix optional `bias` slot (index 3 = "") on com.microsoft::MultiHeadAttention nodes
    import onnx
    m_enc = onnx.load(str(tmp_enc_path))
    mha_count = 0
    for node in m_enc.graph.node:
        if node.op_type == "MultiHeadAttention" and node.domain == "com.microsoft" and len(node.input) == 4:
            q, k, v, kpm = list(node.input)
            del node.input[:]
            node.input.extend([q, k, v, "", kpm])
            mha_count += 1
    if not any(op.domain == "com.microsoft" for op in m_enc.opset_import):
        m_enc.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))
    total_tmp = sum(f.stat().st_size for f in tmp_enc_dir.rglob("*") if f.is_file())
    if enc_path.exists():
        enc_path.unlink()
    enc_data_path = out_dir / "encoder.fp16.onnx.data"
    if enc_data_path.exists():
        enc_data_path.unlink()
    if total_tmp > 1_800_000_000:
        onnx.save_model(
            m_enc,
            str(enc_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="encoder.fp16.onnx.data",
            size_threshold=1024,
        )
        print(f"Saved {enc_path} + .data ({(enc_path.stat().st_size + enc_data_path.stat().st_size) / 1e6:.1f} MB, {mha_count} fused MultiHeadAttention nodes)")
    else:
        onnx.save_model(m_enc, str(enc_path))
        print(f"Saved {enc_path} ({enc_path.stat().st_size / 1e6:.1f} MB, {mha_count} fused MultiHeadAttention nodes)")
    shutil.rmtree(tmp_enc_dir, ignore_errors=True)

    # Export decoder.fp16.onnx
    print("Exporting decoder.fp16.onnx...")
    dummy_ids = torch.tensor([[13764, 7, 4, 5, 221, 98], [13764, 7, 4, 5, 221, 98]], dtype=torch.int64, device="cuda")
    dummy_pos = torch.arange(6, dtype=torch.int64, device="cuda")[None, :]
    dummy_enc_mask = torch.ones(2, 25, dtype=torch.bool, device="cuda")
    dummy_past = tuple(torch.zeros(2, n_kv, 4, head_dim, dtype=torch.float16, device="cuda") for _ in range(2 * n_layers))
    dummy_cross = tuple(torch.zeros(2, n_heads, 25, head_dim, dtype=torch.float16, device="cuda") for _ in range(2 * n_layers))

    dec_in_names = ["input_ids", "position_ids", "enc_mask"]
    dec_out_names = ["next_token"]
    dec_dyn = {
        "input_ids": {0: "batch", 1: "q_len"},
        "position_ids": {1: "q_len"},
        "enc_mask": {0: "batch", 1: "enc_len"},
        "next_token": {0: "batch"},
    }
    for i in range(n_layers):
        dec_in_names += [f"past_k_{i}", f"past_v_{i}"]
        dec_out_names += [f"present_k_{i}", f"present_v_{i}"]
        dec_dyn[f"past_k_{i}"] = {0: "batch", 2: "past_len"}
        dec_dyn[f"past_v_{i}"] = {0: "batch", 2: "past_len"}
        dec_dyn[f"present_k_{i}"] = {0: "batch", 2: "total_len"}
        dec_dyn[f"present_v_{i}"] = {0: "batch", 2: "total_len"}
    for i in range(n_layers):
        dec_in_names += [f"cross_k_{i}", f"cross_v_{i}"]
        dec_dyn[f"cross_k_{i}"] = {0: "batch", 2: "enc_len"}
        dec_dyn[f"cross_v_{i}"] = {0: "batch", 2: "enc_len"}

    dec_path = out_dir / "decoder.fp16.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            dec_wrap,
            (dummy_ids, dummy_pos, dummy_enc_mask, *dummy_past, *dummy_cross),
            str(dec_path),
            input_names=dec_in_names,
            output_names=dec_out_names,
            dynamic_axes=dec_dyn,
            opset_version=18,
            dynamo=False,
        )
    print(f"Saved {dec_path} ({dec_path.stat().st_size / 1e6:.1f} MB)")

    # Copy tokenizer.json and write compact cohere_config.json
    tok_src = Path(hf_hub_download(args.model, "tokenizer.json"))
    shutil.copy2(tok_src, out_dir / "tokenizer.json")

    lang_ids = {}
    for lang in ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]:
        tid = proc.tokenizer.convert_tokens_to_ids(f"<|{lang}|>")
        lang_ids[lang] = int(tid)
    meta = {
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv,
        "head_dim": head_dim,
        "eos_token_id": int(proc.tokenizer.eos_token_id),
        "prompt_prefix": [
            int(proc.tokenizer.convert_tokens_to_ids("▁")),
            int(proc.tokenizer.convert_tokens_to_ids("<|startofcontext|>")),
            int(proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")),
            int(proc.tokenizer.convert_tokens_to_ids("<|pnc|>")),
            int(proc.tokenizer.convert_tokens_to_ids("<|verbatim|>")),
        ],
        "lang_ids": lang_ids,
    }
    (out_dir / "cohere_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done! Exported to", out_dir)


if __name__ == "__main__":
    main()
