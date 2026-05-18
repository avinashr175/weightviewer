"""
Example: inspecting a small BERT-based model (bert-tiny, ~4.4M params).

Covers:
  - architecture overview
  - layer-by-layer weight inventory
  - tensor statistics per layer
  - tracing a forward pass and reading intermediate activations
"""

import torch
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "prajjwal1/bert-tiny"


def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, output_hidden_states=True)
    model.eval()
    return tokenizer, model


# --------------------------------------------------------------------------- #
# Architecture overview
# --------------------------------------------------------------------------- #

def print_architecture(model):
    print("=" * 60)
    print("ARCHITECTURE")
    print("=" * 60)
    print(model)
    print()

    cfg = model.config
    print(f"  hidden_size        : {cfg.hidden_size}")
    print(f"  num_hidden_layers  : {cfg.num_hidden_layers}")
    print(f"  num_attention_heads: {cfg.num_attention_heads}")
    print(f"  intermediate_size  : {cfg.intermediate_size}")
    print(f"  vocab_size         : {cfg.vocab_size}")
    print(f"  max_position_embeds: {cfg.max_position_embeddings}")
    total = sum(p.numel() for p in model.parameters())
    print(f"  total parameters   : {total:,}")
    print()


# --------------------------------------------------------------------------- #
# Weight inventory
# --------------------------------------------------------------------------- #

def print_weight_inventory(model):
    print("=" * 60)
    print("WEIGHT INVENTORY  (name | shape | #params)")
    print("=" * 60)
    for name, tensor in model.named_parameters():
        n = tensor.numel()
        print(f"  {name:<55} {str(list(tensor.shape)):<20} {n:>10,}")
    print()


# --------------------------------------------------------------------------- #
# Per-layer tensor statistics
# --------------------------------------------------------------------------- #

def tensor_stats(t: torch.Tensor) -> dict:
    with torch.no_grad():
        return {
            "mean": t.mean().item(),
            "std": t.std().item(),
            "min": t.min().item(),
            "max": t.max().item(),
            "sparsity": (t == 0).float().mean().item(),
        }


def print_layer_stats(model):
    print("=" * 60)
    print("ENCODER LAYER WEIGHT STATISTICS")
    print("=" * 60)
    for i, layer in enumerate(model.encoder.layer):
        print(f"\n  [Layer {i}]")
        tensors = {
            "attn.query.weight": layer.attention.self.query.weight,
            "attn.key.weight":   layer.attention.self.key.weight,
            "attn.value.weight": layer.attention.self.value.weight,
            "attn.out.weight":   layer.attention.output.dense.weight,
            "ffn.intermediate":  layer.intermediate.dense.weight,
            "ffn.output":        layer.output.dense.weight,
        }
        for label, t in tensors.items():
            s = tensor_stats(t)
            print(
                f"    {label:<25} "
                f"mean={s['mean']:+.4f}  std={s['std']:.4f}  "
                f"min={s['min']:+.4f}  max={s['max']:+.4f}  "
                f"sparsity={s['sparsity']:.2%}"
            )
    print()


# --------------------------------------------------------------------------- #
# Forward pass: trace activations at each layer
# --------------------------------------------------------------------------- #

def trace_forward_pass(tokenizer, model, text: str):
    print("=" * 60)
    print("FORWARD PASS TRACE")
    print("=" * 60)
    print(f"  input: {text!r}\n")

    inputs = tokenizer(text, return_tensors="pt")
    token_ids = inputs["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    print(f"  tokens : {tokens}")
    print(f"  ids    : {token_ids}\n")

    with torch.no_grad():
        outputs = model(**inputs)

    # hidden_states is a tuple: (embedding_output, layer_0_out, ..., layer_N_out)
    hidden_states = outputs.hidden_states
    print(f"  {'stage':<25} {'shape':<20} {'mean':>8}  {'std':>8}  {'norm':>8}")
    print(f"  {'-'*25} {'-'*20} {'--------':>8}  {'--------':>8}  {'--------':>8}")

    labels = ["embedding"] + [f"encoder layer {i}" for i in range(len(hidden_states) - 1)]
    for label, h in zip(labels, hidden_states):
        mean = h.mean().item()
        std  = h.std().item()
        norm = h.norm().item()
        print(f"  {label:<25} {str(list(h.shape)):<20} {mean:>+8.4f}  {std:>8.4f}  {norm:>8.2f}")

    # Final [CLS] token representation (used for classification tasks)
    cls_vec = hidden_states[-1][0, 0, :]
    print(f"\n  [CLS] vector (last layer): shape={list(cls_vec.shape)}, norm={cls_vec.norm().item():.4f}")

    # Attention: re-run with output_attentions to get attention weights
    model_attn = type(model).from_pretrained(
        MODEL_ID, output_hidden_states=True, output_attentions=True
    )
    model_attn.eval()
    with torch.no_grad():
        attn_outputs = model_attn(**inputs)

    print("\n  ATTENTION WEIGHTS  (per layer, averaged over heads → [seq, seq])")
    for i, attn in enumerate(attn_outputs.attentions):
        # attn shape: [batch, heads, seq, seq]
        avg = attn[0].mean(dim=0)  # average over heads → [seq, seq]
        print(f"\n  Layer {i} — shape {list(attn.shape)}, head-averaged attention to [CLS]:")
        cls_attn = avg[0]  # attention from [CLS] to all tokens
        for tok, score in zip(tokens, cls_attn.tolist()):
            bar = "#" * int(score * 40)
            print(f"    {tok:<12} {score:.4f}  {bar}")
    print()


# --------------------------------------------------------------------------- #
# Embedding space spot-check
# --------------------------------------------------------------------------- #

def check_embeddings(model, tokenizer):
    print("=" * 60)
    print("EMBEDDING SPACE SPOT-CHECK")
    print("=" * 60)
    emb = model.embeddings.word_embeddings.weight  # [vocab_size, hidden]

    words = ["king", "queen", "man", "woman", "cat", "dog"]
    ids = tokenizer.convert_tokens_to_ids(words)
    vecs = emb[ids]  # [n, hidden]

    print("  Cosine similarities between word pairs:")
    pairs = [("king", "queen"), ("man", "woman"), ("cat", "dog"), ("king", "cat")]
    for w1, w2 in pairs:
        i1, i2 = words.index(w1), words.index(w2)
        v1, v2 = vecs[i1], vecs[i2]
        cos = torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
        print(f"    {w1:<8} ↔ {w2:<8}  cosine = {cos:+.4f}")
    print()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    print(f"\nLoading {MODEL_ID} ...\n")
    tokenizer, model = load_model(MODEL_ID)

    print_architecture(model)
    print_weight_inventory(model)
    print_layer_stats(model)
    trace_forward_pass(tokenizer, model, "The quick brown fox jumps over the lazy dog.")
    check_embeddings(model, tokenizer)
