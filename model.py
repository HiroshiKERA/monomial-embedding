"""Multi-field monomial embedding model.

Data format — C/E multi-field text:
  Each monomial: C{c0}_{l0} C{c1}_{l1} ... Ex{a} Ey{b} <follow>
  Polynomials joined by '|'; terms within a polynomial joined by '+'.

Tokenizer + reshape:
  tokenizer.encode(text) → [BOS, t₀, ..., tₙ, EOS]
  strip BOS              → [t₀, ..., tₙ, EOS]   length = L * w
  reshape(L, w)          → row i = monomial i's token IDs
  w = k + n_vars + 1  (k coeff fields | n_vars exponent slots | 1 follow slot)
  EOS lands in the last follow slot of the final monomial.

Collator output (4 tensors):
  src_ids  (B, S, w)   global token IDs
  src_mask (B, S)      True = valid
  tgt_ids  (B, T, w)
  tgt_mask (B, T)
"""

from __future__ import annotations

import re
import yaml
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import CharDelimiterSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# Follow token local indices (follow head output classes)
# ---------------------------------------------------------------------------

FOLLOW_PLUS = 0   # next term in the same polynomial
FOLLOW_PIPE = 1   # next polynomial follows
FOLLOW_EOS  = 2   # end of sequence
N_FOLLOW    = 3


# ---------------------------------------------------------------------------
# Text output: local indices → CE text
# ---------------------------------------------------------------------------

def monomials_to_ce_text(
    coeff_local_seqs: list[list[int]],
    exp_local_seqs:   list[list[int]],
    follow_seqs:      list[int],
    coeff_tokens:     list[list[str]],
    exp_tokens:       list[list[str]],
) -> str:
    poly_strs: list[str] = []
    cur_terms: list[str] = []
    for coeff_locals, exp_locals, follow in zip(coeff_local_seqs, exp_local_seqs, follow_seqs):
        coeff_toks = [coeff_tokens[j][c] for j, c in enumerate(coeff_locals)]
        exp_toks   = [exp_tokens[v][e]   for v, e in enumerate(exp_locals)]
        cur_terms.append(" ".join(coeff_toks + exp_toks))
        if follow in (FOLLOW_PIPE, FOLLOW_EOS):
            poly_strs.append(" + ".join(cur_terms))
            cur_terms = []
            if follow == FOLLOW_EOS:
                break
    if cur_terms:
        poly_strs.append(" + ".join(cur_terms))
    return " | ".join(poly_strs)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MultiFieldMonomialConfig:
    """Tokenizer-based config; the tokenizer owns the vocabulary."""

    tokenizer:    PreTrainedTokenizerFast
    coeff_tokens: list[list[str]]   # coeff_tokens[j] = ordered tokens for field j
    exp_tokens:   list[list[str]]   # exp_tokens[v] = ordered tokens for variable v
    labels:       list[str]         # field labels (same order as coeff_tokens)
    var_names:    list[str]         # variable names (same order as exp_tokens)

    d_model:           int   = 256
    n_heads:           int   = 8
    n_enc_layers:      int   = 4
    n_dec_layers:      int   = 4
    dim_feedforward:   int   = 1024
    dropout:           float = 0.1
    max_src_len:       int   = 512
    max_tgt_len:       int   = 512
    coeff_scale:       float = 1.0
    coeff_noise_std:   float = 0.0
    coeff_loss_weight: float = 1.0

    _vocab_dict: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self._vocab_dict = self.tokenizer.get_vocab()

    @property
    def vocab_size(self) -> int:          return len(self.tokenizer)
    @property
    def eos_gid(self) -> int:             return self.tokenizer.eos_token_id
    @property
    def pad_gid(self) -> int:             return self.tokenizer.pad_token_id
    @property
    def token_to_gid(self) -> dict:       return self._vocab_dict
    @property
    def k(self) -> int:                   return len(self.coeff_tokens)
    @property
    def n_vars(self) -> int:              return len(self.exp_tokens)
    @property
    def monomial_width(self) -> int:      return self.k + self.n_vars + 1
    @property
    def coeff_sizes(self) -> list[int]:   return [len(t) for t in self.coeff_tokens]
    @property
    def exp_sizes(self) -> list[int]:     return [len(t) for t in self.exp_tokens]


# ---------------------------------------------------------------------------
# Input embedding
# ---------------------------------------------------------------------------

class MultiFieldMonomialEmbedding(nn.Module):
    """Single embedding table shared by all token types.

    monomial_emb = coeff_scale * (Σ_j emb[ids_j]) / k
                 + (Σ_v emb[ids_v] + emb[ids_follow]) / (n_vars + 1)
    """

    def __init__(self, cfg: MultiFieldMonomialConfig, d_model: int,
                 coeff_scale: float = 1.0, coeff_noise_std: float = 0.0) -> None:
        super().__init__()
        self._k              = cfg.k
        self._n_vars         = cfg.n_vars
        self.coeff_scale     = coeff_scale
        self.coeff_noise_std = coeff_noise_std
        self.emb = nn.Embedding(cfg.vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        k, n_vars = self._k, self._n_vars
        coeff_part = sum(self.emb(ids[..., j]) for j in range(k)) / k
        if self.coeff_noise_std > 0.0 and self.training:
            coeff_part = coeff_part + torch.randn_like(coeff_part) * self.coeff_noise_std
        exp_part = (sum(self.emb(ids[..., k + v]) for v in range(n_vars))
                    + self.emb(ids[..., -1])) / (n_vars + 1)
        return self.coeff_scale * coeff_part + exp_part


# ---------------------------------------------------------------------------
# Output head
# ---------------------------------------------------------------------------

class MonomialDecodeHead(nn.Module):
    """k coeff heads + n_vars exp heads + 1 follow head (all parallel)."""

    def __init__(self, coeff_sizes: list[int], exp_sizes: list[int],
                 n_follow: int, d_model: int) -> None:
        super().__init__()
        self.coeff_heads = nn.ModuleList([nn.Linear(d_model, p) for p in coeff_sizes])
        self.exp_heads   = nn.ModuleList([nn.Linear(d_model, s) for s in exp_sizes])
        self.follow_head = nn.Linear(d_model, n_follow)

    def forward(self, hidden: torch.Tensor) -> dict:
        return {
            "coeffs": [h(hidden) for h in self.coeff_heads],
            "exps":   torch.stack([h(hidden) for h in self.exp_heads], dim=2),
            "follow": self.follow_head(hidden),
        }


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def compute_loss(
    logits:          dict,
    label_coeff_ids: torch.Tensor,  # (B, T, k)
    label_exps:      torch.Tensor,  # (B, T, n_vars)
    label_follow:    torch.Tensor,  # (B, T)
    mask:            torch.Tensor,  # (B, T)
    coeff_weight:    float = 1.0,
) -> torch.Tensor:
    B, T, _ = label_coeff_ids.shape
    ce = nn.CrossEntropyLoss(reduction="none", ignore_index=-1)

    coeff_loss = torch.zeros(B, T, device=label_coeff_ids.device)
    for j, logit_j in enumerate(logits["coeffs"]):
        coeff_loss += ce(logit_j.reshape(B * T, -1),
                         label_coeff_ids[:, :, j].reshape(B * T)).view(B, T)

    exp_loss = torch.zeros(B, T, device=label_exps.device)
    for v in range(label_exps.shape[2]):
        exp_loss += ce(logits["exps"][:, :, v, :].reshape(B * T, -1),
                       label_exps[:, :, v].reshape(B * T)).view(B, T)

    follow_loss = ce(logits["follow"].reshape(B * T, -1),
                     label_follow.reshape(B * T)).view(B, T)

    total = (coeff_weight * coeff_loss + exp_loss + follow_loss) * mask.float()
    return total.sum() / mask.float().sum().clamp(min=1)


# ---------------------------------------------------------------------------
# Mapping buffer helpers
# ---------------------------------------------------------------------------

def _build_gid_map(token_lists: list[list[str]], token_to_gid: dict) -> torch.Tensor:
    """local_idx → gid.  Shape: (n_lists, max_list_len)."""
    max_len = max(len(t) for t in token_lists)
    t = torch.zeros(len(token_lists), max_len, dtype=torch.long)
    for j, toks in enumerate(token_lists):
        for local, tok in enumerate(toks):
            t[j, local] = token_to_gid[tok]
    return t


def _build_local_map(token_lists: list[list[str]], token_to_gid: dict,
                     vocab_size: int) -> torch.Tensor:
    """gid → local_idx.  Shape: (n_lists, vocab_size).  -1 = not in list."""
    t = torch.full((len(token_lists), vocab_size), -1, dtype=torch.long)
    for j, toks in enumerate(token_lists):
        for local, tok in enumerate(toks):
            t[j, token_to_gid[tok]] = local
    return t


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MultiFieldMonomialModel(nn.Module):
    """Encoder–decoder Transformer with monomial-structured embedding.

    Registered buffers (auto-moved to GPU with .to(device)):
        coeff_gid_map    (k, max_coeff_size)   local → gid
        exp_gid_map      (n_vars, max_exp_size) local → gid
        follow_gid_map   (3,)                   PLUS/PIPE/EOS → gid
        coeff_local_map  (k, vocab_size)        gid → local (-1 = absent)
        exp_local_map    (n_vars, vocab_size)
        follow_local_map (vocab_size,)
    """

    def __init__(self, cfg: MultiFieldMonomialConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.src_emb = MultiFieldMonomialEmbedding(
            cfg, d, coeff_scale=cfg.coeff_scale, coeff_noise_std=cfg.coeff_noise_std)
        self.tgt_emb = MultiFieldMonomialEmbedding(cfg, d, coeff_scale=cfg.coeff_scale)
        self.bos_emb     = nn.Parameter(torch.zeros(1, 1, d))
        self.src_pos_emb = nn.Embedding(cfg.max_src_len + 4, d)
        self.tgt_pos_emb = nn.Embedding(cfg.max_tgt_len + 4, d)

        enc_layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.dim_feedforward, cfg.dropout, batch_first=True, norm_first=True)
        dec_layer = nn.TransformerDecoderLayer(
            d, cfg.n_heads, cfg.dim_feedforward, cfg.dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, cfg.n_enc_layers, nn.LayerNorm(d))
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.n_dec_layers, nn.LayerNorm(d))
        self.head    = MonomialDecodeHead(cfg.coeff_sizes, cfg.exp_sizes, N_FOLLOW, d)

        nn.init.normal_(self.bos_emb, std=0.02)
        nn.init.normal_(self.src_pos_emb.weight, std=0.02)
        nn.init.normal_(self.tgt_pos_emb.weight, std=0.02)

        tid = cfg.token_to_gid
        self.register_buffer("coeff_gid_map", _build_gid_map(cfg.coeff_tokens, tid))
        self.register_buffer("exp_gid_map",   _build_gid_map(cfg.exp_tokens, tid))

        plus_gid = tid.get('+', -1)
        pipe_gid = tid.get('|', -1)
        eos_gid  = cfg.eos_gid
        self.register_buffer("follow_gid_map",
            torch.tensor([plus_gid, pipe_gid, eos_gid], dtype=torch.long))

        V = cfg.vocab_size
        self.register_buffer("coeff_local_map", _build_local_map(cfg.coeff_tokens, tid, V))
        self.register_buffer("exp_local_map",   _build_local_map(cfg.exp_tokens,   tid, V))
        follow_local = torch.full((V,), -1, dtype=torch.long)
        if plus_gid >= 0: follow_local[plus_gid] = FOLLOW_PLUS
        if pipe_gid >= 0: follow_local[pipe_gid] = FOLLOW_PIPE
        follow_local[eos_gid] = FOLLOW_EOS
        self.register_buffer("follow_local_map", follow_local)

    def _encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x   = self.src_emb(src_ids)
        pos = torch.arange(x.size(1), device=x.device)
        return self.encoder(x + self.src_pos_emb(pos), src_key_padding_mask=~src_mask)

    def _decode(self, memory: torch.Tensor, src_mask: torch.Tensor,
                tgt_ids: torch.Tensor | None) -> torch.Tensor:
        B   = memory.size(0)
        bos = self.bos_emb.expand(B, 1, -1)
        tgt = bos if tgt_ids is None else torch.cat([bos, self.tgt_emb(tgt_ids)], dim=1)
        L   = tgt.size(1)
        tgt = tgt + self.tgt_pos_emb(torch.arange(L, device=tgt.device))
        cm  = nn.Transformer.generate_square_subsequent_mask(L, device=tgt.device)
        return self.decoder(tgt, memory, tgt_mask=cm, memory_key_padding_mask=~src_mask)

    def _gid_to_local(self, tgt_ids: torch.Tensor):
        k, n_vars = self.cfg.k, self.cfg.n_vars
        c_gids = tgt_ids[..., :k]
        e_gids = tgt_ids[..., k:-1]
        f_gids = tgt_ids[..., -1]
        c_local = torch.stack(
            [self.coeff_local_map[j][c_gids[..., j]] for j in range(k)], dim=-1)
        e_local = torch.stack(
            [self.exp_local_map[v][e_gids[..., v]] for v in range(n_vars)], dim=-1)
        f_local = self.follow_local_map[f_gids]
        return c_local, e_local, f_local

    def forward(self, src_ids, src_mask, tgt_ids=None, tgt_mask=None, **kwargs):
        memory = self._encode(src_ids, src_mask)
        if tgt_ids is None:
            return self.head(self._decode(memory, src_mask, None))
        dec_ids = tgt_ids[:, :-1] if tgt_ids.size(1) > 1 else None
        hidden  = self._decode(memory, src_mask, dec_ids)
        logits  = self.head(hidden)
        c_local, e_local, f_local = self._gid_to_local(tgt_ids)
        loss = compute_loss(logits, c_local, e_local, f_local, tgt_mask,
                            coeff_weight=self.cfg.coeff_loss_weight)
        return {"loss": loss, "tgt_c_local": c_local, "tgt_e_local": e_local,
                "tgt_f_local": f_local, **logits}

    @torch.no_grad()
    def generate(self, src_text: str, max_monomials: int = 256) -> str:
        self.eval()
        cfg    = self.cfg
        k, n_vars = cfg.k, cfg.n_vars
        device = next(self.parameters()).device

        collator = MultiFieldMonomialDataCollator(cfg)
        batch    = collator([{"input": src_text, "target": ""}])
        if batch["src_mask"].sum() == 0:
            return ""

        src_ids = batch["src_ids"].to(device)
        src_m   = batch["src_mask"].to(device)
        memory  = self._encode(src_ids, src_m)

        gen_ids:     list[list[int]] = []
        gen_c_local: list[list[int]] = []
        gen_e_local: list[list[int]] = []
        gen_f_local: list[int]       = []

        for _ in range(max_monomials):
            tgt = (torch.tensor([gen_ids], dtype=torch.long, device=device)
                   if gen_ids else None)
            hidden = self._decode(memory, src_m, tgt)
            logits = self.head(hidden[:, -1:, :])

            next_c = [logits["coeffs"][j][0, 0].argmax().item() for j in range(k)]
            next_e = logits["exps"][0, 0].argmax(-1).tolist()
            next_f = logits["follow"][0, 0].argmax().item()

            c_gids = [self.coeff_gid_map[j, next_c[j]].item() for j in range(k)]
            e_gids = [self.exp_gid_map[v, next_e[v]].item()   for v in range(n_vars)]
            f_gid  = self.follow_gid_map[next_f].item()

            gen_ids.append(c_gids + e_gids + [f_gid])
            gen_c_local.append(next_c)
            gen_e_local.append(next_e)
            gen_f_local.append(next_f)

            if next_f == FOLLOW_EOS:
                break

        return monomials_to_ce_text(gen_c_local, gen_e_local, gen_f_local,
                                    cfg.coeff_tokens, cfg.exp_tokens)


# ---------------------------------------------------------------------------
# Data collator
# ---------------------------------------------------------------------------

class MultiFieldMonomialDataCollator:
    """{"input": str, "target": str} → (src_ids, src_mask, tgt_ids, tgt_mask)."""

    def __init__(self, cfg: MultiFieldMonomialConfig) -> None:
        self.cfg = cfg

    def _encode(self, text: str) -> torch.Tensor | None:
        if not text:
            return None
        ids = self.cfg.tokenizer.encode(text)   # [bos, ..., eos]
        ids = ids[1:]                            # strip BOS, keep EOS
        w   = self.cfg.monomial_width
        L   = len(ids) // w
        if L == 0:
            return None
        return torch.tensor(ids[:L * w], dtype=torch.long).reshape(L, w)

    def __call__(self, batch: list[dict]) -> dict:
        cfg = self.cfg
        w, pad = cfg.monomial_width, cfg.pad_gid

        src_seqs = [self._encode(item["input"]) for item in batch]
        tgt_seqs = [self._encode(item.get("target", "")) for item in batch]

        B        = len(batch)
        src_maxL = max((s.shape[0] for s in src_seqs if s is not None), default=1)
        tgt_maxL = max((s.shape[0] for s in tgt_seqs if s is not None), default=1)

        src_ids = torch.full((B, src_maxL, w), pad, dtype=torch.long)
        src_m   = torch.zeros(B, src_maxL, dtype=torch.bool)
        tgt_ids = torch.full((B, tgt_maxL, w), pad, dtype=torch.long)
        tgt_m   = torch.zeros(B, tgt_maxL, dtype=torch.bool)

        for i, (src, tgt) in enumerate(zip(src_seqs, tgt_seqs)):
            if src is not None:
                src_ids[i, :src.shape[0]] = src
                src_m[i, :src.shape[0]]   = True
            if tgt is not None:
                tgt_ids[i, :tgt.shape[0]] = tgt
                tgt_m[i, :tgt.shape[0]]   = True

        return {"src_ids": src_ids, "src_mask": src_m,
                "tgt_ids": tgt_ids, "tgt_mask": tgt_m}


# ---------------------------------------------------------------------------
# Vocab helpers
# ---------------------------------------------------------------------------

def build_tokenizer(vocab_path: str, max_length: int = 4096) -> PreTrainedTokenizerFast:
    """Build a HuggingFace tokenizer from vocab.yaml."""
    with open(vocab_path) as f:
        cfg = yaml.safe_load(f)

    vocab = {tok: i for i, tok in enumerate(cfg["vocab"])}
    special_vocab: dict = cfg["special_vocab"]
    unk_token = special_vocab.get("unk_token", "[UNK]")

    tok = Tokenizer(WordLevel(vocab, unk_token=unk_token))
    tok.pre_tokenizer = CharDelimiterSplit(" ")
    tok.add_special_tokens(list(special_vocab.values()))

    bos = special_vocab["bos_token"]
    eos = special_vocab["eos_token"]
    tok.post_processor = TemplateProcessing(
        single=f"{bos} $A {eos}",
        special_tokens=[(bos, tok.token_to_id(bos)), (eos, tok.token_to_id(eos))],
    )
    tok.enable_padding(pad_token=special_vocab.get("pad_token", "[PAD]"))

    return PreTrainedTokenizerFast(
        tokenizer_object=tok, model_max_length=max_length, **special_vocab)


def build_vocab_config(
    vocab_path: str,
    var_names:  list[str],
) -> tuple[PreTrainedTokenizerFast, list[list[str]], list[list[str]], list[str]]:
    """Parse vocab.yaml → (tokenizer, coeff_tokens, exp_tokens, labels).

    coeff_tokens[j] : ordered C-token list for field j
    exp_tokens[v]   : ordered E-token list for variable v (sorted by exponent value)
    labels          : field names extracted from token patterns C{val}_{label}
    """
    with open(vocab_path) as f:
        raw = yaml.safe_load(f)
    vocab: list[str] = raw["vocab"]

    tokenizer = build_tokenizer(vocab_path)

    label_order: list[str] = []
    coeff_map:   dict[str, list[str]] = {}
    for tok in vocab:
        m = re.fullmatch(r'C(-?\d+)_(.*)', tok)
        if not m:
            continue
        label = m.group(2)
        if label not in coeff_map:
            label_order.append(label)
            coeff_map[label] = []
        coeff_map[label].append(tok)

    coeff_tokens = [coeff_map[l] for l in label_order]

    exp_tokens: list[list[str]] = []
    for var in var_names:
        prefix = f"E{var}"
        toks   = [t for t in vocab if t.startswith(prefix) and t[len(prefix):].isdigit()]
        toks.sort(key=lambda t: int(t[len(prefix):]))
        exp_tokens.append(toks)

    return tokenizer, coeff_tokens, exp_tokens, label_order
