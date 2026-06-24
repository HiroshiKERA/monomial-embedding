"""Flat token-level seq2seq Transformer (baseline for monomial embedding comparison).

Architecture is identical to MultiFieldMonomialModel (Pre-LN, same depth/width),
but operates on flat token sequences instead of monomial-position sequences.

For L monomials of width w, the monomial model sees L positions;
the flat model sees L*w positions — the key efficiency difference.

Collator output (same key names as MultiFieldMonomialDataCollator):
  src_ids  (B, S)   flat token IDs, includes BOS and EOS
  src_mask (B, S)
  tgt_ids  (B, T)   flat token IDs, BOS stripped, EOS kept
  tgt_mask (B, T)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast


class FlatSeq2Seq(nn.Module):
    """Standard encoder-decoder Transformer over flat token sequences."""

    def __init__(
        self,
        tokenizer:     PreTrainedTokenizerFast,
        d_model:       int   = 256,
        n_heads:       int   = 8,
        n_enc_layers:  int   = 4,
        n_dec_layers:  int   = 4,
        dim_feedforward: int = 1024,
        dropout:       float = 0.1,
        max_len:       int   = 512,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        vocab_size = len(tokenizer)
        pad_id     = tokenizer.pad_token_id

        self.emb     = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len + 4, d_model)
        self.bos_emb = nn.Parameter(torch.zeros(1, 1, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_enc_layers, nn.LayerNorm(d_model))
        self.decoder = nn.TransformerDecoder(dec_layer, n_dec_layers, nn.LayerNorm(d_model))
        self.head    = nn.Linear(d_model, vocab_size)

        nn.init.normal_(self.emb.weight,     std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.bos_emb,        std=0.02)

    def _encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        S   = src_ids.size(1)
        pos = torch.arange(S, device=src_ids.device)
        x   = self.emb(src_ids) + self.pos_emb(pos)
        return self.encoder(x, src_key_padding_mask=~src_mask)

    def _decode(self, memory: torch.Tensor, src_mask: torch.Tensor,
                tgt_ids: torch.Tensor | None) -> torch.Tensor:
        B   = memory.size(0)
        bos = self.bos_emb.expand(B, 1, -1)
        if tgt_ids is not None and tgt_ids.size(1) > 0:
            T   = tgt_ids.size(1)
            pos = torch.arange(1, T + 1, device=tgt_ids.device)
            tgt = torch.cat([bos, self.emb(tgt_ids) + self.pos_emb(pos)], dim=1)
        else:
            tgt = bos
        L  = tgt.size(1)
        cm = nn.Transformer.generate_square_subsequent_mask(L, device=tgt.device)
        return self.decoder(tgt, memory, tgt_mask=cm, memory_key_padding_mask=~src_mask)

    def forward(self, src_ids, src_mask, tgt_ids=None, tgt_mask=None, **kwargs):
        memory = self._encode(src_ids, src_mask)

        if tgt_ids is None:
            return {"logits": self.head(self._decode(memory, src_mask, None))}

        dec_ids = tgt_ids[:, :-1] if tgt_ids.size(1) > 1 else None
        hidden  = self._decode(memory, src_mask, dec_ids)
        logits  = self.head(hidden)   # (B, T, V)

        B, T, V = logits.shape
        labels  = tgt_ids.clone()
        if tgt_mask is not None:
            labels[~tgt_mask] = -1
        ce   = nn.CrossEntropyLoss(ignore_index=-1)
        loss = ce(logits.reshape(B * T, V), labels.reshape(B * T))
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate(self, src_text: str, max_new_tokens: int = 256) -> str:
        self.eval()
        device = next(self.parameters()).device
        tok    = self.tokenizer

        ids      = tok.encode(src_text)                                   # includes BOS + EOS
        src_ids  = torch.tensor([ids], dtype=torch.long, device=device)
        src_mask = (src_ids != tok.pad_token_id)
        memory   = self._encode(src_ids, src_mask)

        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            tgt = (torch.tensor([gen_ids], dtype=torch.long, device=device)
                   if gen_ids else None)
            hidden  = self._decode(memory, src_mask, tgt)
            next_id = self.head(hidden[:, -1]).argmax(-1).item()
            if next_id == tok.eos_token_id:
                break
            gen_ids.append(next_id)

        return tok.decode(gen_ids, skip_special_tokens=True).strip()


class FlatDataCollator:
    """{"input": str, "target": str} → (src_ids, src_mask, tgt_ids, tgt_mask).

    src_ids: full tokenized source including BOS and EOS.
    tgt_ids: BOS stripped, EOS kept (same convention as MultiFieldMonomialDataCollator).
    """

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict]) -> dict:
        tok = self.tokenizer
        pad = tok.pad_token_id

        src_encs = [tok.encode(item["input"]) for item in batch]
        tgt_encs = [tok.encode(item.get("target", ""))[1:]   # strip BOS, keep EOS
                    for item in batch]

        B        = len(batch)
        max_src  = max(len(e) for e in src_encs) if src_encs else 1
        max_tgt  = max((len(e) for e in tgt_encs if e), default=1)

        src_ids = torch.full((B, max_src), pad, dtype=torch.long)
        src_m   = torch.zeros(B, max_src, dtype=torch.bool)
        tgt_ids = torch.full((B, max_tgt), pad, dtype=torch.long)
        tgt_m   = torch.zeros(B, max_tgt, dtype=torch.bool)

        for i, (src, tgt) in enumerate(zip(src_encs, tgt_encs)):
            src_ids[i, :len(src)] = torch.tensor(src)
            src_m[i, :len(src)]   = True
            if tgt:
                tgt_ids[i, :len(tgt)] = torch.tensor(tgt)
                tgt_m[i, :len(tgt)]   = True

        return {"src_ids": src_ids, "src_mask": src_m,
                "tgt_ids": tgt_ids, "tgt_mask": tgt_m}
