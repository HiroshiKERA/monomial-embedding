# Monomial Embedding モデル

`core/monomial_model.py` の設計・実装まとめ。

---

## 1. データ形式：C/E multi-field テキスト

各モノミアルを次の形式でトークン列として表現する：

```
C{c0}_{l0} C{c1}_{l1} ... E{v0}{e0} E{v1}{e1} ... <follow>
```

- `C3_f2 C1_f7` — 係数 3 (mod 2), 係数 1 (mod 7)
- `C-5_int` — 係数 −5（整数データ）
- `Ex2 Ey0` — x²y⁰
- `+` — 同一多項式の次の項が続く（`FOLLOW_PLUS = 0`）
- `|` — 次の多項式が続く（`FOLLOW_PIPE = 1`）
- 末尾は `[EOS]` で終端（`FOLLOW_EOS = 2`）

複数の多項式（F や G など）は `|` で連結して 1 文字列にする。

---

## 2. Tokenizer と vocab

`vocab.yaml` から `PreTrainedTokenizerFast` (HuggingFace) を構築する。  
tokenizer が語彙の唯一のオーナーとなり、gid の管理を担う。

```yaml
# vocab.yaml（int データの例）
special_vocab:
  bos_token: '[BOS]'
  eos_token: '[EOS]'
  pad_token: '[PAD]'
  unk_token: '[UNK]'
vocab:
  - C-200_int   # gid = 0
  - C-199_int   # gid = 1
  ...
  - C200_int    # gid = 400
  - Ex0         # gid = 401
  ...
  - '|'         # gid = 429
  # special tokens は vocab の後に追加 → gid = 430+
```

- **gid（global token ID）**= tokenizer 内部の整数 ID
- `tokenizer.eos_token_id` → `FOLLOW_EOS` の gid
- `tokenizer.pad_token_id` → パディング値
- `tokenizer.get_vocab()` → `token_to_gid` 辞書

tokenizer は `TemplateProcessing` で encode 時に `[BOS] ... [EOS]` を自動付与する。

---

## 3. Tokenizer + Reshape によるシーケンス化

`MultiFieldMonomialDataCollator._encode(text)` の処理：

```
入力: "C3_f2 C1_f7 Ex2 Ey0 + C1_f2 C2_f7 Ex1 Ey1"

tokenizer.encode(text)
  → [bos, C3_f2, C1_f7, Ex2, Ey0, +, C1_f2, C2_f7, Ex1, Ey1, eos]
     ↑ 除去

ids[1:]  # BOS を除去、EOS は保持
  → [C3_f2, C1_f7, Ex2, Ey0, +, C1_f2, C2_f7, Ex1, Ey1, eos]
     長さ = 10 = L*w  (L=2, w=k+n_vars+1=2+2+1=5)

reshape(L=2, w=5)
  → [[C3_f2, C1_f7, Ex2, Ey0, +  ],   # monomial 0: coeff[0:2] | exp[2:4] | follow[4]
     [C1_f2, C2_f7, Ex1, Ey1, eos]]   # monomial 1: EOS が follow スロットに収まる
```

**なぜ reshape が常に成立するか**：  
L モノミアルのテキストには `L*(k+n_vars)` 個の C/E トークン + `(L-1)` 個の `+`/`|` + 1 個の `[EOS]`  
= `L*(k+n_vars) + L = L*(k+n_vars+1) = L*w` トークン（BOS 除去後）が含まれる。

`monomials_to_ce_text(coeff_local, exp_local, follow, coeff_tokens, exp_tokens)` が逆変換（local index → テキスト）。

---

## 4. Collator 出力

`MultiFieldMonomialDataCollator.__call__` の戻り値（4 テンソル）：

| キー | 形状 | 内容 |
|-----|------|------|
| `src_ids`  | `(B, S, w)` | src モノミアルの gid。`w = k+n_vars+1` |
| `src_mask` | `(B, S)` | `True` = 有効位置 |
| `tgt_ids`  | `(B, T, w)` | tgt モノミアルの gid |
| `tgt_mask` | `(B, T)` | `True` = 有効位置 |

パディング位置は `pad_token_id` で埋める。

---

## 5. 入力埋め込み：MultiFieldMonomialEmbedding

単一の `nn.Embedding(vocab_size, d_model)` を全トークン種で共有する。

入力 `ids (B, L, w)` をスロットごとに lookup して合算：

```
monomial_emb = coeff_scale × Σ_j emb[ids[..., j]]              # j ∈ [0, k)
             + (Σ_v emb[ids[..., k+v]] + emb[ids[..., -1]]) / (n_vars + 1)
             ↑ 係数（スケール付き sum）         ↑ 指数 + follow（正規化 sum）
```

- `coeff_scale` — 係数表現の重み付け（アブレーション変数）
- `coeff_noise_std` — 訓練時に係数 sum にノイズを加算（アブレーション変数）
- `src_emb`・`tgt_emb` は独立したパラメータを持つ（エンコーダ・デコーダ別）

---

## 6. アーキテクチャ

```
MultiFieldMonomialModel
 ├─ src_emb        : MultiFieldMonomialEmbedding  (encoder側)
 ├─ tgt_emb        : MultiFieldMonomialEmbedding  (decoder側)
 ├─ bos_emb        : nn.Parameter (1, 1, d)       — 学習可能な decoder 先頭位置
 ├─ src_pos_emb    : nn.Embedding (max_src_len+4, d)
 ├─ tgt_pos_emb    : nn.Embedding (max_tgt_len+4, d)
 ├─ encoder        : TransformerEncoder  (norm_first=True, batch_first=True)
 ├─ decoder        : TransformerDecoder  (norm_first=True, batch_first=True)
 └─ head           : MonomialDecodeHead
```

**Encoder**：`src_emb(src_ids) + src_pos_emb` → TransformerEncoder（因果マスクなし）  
**Decoder**：`[bos_emb, tgt_emb(tgt_ids)] + tgt_pos_emb` → TransformerDecoder（因果マスクあり）

---

## 7. Mapping Buffer（local index ↔ gid）

出力ヘッドは **local index**（各カテゴリ内の 0-based 番号）を予測する。  
損失計算では GT の gid を local index に変換し、生成では local index を gid に変換して次ステップの embedding に渡す。

モデルに `register_buffer` として保持（GPU に自動移動）：

| バッファ | 形状 | 方向 | 用途 |
|---------|------|------|------|
| `coeff_gid_map`  | `(k, max_coeff_size)` | local→gid | 生成時の embedding 入力 |
| `exp_gid_map`    | `(n_vars, max_exp_size)` | local→gid | 同上 |
| `follow_gid_map` | `(3,)` | local→gid | PLUS/PIPE/EOS の gid |
| `coeff_local_map` | `(k, vocab_size)` | gid→local | 損失計算 |
| `exp_local_map`   | `(n_vars, vocab_size)` | gid→local | 同上 |
| `follow_local_map` | `(vocab_size,)` | gid→local | 同上 |

マップに存在しない gid（パディング、他カテゴリのトークン）は `-1` を返す。

`_gid_to_local(tgt_ids)` が `tgt_ids (B, T, w)` から coeff/exp/follow の gid を split し、
対応する local_map で一括変換する：

```python
c_gids  = tgt_ids[..., :k]    # (B, T, k)
e_gids  = tgt_ids[..., k:-1]  # (B, T, n_vars)
f_gids  = tgt_ids[..., -1]    # (B, T)
c_local = stack([coeff_local_map[j][c_gids[..., j]] for j in range(k)], dim=-1)
e_local = stack([exp_local_map[v][e_gids[..., v]]   for v in range(n_vars)], dim=-1)
f_local = follow_local_map[f_gids]
```

---

## 8. 出力ヘッド

`MonomialDecodeHead` は 1 hidden state から 3 種の logit を並列計算：

```
hidden (B, L, d)
 ├─ coeff_heads[j] : Linear(d, coeff_sizes[j])  → (B, L, coeff_sizes[j])  × k
 ├─ exp_heads[v]   : Linear(d, exp_sizes[v])    → stack → (B, L, n_vars, exp_sizes[v])
 └─ follow_head    : Linear(d, 3)               → (B, L, 3)
```

戻り値：`{"coeffs": list[Tensor], "exps": Tensor, "follow": Tensor}`

---

## 9. 損失計算と forward

```python
# teacher forcing: dec_ids は tgt の先頭 T-1 モノミアル
dec_ids = tgt_ids[:, :-1]           # (B, T-1, w) — None if T==1
hidden  = _decode(memory, src_mask, dec_ids)  # (B, T, d)  ← BOS 先頭で T 位置になる
logits  = head(hidden)

c_local, e_local, f_local = _gid_to_local(tgt_ids)  # (B, T, k), (B, T, n_vars), (B, T)
loss = compute_loss(logits, c_local, e_local, f_local, tgt_mask)
```

`compute_loss` の内訳：

```
step_loss = coeff_weight × Σ_j CE(coeffs[j], c_local[j])
          + Σ_v CE(exps[v], e_local[v])
          + CE(follow, f_local)

loss = Σ (step_loss × mask) / Σ mask
```

- `CrossEntropyLoss(ignore_index=-1)` — `-1` 位置（パディング）を自動スキップ
- `mask` 乗算で `False` 位置も除外（二重安全網）

`forward()` の戻り値：

```python
{"loss": Tensor, "tgt_c_local": Tensor, "tgt_e_local": Tensor, "tgt_f_local": Tensor,
 "coeffs": ..., "exps": ..., "follow": ...}
```

`tgt_*_local` は trainer の `_compute_token_acc` で使用。

---

## 10. 自己回帰生成

```python
memory = _encode(src_ids, src_mask)
gen_ids    = []  # 各要素 = [c0_gid,...,ck_gid, e0_gid,...,en_gid, f_gid]（長さ w）
gen_c_local, gen_e_local, gen_f_local = [], [], []  # monomials_to_ce_text 用

for _ in range(max_monomials):
    tgt    = tensor([gen_ids]) if gen_ids else None   # (1, t, w)
    hidden = _decode(memory, src_mask, tgt)           # (1, t+1, d)
    logits = head(hidden[:, -1:, :])                  # 最終位置のみ

    # local index（各ヘッドの argmax）
    next_c = [coeffs[j][0,0].argmax() for j in range(k)]
    next_e = exps[0,0].argmax(-1).tolist()
    next_f = follow[0,0].argmax().item()

    # local → gid（次ステップの embedding 入力用）
    c_gids = [coeff_gid_map[j, next_c[j]] for j in range(k)]
    e_gids = [exp_gid_map[v, next_e[v]]   for v in range(n_vars)]
    f_gid  = follow_gid_map[next_f]

    gen_ids.append(c_gids + e_gids + [f_gid])  # ← 次ステップの decoder 入力
    gen_c_local.append(next_c)                 # ← テキスト出力用
    gen_e_local.append(next_e)
    gen_f_local.append(next_f)

    if next_f == FOLLOW_EOS:
        break

return monomials_to_ce_text(gen_c_local, gen_e_local, gen_f_local, coeff_tokens, exp_tokens)
```

`gen_ids` は **gid** で管理（embedding の index として直接使う）。  
`gen_c_local` 等は **local index** で管理（`monomials_to_ce_text` でトークン文字列に変換）。

---

## 11. Config の構築（train.py）

`_build_vocab_config(vocab_path, var_names)` が tokenizer と token リストを返す：

```python
tokenizer, coeff_tokens, exp_tokens, labels = _build_vocab_config(vocab_path, var_names)
# tokenizer    : PreTrainedTokenizerFast（BOS/EOS テンプレート付き）
# coeff_tokens : list[list[str]] — フィールドごとの C トークン列
# exp_tokens   : list[list[str]] — 変数ごとの E トークン列（指数値昇順）
# labels       : list[str]       — フィールド名（coeff_tokens と同順）

cfg = MultiFieldMonomialConfig(
    tokenizer=tokenizer,
    coeff_tokens=coeff_tokens,
    exp_tokens=exp_tokens,
    labels=labels,
    var_names=var_names,
    ...
)
# cfg.token_to_gid, cfg.eos_gid, cfg.pad_gid は __post_init__ で tokenizer から自動設定
```

---

## 12. クラス・関数一覧

| 名前 | 種別 | 役割 |
|------|------|------|
| `FOLLOW_PLUS / PIPE / EOS` | 定数 | follow ヘッドの出力インデックス (0/1/2) |
| `monomials_to_ce_text` | 関数 | local index リスト → CE テキスト |
| `MultiFieldMonomialConfig` | dataclass | tokenizer ベースの設定（語彙・アーキテクチャ） |
| `MultiFieldMonomialEmbedding` | Module | `(B,L,w)` 単一テンソル → `(B,L,d)` |
| `MonomialDecodeHead` | Module | `hidden → {coeffs, exps, follow}` |
| `compute_loss` | 関数 | local index ベースの CE 損失（ignore_index=-1） |
| `_build_gid_map` | 関数 | `local_idx → gid` テンソル構築 |
| `_build_local_map` | 関数 | `gid → local_idx` テンソル構築 |
| `MultiFieldMonomialModel` | Module | encoder-decoder 本体 |
| `MultiFieldMonomialDataCollator` | クラス | tokenizer + reshape → 4 テンソルバッチ |
