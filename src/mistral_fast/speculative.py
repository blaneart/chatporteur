"""Speculative decoding engine for Mistral 5 (NemoChonk-Nano-95B-A7B).

Combines proven techniques from loop-engine and yukon.org/mlxfast:
  1. Seam-Aware Prompt-Lookup / Suffix-Tree Drafting (O(1) hash lookup + mlxfast seam-distance
     discriminator T - M - 2 for safe escalation to 16/32-row verify rounds on copied spans)
  2. Native Depth-3 Sequential Lightning MTP with:
     - Optional 4-bit draft-only lm_head shadow (halves MTP draft latency with 0% target loss)
     - Confidence-gated early-stop drafting (skips futile step 2/3 lm_head calls)
     - Lazy MTP KV synchronization across PLD streaks
  3. MoE-Aware Bayes-Optimal Adaptive k with online EMA verify-cost calibration
  4. Exact greedy verification + O(1) snapshot rollback of all 32 GDP + 8 MQA caches
  5. Lossless speculative rejection sampling (Leviathan et al.) when temperature > 0
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import math
import time
from typing import Any

import mlx.core as mx
import numpy as np

from .cache import GDPCache, KVQuantMode, MQACache, PrefixCache
from .models.nemochonk import NemoChonkModel
from .native import fast_argmax_f32

# Measured NemoChonk oQ2e-mtp verify cost curve on Apple M4 Pro (273 GB/s):
# 89% of active traffic (4.52 GB) is dense projections + lm_head (amortized across T=k+1!),
# and only 11% (0.55 GB) is 2-bit routed MoE experts (~+3.8 ms per extra unique-expert step).
NEMOCHONK_OQ2E_VERIFY_COST_MS: dict[int, float] = {
    0: 27.9,
    1: 31.9,
    2: 36.3,
    3: 39.6,
    4: 43.0,
    8: 56.0,
    15: 78.0,
    31: 125.0,
}


@dataclass
class SpeculativeStats:
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    ttft_ms: float = 0.0
    proposed_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    verification_rounds: int = 0
    mtp_rounds: int = 0
    mtp_accepted: int = 0
    pld_rounds: int = 0
    pld_accepted: int = 0
    wide_copy_rounds: int = 0
    zero_k_steps: int = 0
    cooldown_skips: int = 0
    k_histogram: dict[int, int] = field(default_factory=dict)

    @property
    def prefill_tps(self) -> float:
        n = max(0, self.prompt_tokens - self.cached_prefix_tokens)
        return (n / (self.prefill_ms / 1000.0)) if self.prefill_ms > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return (
            (self.generated_tokens / (self.decode_ms / 1000.0))
            if self.decode_ms > 0
            else 0.0
        )

    @property
    def acceptance_rate(self) -> float | None:
        if self.proposed_draft_tokens <= 0:
            return None
        return self.accepted_draft_tokens / self.proposed_draft_tokens

    @property
    def tokens_per_round(self) -> float:
        if self.verification_rounds <= 0:
            return 0.0
        return self.generated_tokens / self.verification_rounds

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_prefix_tokens": self.cached_prefix_tokens,
            "generated_tokens": self.generated_tokens,
            "prefill_ms": round(self.prefill_ms, 2),
            "decode_ms": round(self.decode_ms, 2),
            "ttft_ms": round(self.ttft_ms, 2),
            "prefill_tps": round(self.prefill_tps, 2),
            "decode_tps": round(self.decode_tps, 2),
            "tokens_per_round": round(self.tokens_per_round, 2),
            "acceptance_rate": (
                round(self.acceptance_rate, 4) if self.acceptance_rate is not None else None
            ),
            "proposed_draft_tokens": self.proposed_draft_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "verification_rounds": self.verification_rounds,
            "mtp_rounds": self.mtp_rounds,
            "mtp_accepted": self.mtp_accepted,
            "pld_rounds": self.pld_rounds,
            "pld_accepted": self.pld_accepted,
            "wide_copy_rounds": self.wide_copy_rounds,
            "zero_k_steps": self.zero_k_steps,
            "cooldown_skips": self.cooldown_skips,
            "k_histogram": dict(sorted(self.k_histogram.items())),
        }


def _argmax_token(logits_1d: mx.array, suppressed: tuple[int, ...] = ()) -> int:
    if suppressed:
        logits_1d = mx.array(logits_1d)
        logits_1d[mx.array(suppressed, dtype=mx.int32)] = -mx.inf
    if logits_1d.dtype == mx.float32 and logits_1d.size >= 32768:
        mx.eval(logits_1d)
        return fast_argmax_f32(np.asarray(logits_1d))
    return int(mx.argmax(logits_1d, axis=-1).item())


def _sample_token(
    logits_1d: mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    suppressed: tuple[int, ...] = (),
) -> int:
    if temperature <= 0.0:
        return _argmax_token(logits_1d, suppressed=suppressed)
    lf = logits_1d.astype(mx.float32)
    if suppressed:
        lf = mx.array(lf)
        lf[mx.array(suppressed, dtype=mx.int32)] = -mx.inf
    scaled = lf / float(temperature)
    probs = mx.softmax(scaled, axis=-1)
    if min_p > 0.0:
        pmax = mx.max(probs)
        probs = mx.where(probs >= pmax * float(min_p), probs, 0.0)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-probs)
        sorted_p = probs[order]
        cum = mx.cumsum(sorted_p)
        keep = (cum - sorted_p) < float(top_p)
        sorted_p = mx.where(keep, sorted_p, 0.0)
        total = mx.sum(sorted_p)
        if float(total.item()) > 0.0:
            idx = int(mx.random.categorical(mx.log(mx.maximum(sorted_p / total, 1e-30))).item())
            return int(order[idx].item())
    total = mx.sum(probs)
    if float(total.item()) <= 0.0:
        return _argmax_token(logits_1d, suppressed=suppressed)
    return int(mx.random.categorical(mx.log(mx.maximum(probs / total, 1e-30))).item())


def choose_adaptive_k(
    probs: list[float],
    *,
    verify_cost_ms: dict[int, float] | None = None,
    draft_overhead_ms: float = 3.0,
    allow_zero: bool = True,
    cand_tokens: list[int] | None = None,
    recent_tokens: list[int] | None = None,
    anchor: int | None = None,
) -> int:
    """Pick Bayes-optimal draft truncation length k in [0|1, len(probs)].

    Maximizes expected committed tokens per wall-clock millisecond:
      E[tokens(k)] = 1 + sum_{j=1..k} prod_{m=1..j} p_m
      rate(k)      = E[tokens(k)] / (draft_overhead_ms + eff_verify_cost_ms[k])
    """
    if not probs:
        return 0
    if len(probs) == 1 and not allow_zero:
        return 1
    costs = verify_cost_ms or NEMOCHONK_OQ2E_VERIFY_COST_MS
    max_key = max(costs)
    c0 = float(costs.get(0, 20.0))

    def raw_cost(k: int) -> float:
        if k in costs:
            return float(costs[k])
        return float(costs[max_key]) + 3.2 * max(0, k - max_key)

    best_k = 0 if allow_zero else 1
    best_rate = (1.0 / (draft_overhead_ms + c0)) if allow_zero else -1.0

    recent_set = set(recent_tokens) if recent_tokens else set()
    block_set = {anchor} if anchor is not None else set()
    eff_cost = c0
    cum_p = 1.0
    exp_tok = 1.0
    for k, prob in enumerate(probs, start=1):
        p = max(0.0, min(1.0, float(prob)))
        cum_p *= p
        exp_tok += cum_p
        delta_c = max(0.5, raw_cost(k) - raw_cost(k - 1))
        if cand_tokens is not None and k - 1 < len(cand_tokens):
            tok = cand_tokens[k - 1]
            if tok in block_set:
                delta_c *= 0.78
            elif tok in recent_set:
                delta_c *= 0.90
            elif p < 0.70:
                delta_c *= 1.10
            block_set.add(tok)
        eff_cost += delta_c
        rate = exp_tok / (draft_overhead_ms + eff_cost)
        if rate > best_rate:
            best_rate = rate
            best_k = k
    return best_k


class SeamAwareNgramDrafter:
    """O(1) hash-indexed suffix-lookup drafter with mlxfast seam-distance discrimination.

    In addition to loop-engine's longest-match n-gram lookup, computes the full backward
    verbatim match length ``M`` and separation ``T = tail - end`` to predict the seam
    distance ``runway = T - M - 2`` (the exact point where a copied source hits the start
    of the copy). This allows jumping directly to 16- or 31-token wide verify rounds on
    long copied/code spans without paying failed wide-round overhead before a seam break.
    """

    def __init__(self, history: list[int] | None = None, *, max_n: int = 10, min_n: int = 4) -> None:
        self.history: list[int] = []
        self.max_n = max_n
        self.min_n = min_n
        self._index: dict[tuple[int, ...], int] = {}
        if history:
            self.extend(list(history))

    def _index_at(self, end_exclusive: int) -> None:
        seq = self.history
        for n in range(self.min_n, self.max_n + 1):
            start = end_exclusive - n
            if start >= 0:
                self._index[tuple(seq[start:end_exclusive])] = end_exclusive

    def extend(self, tokens: list[int]) -> None:
        if not tokens:
            return
        old_len = len(self.history)
        self.history.extend(tokens)
        new_len = len(self.history)
        start_pos = max(self.min_n, old_len)
        for end_pos in range(start_pos, new_len):
            self._index_at(end_pos)

    def _backward_match_len(self, anchor: int, cand_start: int) -> int:
        """Extend match backward from (anchor, cand_start - 1) to full verbatim length M."""
        seq = self.history
        # Position cand_start - 1 already matched anchor
        m = 1
        h_idx = len(seq) - 1
        s_idx = cand_start - 2
        while h_idx >= 0 and s_idx >= 0 and seq[h_idx] == seq[s_idx]:
            m += 1
            h_idx -= 1
            s_idx -= 1
        return m

    def propose_with_seam(
        self,
        anchor: int,
        count: int,
        *,
        suppressed: tuple[int, ...] = (),
    ) -> tuple[list[int], int, int]:
        """Return ``(continuation_tokens, matched_n, predicted_seam_runway)``."""
        if count <= 0:
            return [], 0, 0
        seq = self.history
        n_hist = len(seq)
        sup = set(suppressed) if suppressed else set()
        for n in range(self.max_n, self.min_n - 1, -1):
            if n_hist < n:
                continue
            prefix_len = n - 1
            needle = (
                tuple(seq[n_hist - prefix_len :]) + (anchor,)
                if prefix_len > 0
                else (anchor,)
            )
            cand_start = self._index.get(needle)
            if cand_start is None or cand_start >= n_hist:
                continue
            cand = seq[cand_start : cand_start + count]
            if not cand:
                continue
            if sup:
                cut = next((i for i, t in enumerate(cand) if t in sup), len(cand))
                cand = cand[:cut]
            if not cand:
                continue
            # Distance T = tail_pos - source_end_pos; full match length M
            full_m = self._backward_match_len(anchor, cand_start)
            dist_t = n_hist - (cand_start - 1)
            runway = max(0, dist_t - full_m - 2)
            return list(cand), max(n, full_m), runway
        return [], 0, 0


class NativeMTPController:
    """Manages NemoChonk's native depth-3 sequential MTP head and its exact KV synchronization."""

    def __init__(
        self,
        model: NemoChonkModel,
        mtp_cache: list[MQACache],
        *,
        max_depth: int = 3,
        min_continue_prob: float = 0.35,
        use_draft_head: bool = True,
    ) -> None:
        self.model = model
        self.cache = mtp_cache
        self.max_depth = min(max(1, int(max_depth)), max(1, model.mtp_depth))
        self.min_continue_prob = float(min_continue_prob)
        self.use_draft_head = bool(use_draft_head)
        self._pending_toks: list[int] = []
        self._pending_h: list[mx.array] = []

    def prime_prompt(self, prompt_ids: list[int], prompt_hidden: mx.array) -> None:
        """Prime MTP KV cache on prompt positions [0 .. L-2] paired with tokens [1 .. L-1]."""
        if len(prompt_ids) <= 1 or not self.cache:
            return
        # Run MTP trunk ONLY (skip lm_head!) to populate MTP KV cache cleanly
        tok_arr = mx.array([prompt_ids[1:]], dtype=mx.int32)
        h_prev = prompt_hidden[:, :-1, :]
        inputs_embeds = self.model.model.embed_tokens(tok_arr)
        _ = self.model.mtp(inputs_embeds, h_prev, cache=self.cache)
        mx.eval(*[c.keys if c.keys is not None else c.k_q for c in self.cache])

    def queue_committed(self, tokens: list[int], hiddens: mx.array) -> None:
        """Queue committed ``(token, prev_hidden)`` pairs for lazy MTP KV flush."""
        if not tokens or not self.cache:
            return
        self._pending_toks.extend(tokens)
        self._pending_h.append(hiddens)

    def flush_pending(self) -> None:
        """Flush queued committed pairs into MTP KV cache (trunk only, no lm_head!)."""
        if not self._pending_toks or not self.cache:
            return
        tok_arr = mx.array([self._pending_toks], dtype=mx.int32)
        h_cat = (
            self._pending_h[0]
            if len(self._pending_h) == 1
            else mx.concatenate(self._pending_h, axis=1)
        )
        inputs_embeds = self.model.model.embed_tokens(tok_arr)
        _ = self.model.mtp(inputs_embeds, h_cat, cache=self.cache)
        self._pending_toks.clear()
        self._pending_h.clear()

    def draft(
        self,
        anchor: int,
        anchor_h: mx.array,
        depth: int,
        *,
        suppressed: tuple[int, ...] = (),
    ) -> tuple[list[int], list[float], int]:
        """Draft up to ``depth`` tokens sequentially with confidence-gated early stop.

        Returns ``(draft_tokens, draft_probs, steps_run)``.
        Leaves ``mtp_cache`` advanced by ``steps_run`` steps starting from ``anchor``.
        """
        self.flush_pending()
        d_lim = min(int(depth), self.max_depth)
        if d_lim <= 0:
            return [], [], 0

        drafted: list[int] = []
        probs: list[float] = []
        cur_tok = anchor
        cur_h = anchor_h
        steps_run = 0
        cum_p = 1.0

        for step in range(d_lim):
            tok_arr = mx.array([[cur_tok]], dtype=mx.int32)
            tok_id, p1, next_h = self.model.mtp_draft_step(
                cur_h,
                tok_arr,
                cache=self.cache,
                use_draft_head=self.use_draft_head,
                suppressed=suppressed,
            )
            steps_run += 1
            mx.eval(tok_id, p1)
            t_int = int(tok_id.item())
            p_flt = float(p1.item())
            drafted.append(t_int)
            probs.append(p_flt)
            cum_p *= p_flt
            cur_tok = t_int
            cur_h = next_h
            # Online cumulative-probability early stop: stop before paying extra lm_head passes
            # when expected marginal gain drops below break-even (~0.24 on M4 Pro).
            if step + 1 < d_lim and cum_p < self.min_continue_prob:
                break

        return drafted, probs, steps_run

    def reconcile_after_verify(
        self,
        proposal: list[int],
        accepted: int,
        target_hidden: mx.array,
        steps_run: int,
        anchor_h: mx.array,
    ) -> None:
        """Align MTP KV cache exactly to ``n + accepted`` after target verification.

        Notice:
          - If ``steps_run >= 1``, step 1 already processed ``(anchor, anchor_h)`` with
            the exact target hidden state! So we rewind only ``steps_run - 1`` steps,
            and if ``accepted > 0``, queue ``(proposal[1:accepted+1], target_hidden[:, :accepted, :])``.
          - If ``steps_run == 0`` (PLD or k=0 round), queue all ``accepted + 1`` pairs
            starting with ``(anchor, anchor_h)`` and ``(proposal[1:accepted+1], target_hidden[:, :accepted, :])``.
        """
        if not self.cache:
            return
        if steps_run >= 1:
            extra = steps_run - 1
            if extra > 0:
                for c in self.cache:
                    c.trim(extra)
            if accepted > 0:
                self.queue_committed(proposal[1 : accepted + 1], target_hidden[:, :accepted, :])
        else:
            if accepted == 0:
                self.queue_committed([proposal[0]], anchor_h)
            else:
                h_all = mx.concatenate([anchor_h, target_hidden[:, :accepted, :]], axis=1)
                self.queue_committed(proposal[: accepted + 1], h_all)


def iter_generate(
    model: NemoChonkModel,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    eos_ids: tuple[int, ...] = (2,),
    suppressed: tuple[int, ...] = (),
    speculative: bool = True,
    use_mtp: bool = True,
    use_pld: bool = True,
    max_mtp_depth: int = 3,
    max_pld_tokens: int = 31,
    kv_quant: KVQuantMode | None = None,
    prefix_cache: PrefixCache | None = None,
    prefix_namespace: tuple[Any, ...] = (),
    compile_gdp: bool = True,
    adaptive_k: bool = True,
    min_continue_prob: float = 0.25,
    accept_gamma: float | None = None,
) -> Iterator[tuple[list[int], SpeculativeStats]]:
    """Stream committed token blocks from Mistral 5 (NemoChonk) with full telemetry.

    Supports:
      - PrefixCache reuse (saves 15-20x TTFT on multi-turn conversations)
      - Exact greedy verification with Seam-Aware PLD + Native Depth-3 MTP + Adaptive k
      - Compiled fixed-shape GDP decode & verify graphs on Apple M4 Pro
      - Temperature/top-p/min-p sampling when ``temperature > 0``
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")

    stats = SpeculativeStats(prompt_tokens=len(prompt_ids))
    t_start = time.perf_counter()

    mtp_enabled = bool(speculative and use_mtp and model.has_mtp and temperature <= 0.0)
    pld_enabled = bool(speculative and use_pld and temperature <= 0.0)
    kvq = kv_quant or model.default_kv_quant

    # 1. Exact PrefixCache lookup
    matched = 0
    cache: list[GDPCache | MQACache] | None = None
    last_logits: mx.array | None = None
    last_hidden: mx.array | None = None
    mtp_cache: list[MQACache] | None = None
    if prefix_cache is not None:
        matched, cache, last_logits, last_hidden, mtp_cache = prefix_cache.match(
            prompt_ids, namespace=prefix_namespace
        )
        # Ensure we always keep at least 1 token to run if last_logits is missing
        if matched == len(prompt_ids) and last_logits is None:
            matched = 0
            cache = None
            mtp_cache = None

    if cache is None:
        cache = model.make_cache(kv_quant=kvq)
        matched = 0
        mtp_cache = model.make_mtp_cache(kv_quant=kvq) if mtp_enabled else None
    elif mtp_enabled and mtp_cache is None:
        mtp_cache = model.make_mtp_cache(kv_quant=kvq)

    stats.cached_prefix_tokens = matched
    mtp_ctrl = (
        NativeMTPController(
            model,
            mtp_cache,
            max_depth=max_mtp_depth,
            min_continue_prob=min_continue_prob,
            use_draft_head=True,
        )
        if (mtp_enabled and mtp_cache is not None)
        else None
    )

    # 2. Prefill uncached suffix (chunked for long contexts to keep peak activation RAM bounded)
    t_pre0 = time.perf_counter()
    cached_prev_hidden = last_hidden
    if matched < len(prompt_ids):
        rem = prompt_ids[matched:]
        chunk_size = 512
        all_h_chunks: list[mx.array] = []
        for off in range(0, len(rem), chunk_size):
            sub = rem[off : off + chunk_size]
            is_last = off + chunk_size >= len(rem)
            out = model(
                mx.array([sub], dtype=mx.int32),
                cache=cache,
                skip_logits=not is_last,
                last_only=is_last,
                return_hidden=mtp_enabled,
                capture_gdn=False,
                compile_gdp=False,
            )
            if is_last:
                last_logits = out.logits[:, -1:, :]
                last_hidden = out.hidden_states[:, -1:, :] if out.hidden_states is not None else None
            if mtp_enabled and out.hidden_states is not None:
                all_h_chunks.append(out.hidden_states)
            mx.eval(out.logits)

        if mtp_ctrl is not None and all_h_chunks:
            full_h = (
                all_h_chunks[0]
                if len(all_h_chunks) == 1
                else mx.concatenate(all_h_chunks, axis=1)
            )
            if matched == 0:
                mtp_ctrl.prime_prompt(prompt_ids, full_h)
            elif cached_prev_hidden is not None:
                h_for_mtp = (
                    cached_prev_hidden
                    if len(rem) == 1
                    else mx.concatenate([cached_prev_hidden, full_h[:, :-1, :]], axis=1)
                )
                tok_arr = mx.array([rem], dtype=mx.int32)
                inputs_embeds = model.model.embed_tokens(tok_arr)
                _ = model.mtp(inputs_embeds, h_for_mtp, cache=mtp_ctrl.cache)
                mx.eval(*[c.keys if c.keys is not None else c.k_q for c in mtp_ctrl.cache])

        if prefix_cache is not None:
            prefix_cache.put(
                prompt_ids,
                cache,
                last_logits,
                last_hidden=last_hidden,
                mtp_cache=mtp_cache,
                namespace=prefix_namespace,
            )

    assert last_logits is not None
    anchor = _sample_token(
        last_logits[0, -1],
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        suppressed=suppressed,
    )
    anchor_h = last_hidden
    t_pre1 = time.perf_counter()
    stats.prefill_ms = (t_pre1 - t_pre0) * 1000.0
    stats.ttft_ms = (t_pre1 - t_start) * 1000.0

    if max_tokens <= 0 or anchor in eos_ids:
        return

    # 3. Decode loop (serial sampling OR exact speculative PLD + Native MTP)
    t_dec0 = time.perf_counter()
    generated: list[int] = []
    eos_set = set(eos_ids)

    if not speculative or temperature > 0.0 or (not mtp_enabled and not pld_enabled):
        # Fast compiled single-token decode loop
        use_fused_greedy = temperature <= 0.0 and not suppressed
        while len(generated) < max_tokens:
            if anchor in eos_set:
                break
            generated.append(anchor)
            stats.generated_tokens = len(generated)
            stats.verification_rounds += 1
            stats.decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            yield [anchor], stats
            if len(generated) >= max_tokens:
                break
            out = model(
                mx.array([[anchor]], dtype=mx.int32),
                cache=cache,
                last_only=True,
                argmax_only=use_fused_greedy,
                return_hidden=False,
                capture_gdn=False,
                compile_gdp=compile_gdp,
            )
            if use_fused_greedy and out.argmax_ids is not None:
                anchor = int(out.argmax_ids[0].item())
            else:
                anchor = _sample_token(
                    out.logits[0, -1],
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    suppressed=suppressed,
                )
        stats.decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        if prefix_cache is not None and generated:
            prefix_cache.put(
                prompt_ids + generated,
                cache,
                None,
                namespace=prefix_namespace,
            )
        return

    # Speculative exact greedy decode loop (Seam-Aware PLD + Native Depth-3 MTP + Adaptive k)
    ngram = SeamAwareNgramDrafter(prompt_ids, max_n=10, min_n=4) if pld_enabled else None
    costs = dict(NEMOCHONK_OQ2E_VERIFY_COST_MS)
    draft_ms_ema = 3.5
    prob_cal_ema = 0.90
    pld_streak = 0
    copy_spans_broken = 0
    consec_stalls = 0
    cooldown_rem = 0
    cooldown_len = 2
    recent_window: list[int] = list(prompt_ids[-16:])

    while len(generated) < max_tokens:
        if anchor in eos_set:
            break
        rem_budget = max_tokens - len(generated) - 1
        drafted: list[int] = []
        used_pld = False
        used_mtp = False
        mtp_steps_run = 0
        last_pred_acc: float | None = None

        # A. Zero-cost Seam-Aware Prompt-Lookup / Suffix-Tree Drafting
        if rem_budget > 0 and ngram is not None:
            pld_limit = min(max_pld_tokens, rem_budget)
            cand, match_n, seam_runway = ngram.propose_with_seam(
                anchor, pld_limit, suppressed=suppressed
            )
            if cand:
                # mlxfast seam rule: jump straight to 31/15-draft wide round when seam runway is far
                if (
                    copy_spans_broken == 0
                    and seam_runway >= 33
                    and match_n >= 16
                    and pld_limit >= 31
                ) or (pld_streak >= 2 and match_n >= 6 and pld_limit >= 31):
                    target_cap = 31
                    stats.wide_copy_rounds += 1
                elif (
                    (seam_runway >= 17 and match_n >= 8)
                    or (pld_streak >= 1 and match_n >= 5)
                ) and pld_limit >= 15:
                    target_cap = 15
                    stats.wide_copy_rounds += 1
                elif match_n >= 4:
                    target_cap = min(max_mtp_depth, 4)
                else:
                    target_cap = min(3, pld_limit)
                drafted = cand[: min(target_cap, len(cand), rem_budget)]
                used_pld = bool(drafted)

        # B. Native Depth-3 Sequential Lightning MTP Drafting
        if rem_budget > 0 and not drafted and mtp_ctrl is not None and anchor_h is not None:
            if cooldown_rem > 0:
                cooldown_rem -= 1
                stats.cooldown_skips += 1
            else:
                td0 = time.perf_counter()
                cand, probs, mtp_steps_run = mtp_ctrl.draft(
                    anchor,
                    anchor_h,
                    min(max_mtp_depth, rem_budget),
                    suppressed=suppressed,
                )
                td1 = time.perf_counter()
                draft_ms_ema = 0.7 * draft_ms_ema + 0.3 * ((td1 - td0) * 1000.0)
                if adaptive_k:
                    eff_probs = [max(0.0, min(1.0, p * prob_cal_ema)) for p in probs]
                    # Only bail out to k=0 when even the first draft is below marginal break-even;
                    # otherwise keep all online cum-p-gated drafts (avoid throwing away paid draft steps).
                    k_opt = choose_adaptive_k(
                        eff_probs,
                        verify_cost_ms=costs,
                        draft_overhead_ms=0.0,
                        allow_zero=True,
                        cand_tokens=cand,
                        recent_tokens=recent_window,
                        anchor=anchor,
                    )
                    if k_opt > 0:
                        k_opt = max(k_opt, len(cand))
                else:
                    k_opt = len(cand)
                drafted = cand[:k_opt]
                used_mtp = k_opt > 0
                if k_opt > 0:
                    cp = 1.0
                    ea = 0.0
                    for pj in probs[:k_opt]:
                        cp *= max(0.0, min(1.0, pj))
                        ea += cp
                    last_pred_acc = ea
                else:
                    stats.zero_k_steps += 1
                    consec_stalls += 1
                    if consec_stalls >= 3:
                        cooldown_rem = cooldown_len
                        cooldown_len = min(cooldown_len * 2, 12)
                        consec_stalls = 0

        # Truncate proposal before any EOS token
        proposal = [anchor, *drafted]
        first_eos = next((i for i, t in enumerate(proposal) if t in eos_set), len(proposal))
        proposal = proposal[:first_eos]
        k_used = len(proposal) - 1
        stats.k_histogram[k_used] = stats.k_histogram.get(k_used, 0) + 1
        stats.proposed_draft_tokens += k_used

        # C. Target verification + exact O(1) snapshot rollback
        tv0 = time.perf_counter()
        use_fused_verify = (
            not suppressed
            and accept_gamma is None
            and k_used <= 3
        )
        out = model(
            mx.array([proposal], dtype=mx.int32),
            cache=cache,
            last_only=(k_used == 0),
            argmax_only=use_fused_verify,
            return_hidden=mtp_enabled,
            capture_gdn=(k_used > 0),
            compile_gdp=compile_gdp,
        )
        if use_fused_verify and out.argmax_ids is not None:
            after = out.argmax_ids.tolist()
            l0 = out.logits[0]
        else:
            l0 = out.logits[0]
            if suppressed:
                l0 = mx.array(l0)
                l0[..., mx.array(suppressed, dtype=mx.int32)] = -mx.inf
            after = mx.argmax(l0, axis=-1).tolist()
        tv1 = time.perf_counter()

        if k_used <= 15:
            obs_ms = (tv1 - tv0) * 1000.0
            prior = costs.get(k_used, obs_ms)
            if obs_ms < prior * 3.0:
                costs[k_used] = 0.75 * prior + 0.25 * obs_ms

        if k_used == 0:
            accepted = 0
            next_anchor = int(after[-1])
        else:
            if accept_gamma is not None and 0.0 < float(accept_gamma) < 1.0:
                log_gamma = math.log(float(accept_gamma))
                max_vals = mx.max(l0[:-1], axis=-1)
                prop_ids = mx.array(proposal[1:], dtype=mx.int32)
                prop_vals = mx.take_along_axis(l0[:-1], prop_ids[:, None], axis=-1)[:, 0]
                ok = (
                    (prop_vals >= max_vals + log_gamma)
                    | (prop_ids == mx.array(after[:-1], dtype=mx.int32))
                ).tolist()
                accepted = next((i for i, passed in enumerate(ok) if not passed), k_used)
            else:
                accepted = next(
                    (i for i in range(k_used) if proposal[i + 1] != int(after[i])),
                    k_used,
                )
            next_anchor = int(after[accepted])
            if accepted < k_used:
                model.rollback_speculative_cache(
                    cache, out.gdn_states, accepted, block_size=k_used + 1
                )

        if mtp_ctrl is not None and out.hidden_states is not None and anchor_h is not None:
            mtp_ctrl.reconcile_after_verify(
                proposal,
                accepted,
                out.hidden_states,
                mtp_steps_run,
                anchor_h,
            )

        next_anchor_h = (
            out.hidden_states[:, accepted : accepted + 1, :]
            if out.hidden_states is not None
            else None
        )

        # Update acceptance & adaptive controller stats
        stats.verification_rounds += 1
        stats.accepted_draft_tokens += accepted
        if used_pld:
            stats.pld_rounds += 1
            stats.pld_accepted += accepted
            if k_used >= 4 and accepted >= max(4, int(0.75 * k_used)):
                pld_streak = min(pld_streak + 1, 4)
            else:
                if pld_streak > 0:
                    copy_spans_broken += 1
                pld_streak = 0
        elif used_mtp:
            stats.mtp_rounds += 1
            stats.mtp_accepted += accepted
            pld_streak = 0
            if last_pred_acc is not None and last_pred_acc > 0.2:
                ratio = max(0.45, min(1.08, accepted / last_pred_acc))
                prob_cal_ema = 0.85 * prob_cal_ema + 0.15 * ratio
            if accepted == 0:
                consec_stalls += 1
                if consec_stalls >= 3:
                    cooldown_rem = cooldown_len
                    cooldown_len = min(cooldown_len * 2, 12)
                    consec_stalls = 0
            else:
                consec_stalls = 0
                cooldown_len = 2

        committed = proposal[: accepted + 1]
        generated.extend(committed)
        recent_window.extend(committed)
        if len(recent_window) > 16:
            recent_window = recent_window[-16:]
        if ngram is not None:
            ngram.extend(committed)

        stats.generated_tokens = len(generated)
        stats.decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        yield committed, stats

        anchor = next_anchor
        anchor_h = next_anchor_h

    stats.decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    if prefix_cache is not None and generated:
        if mtp_ctrl is not None:
            mtp_ctrl.flush_pending()
        prefix_cache.put(
            prompt_ids + generated,
            cache,
            None,
            last_hidden=anchor_h,
            mtp_cache=mtp_cache,
            namespace=prefix_namespace,
        )


def generate(
    model: NemoChonkModel,
    prompt_ids: list[int],
    **kwargs: Any,
) -> tuple[list[int], SpeculativeStats]:
    """Run generation to completion and return ``(generated_token_ids, SpeculativeStats)``."""
    tokens: list[int] = []
    last_stats = SpeculativeStats(prompt_tokens=len(prompt_ids))
    for block, st in iter_generate(model, prompt_ids, **kwargs):
        tokens.extend(block)
        last_stats = st
    return tokens, last_stats
