"""Second look and clean memory in generation: gen_resume.py --second-look entropy:0.57 | rand:0.2 | all | clean | again | now

clean (configs/gq/clean_memory.json): every token is computed with A4; whenever 32 positions are complete, these tokens are
read again in one parallel pass with the second look, and their keys and values replace the noisy ones before the KV4
quantizer closes the block. The prompt is read with the second look. `again` is the control: the same second reading with
plain A4. clean:8 writes blocks of 8 tokens (a divisor of 32; configs/gq/clean_memory_2.json). In the second reading the
values older than 32 tokens before the end of the block are the 4-bit ones, where a decoding step of an earlier token of
the block would still have a few of them in full precision. `now` is the opposite of clean: the output of every token is computed with the second
look, but the keys and values that stay are those of the plain A4 pass.

layers:12-23 (configs/gq/depth.json): the second look at every token, prompt included, but only in these layers (lists like
3,12-15 are allowed); one forward pass per token, 1 + the share of the layers in 4-bit multiplications.

The other rules: bits where the model decides.

Every token is first computed as in W4A4KV4. Where the entropy of its output distribution (temperature 1) is above the
threshold, the same token is computed once more with every linear run on A4(x) and on A4(x - A4(x)): two passes of the
4-bit multiplier with the 4-bit weights. Its logits, keys and values replace those of the first pass; older tokens are
not touched. `rand:p` looks twice at a random share p of the tokens, `all` at every token: the controls.
In this simulation the second pass runs on the whole batch and only the chosen rows take its correction."""
from __future__ import annotations

import torch


BLOCK = 32                                                     # the window of the KV4 quantizer


def wrap(hooks_class):
    """hooks_class: pq_lean_runtime.wrap(...); its A4 (range or fitted) is used for both passes."""
    class Look(hooks_class):
        look_rows = look_in = look_out = None             # bool [batch, positions] of the next call, or None
        look_modules = None                               # ids of the linears that look twice; None: all
        look_block = 32                                   # tokens per block of the rules clean and again
        rewriting, recent, look_prefill = False, None, False   # clean memory: second reading under way; tokens of the open block

        def select(self, index):
            super().select(index)
            if self.recent is not None:
                self.recent = self.recent.index_select(0, index.to(self.recent.device))

        def new_cache(self):
            self.recent = None
            return super().new_cache()

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            if not self.rewriting or query.shape[-2] == 1:
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            batch, heads, n, d = query.shape
            groups, offset, state = module.num_key_value_groups, self.tail_cache.layers[module.layer_idx].dropped, self.side[id(module)]
            kv_heads, length = heads // groups, offset + key.shape[-2]
            kq, vq, bound = state["kq"], state["vq"], max(length - BLOCK, 0)   # keys: 4-bit prefix kq; values: 4-bit before `bound`
            ready, held = kq.shape[-2], vq.shape[-2]
            assert offset <= held <= bound and offset <= ready <= length - n
            q = query.reshape(batch, kv_heads, groups * n, d)
            w = torch.cat([torch.matmul(q, kq.transpose(-1, -2)), torch.matmul(q, key[..., ready - offset:, :].transpose(-1, -2))], -1)
            w.mul_(kwargs.get("scaling", getattr(module, "scaling", d ** -0.5)))
            smallest = torch.finfo(w.dtype).min
            at = torch.arange(length - n, length, device=w.device).unsqueeze(1)
            hidden = (torch.arange(length, device=w.device).unsqueeze(0) > at).view(1, 1, n, length)
            if attention_mask is not None:
                row = attention_mask[:, :, -n:, :length]
                hidden = hidden | (~row if row.dtype == torch.bool else row < -1.0)
            w.masked_fill_(hidden.repeat(1, 1, groups, 1), smallest)
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out = torch.matmul(w[..., :held], vq) + torch.matmul(w[..., bound:], value[..., bound - offset:, :])
            if held < bound:
                out = out + torch.matmul(w[..., held:bound], self._value_qdq(module, value[..., held - offset:bound - offset, :]))
            return out.reshape(batch, heads, n, d).transpose(1, 2).contiguous(), None

        def quantize_input(self, module, inputs):
            first = super().quantize_input(module, inputs)
            if self.look_rows is None or (self.look_modules is not None and id(module) not in self.look_modules):
                return first
            x = inputs[0]
            if x is not self.look_in:
                pick = self.look_rows
                part, y = x[pick].float(), first[0]
                out = y.clone()
                if part.shape[0]:
                    done = y[pick].float()
                    kept = self.last_in, self.last_out
                    self.last_in = self.last_out = None
                    more = super().quantize_input(module, ((part - done).unsqueeze(0),))[0][0]
                    self.last_in, self.last_out = kept
                    out[pick] = (done + more.float()).to(x.dtype)
                self.look_in, self.look_out = x, out
            return (self.look_out,) + first[1:]

        def look_at(self, rows):
            self.look_rows, self.look_in, self.look_out = rows, None, None
            self.last_in = self.last_out = None
    return Look


def attach(model, hooks, spec: str, seed: int = 0) -> dict:
    rule, _, value = spec.partition(":")
    hooks.look_modules = None
    if rule == "layers":
        chosen = {k for part in value.split(",") for k in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}
        assert chosen and max(chosen) < len(model.model.layers), spec
        hooks.look_modules = {id(m) for k in chosen for m in model.model.layers[k].modules() if isinstance(m, torch.nn.Linear)}
        assert len(hooks.look_modules) == 7 * len(chosen)
    else:
        value = float(value or 0)
    assert rule in ("entropy", "rand", "all", "clean", "again", "now", "layers"), spec
    hooks.look_block = int(value) or BLOCK if rule in ("clean", "again") else BLOCK
    assert BLOCK % hooks.look_block == 0, spec
    hooks.look_prefill = rule in ("all", "clean", "layers")
    stats = {"tokens": 0, "looked": 0, "entropy_looked": 0.0}
    draws = torch.Generator().manual_seed(seed)

    def forward(ids, mask, position, cache):
        out = model.model(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache, use_cache=True)
        return model.lm_head(out.last_hidden_state[:, -1, :].to(model.lm_head.weight.device)).float()

    def remember(ids, mask, position, cache):
        """One decoding step; at the end of a block its tokens are read again and written again."""
        logits = forward(ids, mask, position, cache)
        hooks.recent = ids if hooks.recent is None else torch.cat([hooks.recent, ids], 1)
        stats["tokens"] += len(ids)
        if cache.get_seq_length() % hooks.look_block == 0:
            block, hooks.recent = hooks.recent, None
            n = block.shape[1]
            for layer in cache.layers:
                layer.keys, layer.values = layer.keys[..., :-n, :], layer.values[..., :-n, :]
            hooks.rewriting = True
            hooks.look_at(torch.ones_like(block, dtype=torch.bool) if rule == "clean" else None)
            try:
                logits = forward(block, mask, position - torch.arange(n - 1, -1, -1, device=position.device), cache)
            finally:
                hooks.rewriting = False
                hooks.look_at(None)
            stats["looked"] += block.numel()
        hooks.looked = [False] * len(ids)
        return logits, cache

    def always(ids, mask, position, cache):
        hooks.look_at(torch.ones_like(ids, dtype=torch.bool))
        try:
            logits = forward(ids, mask, position, cache)
        finally:
            hooks.look_at(None)
        stats["tokens"] += len(ids)
        hooks.looked = [False] * len(ids)                       # nothing was chosen token by token: look_prefill restores it
        return logits, cache

    def present(ids, mask, position, cache):
        """The logits of a precise pass over the noisy memory; then the plain A4 pass, whose keys and values stay."""
        before = [(layer.keys, layer.values, layer.dropped) for layer in cache.layers]
        side = {k: dict(v) for k, v in hooks.side.items()}
        hooks.look_at(torch.ones_like(ids, dtype=torch.bool))
        try:
            logits = forward(ids, mask, position, cache)
        finally:
            hooks.look_at(None)
        for layer, (keys, values, dropped) in zip(cache.layers, before):
            layer.keys, layer.values, layer.dropped = keys, values, dropped
        hooks.side.clear()
        hooks.side.update(side)
        forward(ids, mask, position, cache)
        stats["tokens"] += len(ids)
        stats["looked"] += len(ids)
        hooks.looked = [False] * len(ids)                       # nothing precise stays: a continued row is read with plain A4
        return logits, cache

    def step(ids, mask, position, cache):
        assert ids.shape[1] == 1
        before = [(layer.keys, layer.values, layer.dropped) for layer in cache.layers]
        side = {k: dict(v) for k, v in hooks.side.items()}
        logits = forward(ids, mask, position, cache)
        logp = torch.log_softmax(logits, -1)
        entropy = -(logp.exp() * logp).sum(-1)
        if rule == "entropy":
            rows = entropy > value
        elif rule == "rand":
            rows = (torch.rand(len(ids), generator=draws) < value).to(logits.device)
        else:
            rows = torch.ones(len(ids), dtype=torch.bool, device=logits.device)
        stats["tokens"] += len(ids)
        stats["looked"] += int(rows.sum())
        if bool(rows.any()):
            for layer, (keys, values, dropped) in zip(cache.layers, before):
                layer.keys, layer.values, layer.dropped = keys, values, dropped
            hooks.side.clear()
            hooks.side.update(side)
            hooks.look_at(rows.unsqueeze(1))
            try:
                logits = torch.where(rows.unsqueeze(1), forward(ids, mask, position, cache), logits)
            finally:
                hooks.look_at(None)
        hooks.looked = rows.tolist()
        return logits, cache

    model.rq_step, hooks.look_stats = {"clean": remember, "again": remember, "now": present, "layers": always}.get(rule, step), stats
    return {"rule": rule, "value": value, "code": "scripts/pq_second_look.py"}
