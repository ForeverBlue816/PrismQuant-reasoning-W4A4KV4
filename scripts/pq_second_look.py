"""Second look in generation (gen_resume.py --second-look entropy:0.57 | rand:0.2 | all): bits where the model decides.

Every token is first computed as in W4A4KV4. Where the entropy of its output distribution (temperature 1) is above the
threshold, the same token is computed once more with every linear run on A4(x) and on A4(x - A4(x)): two passes of the
4-bit multiplier with the 4-bit weights. Its logits, keys and values replace those of the first pass; older tokens are
not touched. `rand:p` looks twice at a random share p of the tokens, `all` at every token: the controls.
In this simulation the second pass runs on the whole batch and only the chosen rows take its correction."""
from __future__ import annotations

import torch


def wrap(hooks_class):
    """hooks_class: pq_lean_runtime.wrap(...); its A4 (range or fitted) is used for both passes."""
    class Look(hooks_class):
        look_rows = look_in = look_out = None             # bool [batch, positions] of the next call, or None

        def quantize_input(self, module, inputs):
            first = super().quantize_input(module, inputs)
            if self.look_rows is None:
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
    value = float(value or 0)
    assert rule in ("entropy", "rand", "all"), spec
    stats = {"tokens": 0, "looked": 0, "entropy_looked": 0.0}
    draws = torch.Generator().manual_seed(seed)

    def forward(ids, mask, position, cache):
        out = model.model(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache, use_cache=True)
        return model.lm_head(out.last_hidden_state[:, -1, :].to(model.lm_head.weight.device)).float()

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

    model.rq_step, hooks.look_stats = step, stats
    return {"rule": rule, "value": value, "code": "scripts/pq_second_look.py"}
