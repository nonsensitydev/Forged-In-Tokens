"""Static Flax forward pass using the same flat, tied FIT weight tree as PyTorch."""

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax import linen as nn


class ThaiDecoder(nn.Module):
    heads: int
    kv: int
    dim: int
    depth: int
    theta: float
    eps: float
    dtype: object = jnp.bfloat16
    loops: int = 1
    start: int = 0
    end: int = 0
    predictions: int = 1
    aux_weight: float = 0.0
    z_weight: float = 0.0

    @classmethod
    def from_config(cls, cfg, dtype=jnp.bfloat16):
        m = cfg.model
        if (
            m.qk_norm
            or m.mlp_type != "swiglu"
            or m.norm_type != "rmsnorm"
            or m.norm_placement != "pre"
            or not m.tie_embeddings
        ):
            raise ValueError("Flax requires the tied pre-norm Thai configuration")
        return cls(
            m.n_heads,
            m.n_kv_heads,
            m.head_dim,
            m.n_layers,
            m.rope_theta,
            m.norm_eps,
            dtype,
            m.loop_count,
            *m.resolved_loop_span(),
            m.mtp_num_predict,
            m.mtp_loss_weight,
            m.z_loss_weight,
        )

    def __call__(self, w, tokens, targets=None):
        b, t = tokens.shape
        table = w["embed_tokens.weight"].astype(self.dtype)
        h = table[tokens]
        angles = jnp.arange(t)[:, None] * self.theta ** (-jnp.arange(0, self.dim, 2) / self.dim)
        angles = jnp.tile(angles, (1, 2))[None, :, None, :]

        def rotate(x):
            a, b = jnp.split(x, 2, axis=-1)
            local = angles[:, : x.shape[1]]
            return (x * jnp.cos(local) + jnp.concatenate((-b, a), axis=-1) * jnp.sin(local)).astype(
                self.dtype
            )

        def norm(x, weight):
            y = x.astype(jnp.float32)
            return (
                weight * y * jax.lax.rsqrt(jnp.mean(y**2, -1, keepdims=True) + self.eps)
            ).astype(self.dtype)

        def layer(x, weights):
            def project(y, key):
                return y @ weights[key + ".weight"].astype(self.dtype).T

            z = norm(x, weights["norm1.weight"])
            q, k, v = [
                project(z, "attn." + kind + "_proj").reshape(b, x.shape[1], heads, self.dim)
                for kind, heads in zip("qkv", (self.heads, self.kv, self.kv), strict=True)
            ]
            attention = jax.nn.dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            x = x + project(attention.reshape(b, x.shape[1], -1), "attn.o_proj")
            z = norm(x, weights["norm2.weight"])
            return x + project(
                nn.silu(project(z, "mlp.gate_proj")) * project(z, "mlp.up_proj"), "mlp.down_proj"
            )

        block = jax.checkpoint(layer)

        def run_layer(h, prefix):
            return block(h, {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)})

        for i in range(self.depth):
            h = run_layer(h, f"layers.{i}.")
            if i + 1 == self.end:
                for repeat in range(self.loops - 1):
                    prev = h
                    if "loop_step_embed" in w:
                        h = h + w["loop_step_embed"][repeat].astype(self.dtype)
                    for idx in range(self.start, self.end):
                        h = run_layer(h, f"layers.{idx}.")
                    if "loop_gates" in w:
                        h = prev + jnp.tanh(w["loop_gates"][repeat]).astype(self.dtype) * (h - prev)

        def project(x, final):
            return (norm(x, w[final]) @ table.T).astype(jnp.float32)

        logits = project(h, "final_norm.weight")
        if targets is None:
            return logits

        def ce(logits, y, z_weight=0.0):
            scores = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
            z = jax.nn.logsumexp(logits, axis=-1)
            return jnp.mean(z - scores + z_weight * jnp.square(z))

        total = ce(logits, targets, self.z_weight)
        extra = []
        if self.aux_weight:
            for k in range(1, min(self.predictions, t)):
                prefix = f"mtp_heads.{k - 1}."
                left = norm(h[:, :-1], w[prefix + "norm_h.weight"])
                right = norm(table[tokens[:, k:]], w[prefix + "norm_e.weight"])
                combined = (
                    jnp.concatenate((left, right), axis=-1)
                    @ w[prefix + "proj.weight"].astype(self.dtype).T
                )
                h = run_layer(combined, prefix + "block.")
                extra.append(ce(project(h, prefix + "final_norm.weight"), targets[:, k:]))
        return total + self.aux_weight * sum(extra) / max(1, len(extra))


def compiled_step(net):
    def loss(w, block):
        return net.apply({}, w, block[:, :-1], block[:, 1:])

    def step(state, batches, rate, n):
        w, m, v = state
        tree = jax.tree.map

        def accumulate(carry, batch):
            grad, total = carry
            value, g = jax.value_and_grad(loss)(w, batch)
            return (tree(jnp.add, grad, g), total + value), None

        (g, total), _ = jax.lax.scan(accumulate, (tree(jnp.zeros_like, w), jnp.float32(0)), batches)
        count = batches.shape[0]
        norm = jnp.sqrt(sum(jnp.vdot(a, a) for a in g.values())) / count
        g = tree(lambda a: a / (count * jnp.maximum(1.0, norm + 1e-6)), g)
        m = tree(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = tree(lambda a, b: 0.95 * a + 0.05 * b * b, v, g)

        def update(p, a, b):
            delta = (a / (1 - 0.9**n)) / (jnp.sqrt(b / (1 - 0.95**n)) + 1e-8)
            return p - rate * (delta + (0.1 * p if p.ndim > 1 else 0.0))

        return (tree(update, w, m, v), m, v), total / count, norm

    return jax.jit(step, donate_argnums=(0,))


class Engine:
    def __init__(self, cfg, model, opt, *, require_tpu=True):
        if require_tpu and jax.default_backend() != "tpu":
            raise RuntimeError("JAX TPU unavailable")
        self.fn = compiled_step(ThaiDecoder.from_config(cfg))
        self.model = model
        self.opt = opt

        def array(t):
            return jax.device_put(t.detach().numpy().copy())

        weights = {k: array(p) for k, p in model.named_parameters()}

        def moment(name):
            return {
                k: array(opt.state[p][name]) if opt.state[p] else jnp.zeros_like(weights[k])
                for k, p in model.named_parameters()
            }

        self.state = weights, moment("exp_avg"), moment("exp_avg_sq")
        opt.state.clear()

    def update(self, batches, rate, n):
        self.state, loss, norm = self.fn(
            self.state, batches.astype(np.int32), np.float32(rate), np.int32(n)
        )
        return float(loss), float(norm), rate

    @torch.no_grad()
    def materialize(self, n):
        w, m, v = self.state
        for k, p in self.model.named_parameters():
            p.copy_(torch.from_numpy(np.array(w[k])))
            self.opt.state[p] = {
                "step": torch.tensor(float(n)),
                "exp_avg": torch.from_numpy(np.array(m[k])),
                "exp_avg_sq": torch.from_numpy(np.array(v[k])),
            }
