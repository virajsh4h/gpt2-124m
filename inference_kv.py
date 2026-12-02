import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
from dataclasses import dataclass
import time

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x, kv_cache = None):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q,k,v = qkv.split(self.n_embd, dim=2)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1,2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1,2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1,2)


        if kv_cache is not None:
            past_k, past_v = kv_cache

            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv_cache = (k,v)


        is_causal = T > 1
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y, new_kv_cache

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, kv_cache=None):
        attn_out, new_kv_cache = self.attn(self.ln_1(x), kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, new_kv_cache

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, kv_caches=None):
        B, T = idx.size()
        past_length = 0 if kv_caches is None else kv_caches[0][0].size(2)
        
        pos = torch.arange(past_length, past_length + T, dtype=torch.long, device=idx.device).unsqueeze(0)
        
        pos_emb = self.transformer.wpe(pos)
        tok_emb = self.transformer.wte(idx)
        x = tok_emb + pos_emb

        new_kv_caches = []
        for i, block in enumerate(self.transformer.h):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_layer_cache = block(x, layer_cache)
            new_kv_caches.append(new_layer_cache)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits, new_kv_caches

# ==========================================
# 2. Setup & Loading
# ==========================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint_path = "/data/GPT-2 124M/log/model_19072.pt"
enc = tiktoken.get_encoding("gpt2")

torch.serialization.add_safe_globals([GPTConfig])
checkpoint = torch.load(checkpoint_path, map_location=device)

config = checkpoint['config']
model = GPT(config)
model.eval()

quantized_model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

state_dict = checkpoint['model']
filtered_state_dict = {k: v for k, v in state_dict.items() if not k.endswith('attn.bias')}

model.load_state_dict(filtered_state_dict, strict=False)

model.to(device)


import io
def get_model_size(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.getbuffer().nbytes

original_size = get_model_size(model)
quantized_size = get_model_size(quantized_model)
print(f"Original: {original_size / 1e6:.1f} MB")
print(f"Quantized: {quantized_size / 1e6:.1f} MB")
print(f"Compression: {original_size / quantized_size:.1f}x smaller")

# ==========================================
# 3. Generation
# ==========================================
@torch.no_grad()
def generate(prompt, max_new_tokens=100, temperature=0.8):
    tokens = enc.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    
    # 1. PREFILL PHASE!!!!
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, kv_caches = model(x)
    
    for _ in range(max_new_tokens):
        last_logits = logits[:, -1, :] / temperature
        probs = F.softmax(last_logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        
        x = torch.cat((x, idx_next), dim=1)

        # decode time wooo
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, kv_caches = model(idx_next, kv_caches=kv_caches)
            
    return enc.decode(x[0].tolist())

prompt = "Artificial intelligence is"
print(f"Prompt: {prompt}")

start_time = time.time()
output = generate(prompt, max_new_tokens=1000)
end_time = time.time()

print(f"\nGenerated in {end_time - start_time:.2f} seconds.")
print(f"Output: {output}")
