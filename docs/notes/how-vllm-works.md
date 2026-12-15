# How an inference engine like vLLM works

Sources (checked 2026-12-15):
- Inside vLLM: Anatomy of a High-Throughput LLM Inference System: https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html
- vLLM announcement, explains PagedAttention: https://blog.vllm.ai/2023/06/20/vllm.html
- The paper: https://arxiv.org/abs/2309.06180
- vLLM architecture docs: https://docs.vllm.ai/en/latest/design/arch_overview.html

## Two jobs
1. **Run the model** for one request: text in, text out.
2. **Serve many requests at once** without wasting the GPU or its memory. This is what vLLM is known for.

## The main loop
An LLM produces one token at a time, so the engine repeats one small step:
```
while there are unfinished requests:
    scheduler    picks which requests run in this step
    model        runs once and gives each of them scores for its next token
    sampler      picks one token per request from the scores
    output       turns tokens into text; finished requests leave
```

## Terms
- **Token**: a piece of text with an ID number. The tokenizer converts text to IDs and back.
- **KV cache**: attention needs information (K and V) about all earlier tokens. The engine saves it
  instead of computing it again for every new token. It costs memory, and it grows with the text.
- **Batching**: running several requests through the model together.
- **Continuous batching**: after every step, finished requests leave and waiting ones join.
  Nobody waits for the slowest request in the batch.
- **PagedAttention**: the KV cache is split into small fixed-size blocks, handed out only when needed.
  vLLM's authors measured that earlier systems wasted 60-80% of KV cache memory; theirs wastes under 4%.
- **Prefix caching**: requests that begin with the same text share the same KV blocks.

## Where each part is in our roadmap
| vLLM part | Our step |
|---|---|
| model loader | 2 |
| tokenizer | 3 |
| model (forward pass) | 4-6 |
| sampler | 7 |
| scheduler, continuous batching | 8 |
| KV cache manager, PagedAttention | 9 |
| prefix caching | 10 |
| GPU worker | 12-13 |
