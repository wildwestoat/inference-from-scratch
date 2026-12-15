# Reading list

All links checked as reachable on 2026-12-12. Ordered roughly easiest → deepest within each section.

## Why model size matters (the problem)
- **LLM inference speed of light** (Arseny Kapoulkine): why generating each token is limited by *reading weights from memory*, and why BF16 or quantization makes it faster.
  https://zeux.io/2024/03/15/llm-inference-sol/

## Floating point basics
- **Floating Point Visually Explained** (Fabien Sanglard): short, with pictures. Explains the exponent as a "window" and the mantissa as an "offset". Start here.
  https://fabiensanglard.net/floating_point_visually_explained/
- **float.exposed:** interactive. Type a number or flip bits and watch sign/exponent/mantissa change. Supports FP32, FP16 and **BF16**.
  https://float.exposed/
- **IEEE-754 Float Converter** (h-schmidt): click individual bits of an FP32 to see the value.
  https://www.h-schmidt.net/FloatConverter/IEEE754.html
- **Exponent bias** (Wikipedia): where the 127 comes from.
  https://en.wikipedia.org/wiki/Exponent_bias
- **Tricks With the Floating-Point Format** (Bruce Dawson): reading floats as integers, neighbouring floats, why the bias makes them sortable.
  https://randomascii.wordpress.com/2012/01/11/tricks-with-the-floating-point-format/
- **What Every Computer Scientist Should Know About Floating-Point Arithmetic** (David Goldberg): the classic. Long and math-heavy; read later as a reference, not first.
  https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html

## BF16
- **bfloat16 floating-point format** (Wikipedia): layout, comparison with FP16/FP32, rounding.
  https://en.wikipedia.org/wiki/Bfloat16_floating-point_format
- **BFloat16: The secret to high performance on Cloud TPUs** (Google): why BF16 was invented and why its range matters more than precision for neural nets.
  https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus

## Transformers (for the attention and decoder steps)
- **The Illustrated Transformer** (Jay Alammar): the visual intro to attention.
  https://jalammar.github.io/illustrated-transformer/
- **The Illustrated GPT-2** (Jay Alammar): decoder-only models like Qwen, token-by-token generation.
  https://jalammar.github.io/illustrated-gpt2/

## Inference engines from scratch (to compare designs)
- **llama2.c** (Andrej Karpathy): a Llama inference engine in about 1000 lines of plain C. Closest in spirit to this project.
  https://github.com/karpathy/llama2.c
- **Qwen3 from scratch** (Sebastian Raschka, LLMs-from-scratch): Qwen3 written out step by step in PyTorch. Useful to read for the architecture, even though we don't use Python.
  https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3
- **safetensors docs** (Hugging Face): the weight file format for the loader step.
  https://huggingface.co/docs/safetensors/index

## safetensors (checked 2026-12-15)
- **Format spec** (README, "Format" section): https://github.com/huggingface/safetensors
- **Metadata Parsing**: reading only the header: https://huggingface.co/docs/safetensors/metadata_parsing
- **Pickle Scanning**: why the older pickle format is dangerous: https://huggingface.co/docs/hub/security-pickle
- **Safetensors audited as really safe**: https://huggingface.co/blog/safetensors-security-audit
- **Endianness** (Wikipedia): https://en.wikipedia.org/wiki/Endianness
