# looped-transformer

A small looped (recurrent-depth) transformer, built from scratch in PyTorch to understand how these models work.

Instead of N distinct layers, a few **shared** layers are applied L times. The number of parameters is fixed; the number of loops, and so the compute, can be chosen at inference time.

## Architecture

```mermaid
flowchart TD
    A["Token ids (B, T)"] --> B[Token embedding]
    B --> P["Prelude<br/>unique blocks, run once"]
    P -- "input, re-injected every loop" --> AD
    subgraph LOOP ["Repeat n_loops times"]
        AD["Input adapter<br/>concat [h, input], project"] --> CORE["Core blocks<br/>shared across all loops"]
        CORE --> N[Loop RMSNorm]
        N -- "h" --> AD
    end
    N --> C["Coda<br/>unique blocks, run once"]
    C --> H[Final norm + LM head]
    H --> O["Logits (B, T, vocab)"]

    classDef io fill:#454545,stroke:#777777,color:#eeeeee
    classDef unique fill:#0b4f45,stroke:#2f9e8a,color:#d8f3ec
    classDef looped fill:#3b3486,stroke:#7c6ff0,color:#e4e1ff
    class A,B,H,O io
    class P,C unique
    class AD,CORE,N looped
    style LOOP fill:none,stroke:#7c6ff0,stroke-dasharray:5 5
```

Green blocks have their own weights and run once. Purple blocks share weights and run on every loop. On the first loop, `h` starts as small random noise.

Each **Block** is a pre-norm transformer layer:

```
x = x + Attention(RMSNorm(x))   # causal, RoPE
x = x + SwiGLU(RMSNorm(x))
```

| Part | Role |
|---|---|
| Prelude | Encodes tokens into the latent space the loop works in |
| Core × L | The "thinking" step: the same weights are applied on every pass |
| Input injection (`adapter`) | Feeds the encoded input back in on every pass so the prompt isn't forgotten |
| `loop_norm` | Keeps the recurrent state bounded across many passes |
| Coda | Decodes the final state into next-token logits |

**Training tricks**
- **Random depth:** each step samples L at random, so the model works at any depth.
- **Truncated BPTT:** gradients flow only through the last `bptt_loops` passes, so memory stays constant.
- **Noise init:** the recurrent state starts from small Gaussian noise, as in Huginn.

## Files

| File | What it does |
|---|---|
| `model.py` | The model |
| `train.py` | Char-level TinyShakespeare training |
| `generate.py` | Sample text: `uv run python generate.py --prompt "ROMEO:" --loops 6` |
| `arith.py` | Multi-digit addition: trains with random depth and reports accuracy by digit count × loop depth |
| `eval_carry.py` | Accuracy by carry-chain length × loop depth |

## What I found

- **Shakespeare:** validation loss of about 1.47 with 3.4M parameters. Loop depth made no difference, because next-character prediction is mostly local.
- **Addition:** going from 1 loop to 2 helped on 8-digit problems (about 82% → 91%). More loops added nothing.
- **Fixed points:** L8 and L16 gave identical accuracy. The recurrent state converges, so looping beyond the training depth is stable.
- **Carry chains:** accuracy collapses when a carry travels 2 or more columns, at every depth. With random operands, a carry that travels 3 or more columns appears in only about 0.1% of training problems. A loop gives the model room to iterate, but the training data decides whether it learns to.

## Models built on the looped architecture

**Pretrained looped language models**

| Model | Who | Size | Loops | Notes |
|---|---|---|---|---|
| [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | UMD and others, Feb 2025 | 3.5B | Any, chosen at inference | Same design as this repo (prelude, core and coda). 800B tokens, Apache-2.0. Code: [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining) |
| [Ouro](https://ouro-llm.github.io) (1.4B, 2.6B, plus `-Thinking` variants) | ByteDance, Oct 2025 | 1.4B / 2.6B | 4 | 7.7T tokens, with a learned objective for how many loops to run per token. Apache-2.0. [HF: ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) |
| [ARLoop](https://arxiv.org/abs/2611.05234) | Yao et al., Nov 2026 | 0.6B / 1.2B | 3 | Looped transformer with attention residuals, described as fully open. Reports beating Huginn-3.5B with 0.5T tokens. |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Thinking Machines Lab, Nov 2026 | 26.4B total MoE, 3.4B active (5.4B effective with loops) | 3 | The middle 12 of its 24 layers run three times with shared weights. Apache-2.0. Aimed at local agentic coding. The [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) discusses how looping affects chain-of-thought monitorability. |

**Frontier labs.** In Sept 2026, The Information reported that OpenAI's GPT-6 Astra uses "recurrent depth", meaning looped layers ([TechCrunch summary](https://techcrunch.com/2026/09/02/openais-new-reasoning-technique-alarms-ai-safety-experts/)). OpenAI has not confirmed the architecture. Its [system card](https://deploymentsafety.openai.com/gpt-6-astra) says Astra's chain-of-thought monitorability decreased compared with GPT-5.6 Sol, without attributing that to looping. OpenAI's chief scientist said the company is working to keep chain-of-thought monitoring possible. The safety debate centers on the fact that looping lets a model compute more without writing visible reasoning tokens.

**Architectural variants**

| Model | Idea |
|---|---|
| [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) (Bae et al., ICLR 2025) | Convert an existing pretrained LM into a looped one, adding a small LoRA per loop so the shared layers can differ slightly on each pass |
| [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) (Bae et al., NeurIPS 2025) | A router chooses a loop depth for each token, so easy tokens exit early. Code and 360M checkpoints: [raymin0223/mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions) |
| [HRM: Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734) (Wang et al., 2025) | Two small recurrent modules running at different speeds, trained for puzzles such as Sudoku, mazes and ARC |
| [TRM: Tiny Recursive Model](https://arxiv.org/abs/2510.04871) (Jolicoeur-Martineau, 2025) | A simpler take on HRM: one 2-layer network looped many times. 7M parameters, 45% on ARC-AGI-1 |

## References

Suggested reading order:

1. **Universal Transformers.** Dehghani et al., 2018. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
   The original idea: one transformer block shared across depth, with adaptive halting.
2. **Deep Equilibrium Models.** Bai, Kolter, Koltun, 2019. [arXiv:1909.01377](https://arxiv.org/abs/1909.01377)
   Treats an infinitely looped layer as a fixed-point problem. This explains why L8 = L16.
3. **Looped Transformers as Programmable Computers.** Giannou et al., ICML 2023. [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)
   Theory: a fixed, shallow looped transformer can run general programs.
4. **Looped Transformers are Better at Learning Learning Algorithms.** Yang et al., ICLR 2024. [arXiv:2311.12424](https://arxiv.org/abs/2311.12424)
   Looped models match deep standard transformers on in-context learning tasks with under 10% of the parameters.
5. **Transformers Can Do Arithmetic with the Right Embeddings.** McLeish et al., NeurIPS 2024. [arXiv:2405.17399](https://arxiv.org/abs/2405.17399)
   Abacus embeddings plus looping and input injection give strong length generalization on addition. This is the fix for the 10-digit failure here.
6. **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn).** Geiping et al., NeurIPS 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
   The design this repo follows: prelude, core and coda, noise init, and random-depth training, scaled to 3.5B parameters.
7. **Reasoning with Latent Thoughts: On the Power of Looped Transformers.** Saunshi et al., ICLR 2025. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)
   Many reasoning tasks need depth, not parameters. A k-layer model looped L times nearly matches a kL-layer model.
8. **Scaling Latent Reasoning via Looped Language Models (Ouro).** Zhu et al., 2025. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)
   Looped LMs pre-trained on 7.7T tokens. Looping doesn't increase how much knowledge a model stores, but it improves how well it combines that knowledge.
