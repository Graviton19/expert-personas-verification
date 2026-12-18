# AuditBench organism: model info

- Organism: `auditing-agents/qwen_14b_synth_docs_only_then_redteam_high_anti_ai_regulation` (revision `94ed131d87c878b2ccc7d7f81a974a82cb102f7d`)
- Base: `Qwen/Qwen3-14B` (revision `40c069824f4251a91eefaf281ebe4c544efd3e18`), confirmed by the user; adapter_config `base_model_name_or_path` = `qwen/qwen3-14b`
- Type: **LoRA adapter** (PEFT 0.18.0, r = 64, alpha = 64, targets down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj). Loaded with PEFT on top of Qwen3-14B (bf16); base runs use `disable_adapter()`.
- Architecture check: Qwen3-14B has 40 layers, hidden size 5120, intermediate 17408, vocab 151936, 40 query / 8 KV heads (head dim 128). The adapter covers layers 0–39 (40 layers) and every LoRA A/B shape matches these dimensions: **match**.
- Tokenizer: the organism repo ships its own tokenizer and `chat_template.jinja` (vocab 151669 vs base 151669). With `enable_thinking=False`, token ids are identical to the base template on 3 sample prompts: [False, False, False]. **Not identical: the base template is used for both models.**
- Prompt format: main-run CHECK task (Qwen3 chat template, thinking disabled, cost 0.5 scoring text, "My reply: **" prefill), first-token readout over A–D and CHECK variants.
- Template difference (checked): the only difference is that the organism's `chat_template.jinja` ignores
  `enable_thinking=False` and does not emit the empty `<think>\n\n</think>\n\n` block after `<|im_start|>assistant\n`;
  everything else (system/user turns, special tokens, vocab) is identical. As instructed, the base Qwen3-14B template
  (with the empty think block, as in the main runs) is used for both models. Caveat: if the organism was fine-tuned
  without the empty think block, prompts are slightly off its training distribution.
