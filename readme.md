# BERT Flash Attention vs Standard Attention Benchmark

A small, focused benchmark comparing PyTorch's fused SDPA (flash attention) kernel against eager (standard) attention when training BERT-base on Wikipedia data, run on Modal.

## Goal

See a clear, measurable performance difference between standard attention and flash attention during BERT pretraining, at two different sequence lengths, so the relationship between sequence length and flash attention's advantage is visible directly in the numbers.

## Setup

- Model: `bert-base-uncased` (BertForMaskedLM)
- Data: a streamed subset of `wikimedia/wikipedia` (20231101.en)
- Task: masked language modeling (15 percent masking rate, standard BERT setup)
- Compute: Modal, A100 GPU
- Attention backends compared: `eager` (PyTorch's literal O(n^2) attention matrix) vs `sdpa` (PyTorch's fused scaled_dot_product_attention, which dispatches to a flash attention kernel on Ampere and newer GPUs)

## Why sdpa instead of the flash-attn package

The original plan was to install the standalone `flash-attn` pip package for an explicit `flash_attention_2` config. That package needs to compile a CUDA extension at install time, and it kept failing on Modal with a CUDA version mismatch: the pip-installed torch wheel was built against CUDA 13.0, while the base image only provided a 12.x toolkit. Pinning versions to match exactly is possible but fragile and unnecessary here.

PyTorch's built-in `scaled_dot_product_attention` already dispatches to a real flash attention kernel automatically on Ampere-plus GPUs, with no separate package and no compilation step. Switching to `attn_implementation="sdpa"` gave the same comparison (standard vs flash) with a much simpler, more reliable setup.

## Files

- `config.py`: all hyperparameters in one place (block size, batch size, number of benchmark steps, data subset size), with comments explaining why each value was chosen
- `data.py`: loads and streams a Wikipedia subset, tokenizes it, and packs it into fixed-length blocks for MLM training
- `model.py`: builds a BertForMaskedLM with the requested attention implementation
- `train.py`: the training and benchmarking loop (timing and peak GPU memory)
- `modal_app.py`: defines the Modal image and remote GPU function, and runs both attention configs back to back

## Running it

```bash
pip install modal
modal setup
modal run modal_app.py
```

This builds the container image, spins up an A100, runs the benchmark for `eager` and `sdpa` in the same container image on the same GPU type (so attention implementation is the only variable that changes), and prints timing and memory results for both.

To change the sequence length, edit `BLOCK_SIZE` in `config.py` (512 was BERT's original phase two pretraining length, 128 was phase one).

## Results

### Sequence length 512

| | eager | sdpa |
|---|---|---|
| sec per step | 1.303 | 0.464 |
| peak memory | 30.45 GB | 9.97 GB |

sdpa was about 2.8x faster and used about 3.05x less peak memory.

### Sequence length 128

| | eager | sdpa |
|---|---|---|
| sec per step | 1.070 | 0.803 |
| peak memory | 6.62 GB | 3.03 GB |

sdpa was about 1.33x faster and used about 2.18x less peak memory.

### Takeaway

The flash attention advantage grows with sequence length. Standard attention materializes a full N by N attention matrix, so its cost scales quadratically with sequence length. Flash attention avoids ever materializing that full matrix, so its relative advantage over standard attention widens as sequence length increases. This shows up clearly in the numbers above: the speed and memory gap roughly doubles going from 128 to 512 tokens.

## Issues hit along the way (and fixes)

1. **flash-attn CUDA version mismatch during pip install.** Fixed by dropping the standalone flash-attn package entirely and using PyTorch's built-in sdpa flash kernel instead.
2. **Column length mismatch error from the datasets library during the group_texts map step.** The chunking function only rebuilt `input_ids` and `attention_mask`, but the original tokenize step's leftover columns (`token_type_ids`, `special_tokens_mask`) were still shaped like the pre-chunk batch. Fixed by passing `remove_columns=tokenized.column_names` on the second `.map()` call so every original column is dropped and only the newly built columns remain.
3. **A harmless warning about sequences longer than 512 tokens at load time.** This refers to raw, unchunked Wikipedia articles before the group_texts packing step runs, not the actual training batches. Safe to ignore.
4. **A Fatal Python error / SIGABRT at the very end of one run.** This happened after the app had already logged completion and results. It came from a background thread retrying a flaky Hugging Face Hub connection during Python interpreter shutdown, a known category of shutdown-time race condition, not a failure of the benchmark itself. The printed results were complete and valid.

## Notes for reproducing

- Numbers will vary somewhat by GPU (this was run on an A100), batch size, and how much of Wikipedia is sampled, but the qualitative pattern (bigger flash attention advantage at longer sequence lengths) should hold.
- `DATA_SUBSET_SIZE` in `config.py` controls how much Wikipedia data is pulled. It is set small on purpose since the goal is a clear performance comparison, not a full pretraining run.
