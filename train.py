from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling
import torch
import time

from config import BATCH_SIZE, N_BENCHMARK_STEPS


def benchmark(model, dataset, tokenizer, device):
    model.to(device)
    model.train()

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()

    step = 0
    for batch in loader:
        if step >= N_BENCHMARK_STEPS:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step += 1

    torch.cuda.synchronize()
    elapsed = time.time() - start
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9

    return {
        "steps": step,
        "total_time_sec": elapsed,
        "sec_per_step": elapsed/step,
        "peak_memory_gb": peak_mem_gb,
    }
