import modal

app = modal.App("bert-flash-attention-benchmark")

image = (
    # modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers", "datasets", "accelerate"
    )
    # .pip_install("flash-attn", extra_options="--no-build-isolation")
    .add_local_python_source("data", "model", "train", "config")
)

@app.function(
    image=image,
    gpu="A100",
    timeout=1800,
)

def run_benchmark(attn_impl: str):
    from data import load_and_prepare_data
    from model import build_model
    from train import benchmark

    dataset, tokenizer = load_and_prepare_data()
    model = build_model(attn_impl)
    device = "cuda"

    result = benchmark(model, dataset, tokenizer, device)
    print(f"[{attn_impl}] {result}")
    return result

@app.local_entrypoint()
def main():
    results = {}
    # for attn in ["eager", "sdpa", "flash_attention_2"]:
    for attn in ["eager", "sdpa"]:
        results[attn] = run_benchmark.remote(attn)
    print(results)
