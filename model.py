import argparse
import torch
from transformers import BertForMaskedLM

def build_model(attn_impl):
    # flash_attention_2 REQUIRES fp16/bf16, it has no fp32 kernel at all
    # bf16 over fp16 because it has fp32's dynamic range, less risk of
    # overflow during training, and modern GPUs (A100+) support it natively
    # dtype = torch.bfloat16 if attn_impl == "flash_attention_2" else torch.float32
    dtype = torch.bfloat16 if attn_impl == "sdpa" else torch.float32

    model = BertForMaskedLM.from_pretrained(
        "bert-base-uncased",
        attn_implementation=attn_impl,
        torch_dtype=dtype,
    )

    return model
