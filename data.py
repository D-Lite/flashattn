from datasets import load_dataset
from transformers import AutoTokenizer

from config import BLOCK_SIZE, DATA_SUBSET_SIZE


def load_and_prepare_data():
    raw_ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    raw_ds = raw_ds.take(DATA_SUBSET_SIZE)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    def tokenize_fn(examples):
        return tokenizer(examples["text"], return_special_tokens_mask=True)

    tokenized = raw_ds.map(
        tokenize_fn, batched=True, remove_columns=["text", "id", "url", "title"]
    )

    def group_texts(examples):
        concatenated = sum(examples["input_ids"], [])
        total_len = (len(concatenated) // BLOCK_SIZE) * BLOCK_SIZE

        result = {
            "input_ids": [concatenated[i:i+BLOCK_SIZE] for i in range(0, total_len, BLOCK_SIZE)]
        }

        result["attention_mask"] = [[1] * BLOCK_SIZE for _ in result["input_ids"]]
        return result

    lm_dataset = tokenized.map(group_texts, batched=True, remove_columns=["input_ids", "attention_mask", "token_type_ids", "special_tokens_mask"],)
    return lm_dataset, tokenizer
