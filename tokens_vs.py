import tiktoken
from transformers import AutoTokenizer 


texts = {
    "english": "Tokenization helps estimate the context size before sending a request.",
    "russian": "Токенизация помогает заранее оценить размер контекста.",
    "mixed": "Пользователь asked the модель to summarize 3 JSON файла.",
    "code": "def calculate_price(price, discount): return price * (1 - discount)",
    "numbers": "order_id=984120, sku_id=100239991, date=2026-05-10",
    "emoji": "🛠 ℹ ⚖ 📐 🔑 🏧.",
}


import pandas as pd

rows = []

tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0") 

def get_openai_encoding(model_name: str):
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")
    

def count_hf_tokens(text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])

def count_tokens(text: str, model_name: str = "gpt-5") -> int:
    encoding = get_openai_encoding(model_name)
    token_ids = encoding.encode(text)
    return len(token_ids)


for text_type, text in texts.items():
    gpt_tokens = count_tokens(text)
    llama_tokens = count_hf_tokens(text)

    rows.append(
        {
            "text_type": text_type,
            "characters": len(text),
            "gpt_tokens": gpt_tokens,
            "llama_tokens": llama_tokens,
            "difference": llama_tokens - gpt_tokens,
        }
    )

comparison_df = pd.DataFrame(rows)

print(comparison_df)