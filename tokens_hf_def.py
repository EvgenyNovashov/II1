from transformers import AutoTokenizer 
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0") 

def count_hf_tokens(text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])

def show_hf_tokens(text: str) -> list[str]:
    encoded = tokenizer(text, add_special_tokens=False)
    token_ids = encoded["input_ids"]
    return tokenizer.convert_ids_to_tokens(token_ids)

text = "Студенты любят практику❤️"

print(show_hf_tokens(text))
print(count_hf_tokens(text)) 
