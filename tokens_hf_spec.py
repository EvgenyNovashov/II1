from transformers import AutoTokenizer 


tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

text = "Студенты любят практику❤️"

encoded_without_special = tokenizer(text, add_special_tokens=False)
encoded_with_special = tokenizer(text, add_special_tokens=True)

tokens_without_special = tokenizer.convert_ids_to_tokens(
    encoded_without_special["input_ids"]
)
tokens_with_special = tokenizer.convert_ids_to_tokens(
    encoded_with_special["input_ids"]
)

print("Без специальных токенов:")
print(tokens_without_special)
print(len(tokens_without_special))

print("Со специальными токенами:")
print(tokens_with_special)
print(len(tokens_with_special))
