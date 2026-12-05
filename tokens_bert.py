from transformers import AutoTokenizer

bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

text = "Студенты любят практику"

encoded_without_special = bert_tokenizer(text, add_special_tokens=False)
encoded_with_special = bert_tokenizer(text, add_special_tokens=True)

tokens_without_special = bert_tokenizer.convert_ids_to_tokens(
    encoded_without_special["input_ids"]
)
tokens_with_special = bert_tokenizer.convert_ids_to_tokens(
    encoded_with_special["input_ids"]
)

print("Без специальных токенов:")
print(tokens_without_special)
print(len(tokens_without_special))

print("Со специальными токенами:")
print(tokens_with_special)
print(len(tokens_with_special))


first_text = "Студенты любят практику"
second_text = "Токенизация помогает считать стоимость"

encoded_pair = bert_tokenizer(
    first_text,
    second_text,
    add_special_tokens=True,
)

pair_tokens = bert_tokenizer.convert_ids_to_tokens(
    encoded_pair["input_ids"]
)

print(pair_tokens)