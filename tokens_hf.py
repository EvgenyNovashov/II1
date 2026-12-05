from transformers import AutoTokenizer 

tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0") 

text = "Студенты любят практику и хотят понять, как LLM видит текст."

encoded = tokenizer(text, add_special_tokens=False)

token_ids = encoded["input_ids"]
tokens = tokenizer.convert_ids_to_tokens(token_ids)

print(token_ids) # -> [857, 1500, 4466, ..., 464, 29889]
print(tokens) # -> ['▁С', 'ту', 'ден', 'ты', '▁лю', 'б', 'ят', '▁пра', ..., '▁L', 'LM', '▁ви', 'ди', 'т', '▁тек', 'ст', '.']
print(len(token_ids)) # -> 27