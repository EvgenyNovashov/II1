import tiktoken

text = "Студенты любят практику и хотят понять, как LLM видит текст."

# encoding = tiktoken.encoding_for_model("gpt-5")
try:
    encoding = tiktoken.encoding_for_model("gpt-5.4-mini")
except KeyError:
    encoding = tiktoken.get_encoding("o200k_base")

token_ids = encoding.encode(text)

print(token_ids)
print(len(token_ids))

tokens = [encoding.decode([token_id]) for token_id in token_ids]

print(tokens)