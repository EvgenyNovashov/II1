import tiktoken

def get_openai_encoding(model_name: str):
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, model_name: str = "gpt-5") -> int:
    encoding = get_openai_encoding(model_name)
    token_ids = encoding.encode(text)
    return len(token_ids)

def show_tokens(text: str, model_name: str = "gpt-5") -> list[str]:
    encoding = get_openai_encoding(model_name)
    token_ids = encoding.encode(text)
    return [encoding.decode([token_id]) for token_id in token_ids] 

text = "Студенты любят практику и хотят понять, как LLM видит текст."

# print(count_tokens(text))
print(show_tokens("Привет, мир!"))

texts = {
    "english": "Tokenization helps estimate the context size before sending a request.",
    "russian": "Токенизация помогает заранее оценить размер контекста.",
    "mixed": "Пользователь asked the модель to summarize 3 JSON файла.",
    "code": "def calculate_price(price, discount): return price * (1 - discount)",
    "numbers": "order_id=984120, sku_id=100239991, date=2026-05-10",
    "emoji": "🛠 ℹ ⚖ 📐 🔑 🏧.",
} 

for name, text in texts.items():
    print(
        name,
        "characters:",
        len(text),
        "tokens:",
        count_tokens(text),
    )