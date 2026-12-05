def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
) -> float:
    # Ваш код здесь
    return input_tokens/1000000*input_price_per_million + output_tokens/1000000*output_price_per_million

requests_count = 10000 

gpt_cost = estimate_cost(78, 500, 0.75, 4.50)
llama_cost = estimate_cost(78, 500, 0.60, 0.60)

gpt_total_cost = gpt_cost * requests_count
llama_total_cost = llama_cost * requests_count

print("GPT total cost:", gpt_total_cost)
print("LLaMA total cost:", llama_total_cost)

if gpt_total_cost<=20 and llama_total_cost<=20:
    print("Обе модели проходят по бюджету")
elif gpt_total_cost<=20:
    print("По бюджету проходит GPT")
elif llama_total_cost<=20:
    print("По бюджету проходит LLaMA")
else:
    print("Ни одна модель не проходит по бюджету")