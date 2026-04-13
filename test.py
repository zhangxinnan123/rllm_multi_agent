from transformers import AutoTokenizer
import json

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["C", "F"]}
                },
                "required": ["city"]
            }
        }
    }
]

messages = [
    {"role": "user", "content": "What's the weather in Minneapolis in Fahrenheit?"}
]

prompt = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    tokenize=False,
    add_generation_prompt=True,
    # Qwen3 thinking is enabled by default; you can set False to suppress it
    enable_thinking=True,
)

print(prompt)

# from openai import OpenAI

# client = OpenAI(base_url="http://localhost:9000/v1", api_key="EMPTY")

# resp = client.completions.create(
#     model="Qwen/Qwen3-8B",
#     prompt=prompt,
#     max_tokens=256,
#     temperature=0,
# )

# print(resp.choices[0].text)