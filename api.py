from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

response = client.chat.completions.create(
    model="meta/llama-3.3-70b-instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Explain black holes in simple terms"}
    ],
    temperature=0.7,
    max_tokens=500
)

print(response.choices[0].message.content)
while True:
    user_input = input("You: ")
    response = client.chat.completions.create(
        model="meta/llama-3.3-70b-instruct",
        messages=[{"role": "user", "content": user_input}]
    )
    print("AI:", response.choices[0].message.content)