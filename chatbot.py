from ollama import chat

messages = [{"role": "system", "content": "You are my personal assistant. Be concise."}]

while True:
    user = input("You: ")
    if user.lower() in ("exit", "quit"):
        break
    messages.append({"role": "user", "content": user})
    reply = chat(model="llama3.2", messages=messages).message.content
    messages.append({"role": "assistant", "content": reply})
    print("Bot:", reply)