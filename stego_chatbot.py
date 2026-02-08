import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained("./stego_model")
model = GPT2LMHeadModel.from_pretrained("./stego_model")
model.eval()

import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained("./stego_model")
model = GPT2LMHeadModel.from_pretrained("./stego_model")
model.eval()

def text_to_binary(text):
    return ''.join(format(ord(c), '08b') for c in text)

def generate_stego_with_trace(secret, prompt="Hello"):
    binary = text_to_binary(secret)
    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    output = input_ids
    bit_index = 0

    print("\n=== Encoding Trace ===")
    print("Secret:", secret)
    print("Binary:", binary)
    print()

    for _ in range(len(binary)):
        with torch.no_grad():
            logits = model(output).logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)

        topk = torch.topk(probs, 2)
        bit = int(binary[bit_index])

        token0 = tokenizer.decode([topk.indices[0][0]])
        token1 = tokenizer.decode([topk.indices[0][1]])

        chosen_token = tokenizer.decode([topk.indices[0][bit]])

        print(f"Step {bit_index+1}")
        print(f"Bit: {bit}")
        print(f"Option 0: '{token0}'")
        print(f"Option 1: '{token1}'")
        print(f"Chosen: '{chosen_token}'")
        print("-" * 30)

        next_token = topk.indices[0][bit].unsqueeze(0).unsqueeze(0)
        output = torch.cat([output, next_token], dim=1)
        bit_index += 1

    stego_text = tokenizer.decode(output[0], skip_special_tokens=True)

    print("\n=== Final Stego Sentence ===")
    print(stego_text)

    return stego_text

def chatbot():
    print("=== Dataset-Trained Stego Chatbot ===")

    while True:
        choice = input("\nType 'hide', 'exit': ").lower()

        if choice == "hide":
            secret = input("Secret message: ")
            prompt = input("Prompt text: ")
            stego = generate_stego_with_trace(secret, prompt)
            print("Stego sentence:\n", stego)

        elif choice == "exit":
            break

if __name__ == "__main__":
    chatbot()
