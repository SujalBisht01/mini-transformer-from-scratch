import torch

from gpt import GPTLanguageModel, decode, device

# Load trained model
m = GPTLanguageModel()
m.load_state_dict(torch.load("gpt_model.pth", map_location=device))
m.to(device)
m.eval()

# Generate text
context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated = m.generate(
    context,
    max_new_tokens=500
)

print(decode(generated[0].tolist()))