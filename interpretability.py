import torch
from model import BigramLanguageModel
from variables import device

def main():
  test_head_hook()

def test_head_hook():
  global device

  model = BigramLanguageModel()

  load_model(model, "model.pt")

  captured = {}
  head = model.blocks[0].self_attention.heads[0]

  head.hook_pattern.register_forward_hook(lambda mod, inp, out: captured.update(p=out))

  with torch.no_grad():
    model(torch.zeros((1, 10), dtype=torch.long, device=device))

    print(captured["p"].shape)
    print(captured["p"].sum(dim=-1))


def load_model(model: BigramLanguageModel, path: str):
  model.load_state_dict(torch.load(path, map_location=device))

  # Disable dropout. It's only needed during training
  model.eval()

  # Perform computations in available device
  model.to(device)

if __name__ == "__main__":
  main()

