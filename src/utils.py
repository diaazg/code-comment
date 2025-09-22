import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def generate_summary(code_snippet,tokenizer, model, device, max_source_len, max_target_len):
    inputs = tokenizer(
        "Summarize Python: " + code_snippet,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_len
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_length=max_target_len,
        num_beams=5,
        early_stopping=True,
        length_penalty=1.2,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)



def load_model(model_dir: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)

    if device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"✅ Loaded model on {device}")
    return tokenizer, model.to(device), device