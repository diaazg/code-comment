import argparse
from src.utils import *



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate docstring from code.")
    parser.add_argument("--model_dir", type=str, default="./checkpoints", help="Path to model directory")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"], help="Device to run model")
    args = parser.parse_args()

    tokenizer, model, device = load_model(args.model_dir, args.device)

    print("🔹 Code-to-Docstring Generator (type 'exit' to quit)\n")
    while True:
        try:
            code = input("\nPaste your code:\n")
            if code.strip().lower() == "exit":
                print("👋 Exiting...")
                break

            summary = generate_summary(model, tokenizer, device, code)
            print("\n🔹 Generated Docstring:\n", summary)

        except KeyboardInterrupt:
            print("\n👋 Interrupted. Exiting...")
            break