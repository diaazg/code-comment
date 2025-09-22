from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, RobertaTokenizer, DataCollatorForSeq2Seq, TrainingArguments, Trainer
from src.dataset import *
import argparse
from types import SimpleNamespace

def create_peft_model(model, lora_config=None):
    if lora_config is None:
        lora_config = LoraConfig(
            r=16,                       
            lora_alpha=32,
            target_modules=["q", "v"],  # LoRA on attention (query, value)
            lora_dropout=0.1,
            bias="none",
            task_type="SEQ_2_SEQ_LM"
        )
    
    peft_model = get_peft_model(model, lora_config)
    
    peft_model.print_trainable_parameters()
    
    return peft_model

def create_trainer(model, train_dataset, val_dataset, tokenizer, args=None) -> Trainer:
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    training_args = TrainingArguments(
        output_dir=args.output_dir if args and hasattr(args, 'output_dir') else "./checkpoints/codet5-python-lora",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate if args and hasattr(args, 'learning_rate') else 3e-4,
        per_device_train_batch_size=args.per_device_train_batch_size if args and hasattr(args, 'per_device_train_batch_size') else 2,
        per_device_eval_batch_size=args.per_device_eval_batch_size if args and hasattr(args, 'per_device_eval_batch_size') else 4,
        gradient_accumulation_steps=args.gradient_accumulation_steps if args and hasattr(args, 'gradient_accumulation_steps') else 4,
        num_train_epochs=args.num_train_epochs if args and hasattr(args, 'num_train_epochs') else 5,
        weight_decay=args.weight_decay if args and hasattr(args, 'weight_decay') else 0.01,
        save_total_limit=args.save_total_limit if args and hasattr(args, 'save_total_limit') else 2,
        fp16=args.fp16 if args and hasattr(args, 'fp16') else False,
        bf16=args.bf16 if args and hasattr(args, 'bf16') else False,
        logging_steps=args.logging_steps if args and hasattr(args, 'logging_steps') else 100,
        report_to=args.report_to if args and hasattr(args, 'report_to') else "none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    return trainer

def fine_tune_model(model_name, train_path, test_path, valid_path, max_source_len, max_target_len, args=None):
    if model_name is None:
        model_name = "Salesforce/codet5-small"
    
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)   

 
    train_dataset, val_dataset, _ = get_df_eval(train_path, test_path, valid_path, tokenizer, max_source_len, max_target_len)

    train_ds, val_ds = get_model_input(train_dataset), get_model_input(val_dataset)

    peft_model = create_peft_model(model)

   
    trainer = create_trainer(peft_model, train_ds, val_ds, tokenizer, args)
    
    print("🚀 Fine-tuning start")
    trainer.train()

    print('✅ Fine-tuning done')

    return trainer






def parse_arguments():
    parser = argparse.ArgumentParser(description='Fine-tune CodeT5 with LoRA')
    
    # Model arguments
    parser.add_argument('--model_name', default='Salesforce/codet5-small', help='Pretrained model name')
    parser.add_argument('--max_source_len', type=int, default=128, help='Max source sequence length')
    parser.add_argument('--max_target_len', type=int, default=256, help='Max target sequence length')
    
    # Data arguments
    parser.add_argument('--train_path', required=True, help='Path to training data')
    parser.add_argument('--test_path', required=True, help='Path to test data')  
    parser.add_argument('--valid_path', required=True, help='Path to validation data')
    
    # Training arguments
    parser.add_argument('--output_dir', default='./checkpoints', help='Output directory')
    parser.add_argument('--learning_rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=4, help='Training batch size')
    parser.add_argument('--eval_batch_size', type=int, default=8, help='Evaluation batch size')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--fp16', action='store_true', help='Use mixed precision training')
    
    return parser.parse_args()

def main():
    args = parse_arguments()
    

    training_args = SimpleNamespace()
    training_args.output_dir = args.output_dir
    training_args.learning_rate = args.learning_rate
    training_args.per_device_train_batch_size = args.batch_size
    training_args.per_device_eval_batch_size = args.eval_batch_size
    training_args.num_train_epochs = args.epochs
    training_args.fp16 = args.fp16
    training_args.gradient_accumulation_steps = 4
    training_args.weight_decay = 0.01
    training_args.save_total_limit = 2
    training_args.logging_steps = 100
    training_args.report_to = "none"
    
    print(f"🚀 Training {args.model_name} for {args.epochs} epochs...")
    
    trainer = fine_tune_model(
        model_name=args.model_name,
        train_path=args.train_path,
        test_path=args.test_path,
        valid_path=args.valid_path,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        args=training_args
    )
    
  
    final_output_dir = f"{args.output_dir}/final_model"
    trainer.save_model(final_output_dir)
    print(f"✅ Training complete! Model saved to {final_output_dir}")

if __name__ == "__main__":
    main()