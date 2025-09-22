import json
import glob
import pandas as pd
from datasets import Dataset

def get_df_eval(train_path, test_path, valid_path, tokenizer, max_source_len, max_target_len):
    train_files = glob.glob(train_path)
    test_files = glob.glob(test_path)
    validation_files = glob.glob(valid_path)
    
    train_data, test_data, val_data = [], [], []
    
    for path in train_files:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        train_data.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"Warning: Could not parse JSON in {path}")
                        continue
    
    for path in test_files:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        test_data.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"Warning: Could not parse JSON in {path}")
                        continue
    
    for path in validation_files:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        val_data.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"Warning: Could not parse JSON in {path}")
                        continue

    train_df = pd.DataFrame(train_data) if train_data else pd.DataFrame()
    test_df = pd.DataFrame(test_data) if test_data else pd.DataFrame()
    val_df = pd.DataFrame(val_data) if val_data else pd.DataFrame()


    for df in [train_df, test_df, val_df]:
        if not df.empty:
            if 'code_tokens' in df.columns:
                df['code'] = df['code_tokens'].apply(lambda x: " ".join(x) if isinstance(x, list) else x)
            if 'docstring_tokens' in df.columns:
                df['docstring'] = df['docstring_tokens'].apply(lambda x: " ".join(x) if isinstance(x, list) else x)


    train_dataset = Dataset.from_pandas(train_df) if not train_df.empty else None
    val_dataset = Dataset.from_pandas(val_df) if not val_df.empty else None
    test_dataset = Dataset.from_pandas(test_df) if not test_df.empty else None

  
    if train_dataset is not None:
        train_dataset = train_dataset.map(
            lambda x: preprocess_dataset(x, tokenizer, max_source_len, max_target_len),
            batched=True
        )
    if val_dataset is not None:
        val_dataset = val_dataset.map(
            lambda x: preprocess_dataset(x, tokenizer, max_source_len, max_target_len),
            batched=True
        )
    if test_dataset is not None:
        test_dataset = test_dataset.map(
            lambda x: preprocess_dataset(x, tokenizer, max_source_len, max_target_len),
            batched=True
        )

    return train_dataset, val_dataset, test_dataset

def preprocess_dataset(dataset, tokenizer, max_source_len, max_target_len):
    inputs = ["Summarize Python: " + code for code in dataset["code"]]
    targets = [doc for doc in dataset["docstring"]]

    model_inputs = tokenizer(
        inputs,
        max_length=max_source_len,
        padding="max_length",
        truncation=True
    )

    labels = tokenizer(
        targets,
        max_length=max_target_len,
        padding="max_length",
        truncation=True
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def get_model_input(dataset):
    if dataset is None:
        return None
        
    columns_to_keep = ["input_ids", "attention_mask", "labels"]
    input_dataset = dataset.remove_columns(
        [col for col in dataset.column_names if col not in columns_to_keep]
    )
    return input_dataset