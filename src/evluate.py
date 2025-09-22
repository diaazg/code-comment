from src.utils import generate_summary
from evaluate import load
from src.dataset import get_df_eval
import numpy as np
from transformers import AutoTokenizer
import argparse

def get_subsample(sample_size, test_dataset):
    preds, refs = [], []
    
    for i in range(sample_size):
        print(i)
        code = test_dataset[i]['code']
        target = test_dataset[i]['docstring']
        pred = generate_summary(code)
        preds.append(pred)
        refs.append(target)
    
    return preds, refs 

def evaluate_model(model, metric, train_path, test_path, valid_path, tokenizer, max_source_len, max_target_len, sample_size=4000):
    if metric is not None:
        metric_obj = load(metric)  
                
        _, _, df_test = get_df_eval(train_path, test_path, valid_path, tokenizer, max_source_len, max_target_len)
        preds, refs = get_subsample(sample_size, df_test) 
        
        if metric != "bertscore":  
            result = metric_obj.compute( 
                predictions=preds, 
                references=refs,
                use_stemmer=True
            )
            print(f'{metric}: {result}')
        else:
            bertscore_result = metric_obj.compute(  
                predictions=preds,
                references=refs,
                lang="en"
            )
            bertscore_global = {
                "precision": float(np.mean(bertscore_result["precision"])),
                "recall": float(np.mean(bertscore_result["recall"])),
                "f1": float(np.mean(bertscore_result["f1"]))
            }
            
            print("🔹 BERTScore:", bertscore_global)




def main():
    parser = argparse.ArgumentParser(description='Evaluate model performance')
    parser.add_argument('--metric', default='bleu', help='Evaluation metric')
    parser.add_argument('--sample_size', type=int, default=100, help='Number of samples to evaluate')
    parser.add_argument('--train_path', required=True, help='Path to training data')
    parser.add_argument('--test_path', required=True, help='Path to test data')
    parser.add_argument('--valid_path', required=True, help='Path to validation data')

    
    args = parser.parse_args()
    
    tokenizer = AutoTokenizer.from_pretrained("Salesforce/codet5-small")
    
    evaluate_model(
        model=None,
        metric=args.metric,
        train_path=args.train_path,
        test_path=args.test_path,
        valid_path=args.valid_path,
        tokenizer=tokenizer,
        max_source_len=128,
        max_target_len=256,
        sample_size=args.sample_size
    )

if __name__ == "__main__":
    main()