import json
from datasets import load_dataset
import os

def prepare_arc_challenge():
    """
    Downloads ARC-Challenge, extracts a small subset for few-shot prompts, 
    and saves them locally to avoid repeated downloads.
    """
    os.makedirs('data', exist_ok=True)
    
    print("Loading ARC-Challenge dataset...")
    dataset = load_dataset("ai2_arc", "ARC-Challenge")
    
    # Extract training examples for few-shot selection
    train_data = []
    for i, item in enumerate(dataset['train']):
        if i >= 20:  # Take first 20 for dynamic selection or fixed usage
            break
        train_data.append(item)
        
    with open('data/arc_fewshot_pool.json', 'w') as f:
        json.dump(train_data, f, indent=2)
        
    print("Data preparation complete. Saved to data/arc_fewshot_pool.json")

if __name__ == "__main__":
    prepare_arc_challenge()
