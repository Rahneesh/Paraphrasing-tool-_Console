import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Pretrained T5 model fine-tuned specifically for paraphrasing (PAWS dataset)
MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"

def load_model():
    """
    Overall process
    Loads tokenizer and model, moves model to GPU if available.
    Returns tokenizer, model, and device.
    """
    # Load tokenizer for text → tokens    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load sequence-to-sequence T5 model
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # Use GPU if available, otherwise use CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    return tokenizer, model, device


def paraphrase_text(text, tokenizer, model, device, num_return_sequences=5): #5 Numbers of paraphrases

    # T5 expects a task prefix like "paraphrase:"
    input_text = f"paraphrase: {text} </s>"

    # Tokenize input text and move tensors to the selected device
    inputs = tokenizer(
        input_text,
        max_length=256,                # Maximum input length
        truncation=True,               # Cut off text if too long
        padding="longest",             # Pad sequences for batch processing
        return_tensors="pt"
    ).to(device)

    # Generate paraphrases using beam search + sampling
    outputs = model.generate(
        **inputs,
        num_beams=20,                  # Higher beams = better quality, slower
        num_return_sequences=num_return_sequences,
        temperature=1.3,               # Controls creativity (higher = more diverse)
        top_p=0.95,                    # Nucleus sampling for diversity
        repetition_penalty=1.2,        # Penalizes repeated phrases
        max_length=256                 # Maximum output length
    )
    
    # Convert token IDs back to readable text
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)
