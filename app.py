from main import load_model, paraphrase_text
from quality_checks import grammar_score
from evaluation import evaluate

def run():
    # Load tokenizer, model, and device (CPU/GPU)
    tokenizer, model, device = load_model()

    print("\n=== AI Paraphrasing Tool ===\n")

    # Take input text from user
    text = input("Enter text to paraphrase:\n> ")

    # Generate multiple paraphrases
    paraphrases = paraphrase_text(text, tokenizer, model, device, 5)

    print("\n--- Results ---\n")

    # Loop through each generated paraphrase
    for i, para in enumerate(paraphrases, 1):
        g_score, errors = grammar_score(para)
        metrics = evaluate(text, para)

        print(f"Paraphrase {i}:")
        print(para)
        print(f"Grammar Score: {g_score}/100 | Errors: {errors}")
        print(f"BLEU: {metrics['bleu']}")
        print(f"ROUGE-L: {metrics['rougeL']}")
        print(f"Semantic Similarity: {metrics['semantic_similarity']}")
        print("-" * 50)


if __name__ == "__main__":
    run()
