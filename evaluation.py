from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util

# all-MiniLM-L6-v2 is fast and good for semantic similarity
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def evaluate(original, paraphrase):
    # BLEU
    # Sensitive to exact wording (low score ≠ bad paraphrase)
    bleu = sentence_bleu([original.split()], paraphrase.split())

    # ROUGE
    # Measures longest common subsequence (better for paraphrasing)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = scorer.score(original, paraphrase)["rougeL"].fmeasure

    # Semantic similarity
    # Converts sentences into embeddings and compares meaning
    emb1 = embedder.encode(original, convert_to_tensor=True)
    emb2 = embedder.encode(paraphrase, convert_to_tensor=True)
    # Cosine similarity between embeddings (range: -1 to 1)
    similarity = util.cos_sim(emb1, emb2).item()

    return {
        "bleu": round(bleu, 3),
        "rougeL": round(rouge, 3),
        "semantic_similarity": round(similarity, 3)
    }
