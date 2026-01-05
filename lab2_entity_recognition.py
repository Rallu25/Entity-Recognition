import spacy
from collections import defaultdict
import sys


def process_text(nlp, text):
    doc = nlp(text)

    sentences = [sent.text for sent in doc.sents]

    tokens = [token.text for token in doc if not token.is_space]

    entities = [(ent.text, ent.label_) for ent in doc.ents]

    entities_by_type = defaultdict(list)
    for text, label in entities:
        entities_by_type[label].append(text)

    return sentences, tokens, entities, entities_by_type


def print_results(sentences, tokens, entities, entities_by_type):
    print("\n=== SENTENCE BOUNDARY DETECTION ===")
    for i, s in enumerate(sentences, 1):
        print(f"{i}. {s}")

    print("\n=== TOKENIZATION ===")
    print(tokens)

    print("\n=== NAMED ENTITIES ===")
    for ent in entities:
        print(ent)

    print("\n=== ENTITIES BY TYPE ===")
    for label, values in entities_by_type.items():
        print(f"{label}: {values}")


def main():
    sys.stdout = open("output_lab2.txt", "w", encoding="utf-8")
    nlp = spacy.load("en_core_web_sm")

    text = (
        "IBM is an MNC with headquarters in New York. "
        "Oracle is a cloud company in California. "
        "James Bond works at IBM. "
        "Oracle hired John for cloud expertise. "
        "They give 100% to their profession and earn $500000 a year."
    )

    print("\n================ MY TEXT ================")
    sentences, tokens, entities, entities_by_type = process_text(nlp, text)
    print_results(sentences, tokens, entities, entities_by_type)

    dataset = [
        "Apple released the iPhone in 2007 in the United States.",
        "Elon Musk is the CEO of Tesla and SpaceX.",
        "The conference will take place on January 12, 2026 in Bucharest."
    ]

    print("\n================ NEW DATASET ================")
    for i, sample in enumerate(dataset, 1):
        print(f"\n--- Sample {i} ---")
        s, t, e, eb = process_text(nlp, sample)
        print_results(s, t, e, eb)

    sys.stdout.close()

if __name__ == "__main__":
    main()
