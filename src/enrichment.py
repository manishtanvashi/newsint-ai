import re
import unicodedata

def clean_chunk_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()

    text = text.replace("•", " ")
    text = text.replace("\u00a0", " ")

    # fix tokenization artifacts
    text = text.replace(" ’ ", "'")
    text = text.replace(" ,", ",")
    text = text.replace(" .", ".")
    text = text.replace(" ?", "?")
    text = text.replace(" !", "!")
    text = text.replace(" :", ":")
    text = text.replace(" ;", ";")
    text = text.replace("$ ", "$")

    text = re.sub(r"\s+", " ", text)
    
    # Remove repeated phrases
    sentences = text.split('. ')
    seen = set()
    unique_sentences = []
    for sent in sentences:
        if sent not in seen:
            seen.add(sent)
            unique_sentences.append(sent)
    text = '. '.join(unique_sentences)
    
    return text