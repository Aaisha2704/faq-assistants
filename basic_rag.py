from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import numpy as np
import faiss
import os
from dotenv import load_dotenv
load_dotenv()
token = os.getenv("HUGGINGFACE_TOKEN")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2", token=token)
model = GPT2LMHeadModel.from_pretrained("gpt2", token=token)
tokenizer.pad_token = tokenizer.eos_token
def get_embeddings(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    embeddings = outputs.hidden_states[-1][:, 0, :]
    embeddings = torch.nn.functional.normalize(embeddings)
    return embeddings
documents = [
    "A Christmas Carol is a novella by Charles Dickens, first published in London on 19 December 1843.",
    "The story tells of sour and stingy Ebenezer Scrooge's ideological, ethical, and emotional transformation after "
    "the supernatural visits of Jacob Marley and the Ghosts of Christmas Past, Present, and Yet to Come.",
    "The novella met with instant success and critical acclaim. It is regarded as one of the greatest Christmas stories ever written."
]
query = "What is the significance of Christmas Eve in A Christmas Carol?"
query_embedding = get_embeddings([query])
document_embeddings = get_embeddings(documents)
print("Document embeddings shape:", document_embeddings.shape)
def cosine_similarity(embedding1, embedding2):
    return torch.nn.functional.cosine_similarity(embedding1, embedding2)
similarities = [cosine_similarity(query_embedding, doc_embedding) for doc_embedding in document_embeddings]
ranked_documents = sorted(zip(documents, similarities), key=lambda x: x[1], reverse=True)
print("Ranked documents:", ranked_documents)
top_documents = [doc for doc, _ in ranked_documents[:2]]
augmented_input = query + " [SEP] " + " ".join(top_documents)
print("Augmented Input (docs):", augmented_input)
inputs = tokenizer(augmented_input, return_tensors="pt", padding=True, truncation=True)
outputs = model.generate(
    inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_length=150,
    num_beams=2,
    early_stopping=True,
    pad_token_id=tokenizer.eos_token_id
)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Generated Output (docs):\n", generated_text)
def chunk_text(text, max_length=20):
    words = text.split()
    chunks = [' '.join(words[i:i + max_length]) for i in range(0, len(words), max_length)]
    return chunks
chunks = []
for doc in documents:
    chunks.extend(chunk_text(doc, max_length=21))
print("Chunks:", chunks)
chunk_embeddings = get_embeddings(chunks)
index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
index.add(chunk_embeddings.detach().numpy())
query_embedding = get_embeddings([query])
distances, indices = index.search(query_embedding.detach().numpy(), k=5)
top_chunks = [chunks[i] for i in indices[0] if i != -1]
augmented_input_chunks = query + " [SEP] " + " ".join(top_chunks)
print("Augmented Input (chunks):", augmented_input_chunks)

inputs = tokenizer(augmented_input_chunks, return_tensors="pt", padding=True, truncation=True)
outputs = model.generate(
    inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_length=190,
    num_beams=2,
    early_stopping=True,
    pad_token_id=tokenizer.eos_token_id
)
out = tokenizer.decode(outputs[0], skip_special_tokens=True)
part1 = out.split('[SEP]')[0]
part2 = out.split('[SEP]')[1] if '[SEP]' in out else ""
print("Question Part:\n", part1)
print("Generated Answer Part:\n", part2)
