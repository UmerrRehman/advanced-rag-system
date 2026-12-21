
def split_into_chunks(pages, chunk_size=1200, overlap=200):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk = text[start:end]

            chunks.append({
                "page": page["page"],
                "text": chunk
            })

            start = end - overlap

    return chunks
