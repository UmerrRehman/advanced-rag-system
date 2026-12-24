def split_into_chunks(pages, chunk_size=1200, overlap=200):

    chunks = []

    for page in pages:

        text = page["text"]



        for start in range(0, len(text), chunk_size - overlap):

            chunks.append({
                "page": page["page"],
                "text": text[start:start + chunk_size]
            })



            if start + chunk_size >= len(text):
                break

    return chunks