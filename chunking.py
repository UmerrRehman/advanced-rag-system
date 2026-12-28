def split_into_chunks(pages, chunk_size=1200, overlap=200):
    chunks = []

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        step_size = chunk_size - overlap

        for start_position in range(0, len(page_text), step_size):
            end_position = start_position + chunk_size

            chunk_text = page_text[start_position:end_position]

            chunk = {
                "page": page_number,
                "text": chunk_text,
            }

            chunks.append(chunk)

            if end_position >= len(page_text):
                break

    return chunks