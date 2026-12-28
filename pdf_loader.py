import pymupdf


def load_pdf_text(pdf_path):
    pdf = pymupdf.open(pdf_path)

    pages = []

    for page_index in range(len(pdf)):
        page_number = page_index + 1

        page = pdf[page_index]

        page_text = page.get_text()

        page_information = {
            "page": page_number,
            "text": page_text,
        }

        pages.append(page_information)

    pdf.close()

    return pages
