
import pymupdf

def load_pdf_text():

    pdf = pymupdf.open("data/psychology_of_learning.pdf")

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text()

        pages.append({
            "page": page_number,
            "text": text
        })

    pdf.close()

    return pages
