
from langchain_community.document_loaders import PyPDFLoader

# 1. Define the PDF path
pdf_path = "04_rag/documents/Sudaroli_G_Resume.pdf"

# 2. Create the PDF loader
loader = PyPDFLoader(pdf_path)

# 3. Load the PDF
documents = loader.load()

# 4. Display the extracted content
print("Total pages:", len(documents))

for document in documents:
    print("\nPage Content:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)

    print("-" * 50)
