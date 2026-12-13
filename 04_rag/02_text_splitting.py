
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
pdf_path = "04_rag/documents/Sudaroli_G_Resume.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("Original pages:", len(documents))

# 2. Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# 3. Split the documents
chunks = text_splitter.split_documents(documents)

# 4. Display the results
print("\nTotal chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Content:", chunk.page_content)
    print("Metadata:", chunk.metadata)
    print("-" * 50)
