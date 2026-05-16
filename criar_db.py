from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

DOCS_DATA = "data"


def criar_db():
    documentos = carregar_documentos()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)
    # Criar o banco de dados usando os chunks divididos


def carregar_documentos():
    carregar = PyPDFDirectoryLoader(DOCS_DATA, glob="**/*.pdf")
    documentos = carregar.load()
    return documentos

def dividir_chunks(documentos):
    separador_documentos= RecursiveCharacterTextSplitter(chunk_size=2000,
                                                          chunk_overlap=500,
                                                          length_function=len,
                                                          add_start_index=True)
    # Dividir os documentos em partes menores para facilitar o processamento
    chunks = separador_documentos.split_documents(documentos)
    print(f"Total de chunks criados: {len(chunks)}")
    return chunks

def vetorizar_chunks(chunks):
    # Vetorizar os chunks usando embeddings
    db=Chroma.from_documents(chunks, OpenAIEmbeddings(),persist_directory= 'db')
    print("Chunks vetorizados e banco de dados criado com sucesso!")
    return db

# criar_db()
