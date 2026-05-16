import os
import time
from dotenv import load_dotenv
import streamlit as st

# ==========================================
# 1. CONFIGURAÇÃO DA PÁGINA (Deve ser o primeiro comando)
# ==========================================
st.set_page_config(
    page_title="API RAG - Mentor IA",
    page_icon="🤖",
    layout="centered"
)

# ==========================================
# 2. IMPORTS DO ECOSSISTEMA LANGCHAIN
# ==========================================
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Carrega as variáveis do arquivo .env (Chave da OpenAI)
load_dotenv()

CAMINHO_DB = 'db'
DOCS_DATA = "data"

# ==========================================
# 3. ESTILIZAÇÃO CSS CUSTOMIZADA (Tema Escuro)
# ==========================================
st.markdown("""
    <style>
    .main-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 5px;
        color: #00A3FF;
    }
    .sub-title {
        text-align: center;
        color: #94A3B8;
        margin-bottom: 30px;
    }
    .stButton>button {
        width: 100%;
        background-color: #00A3FF !important;
        color: white !important;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 10px;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #0082CC !important;
        transform: translateY(-1px);
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 4. FUNÇÕES DE BACKEND (RAG Pipeline)
# ==========================================

def carregar_documentos():
    """Busca e carrega todos os PDFs dentro da pasta /data"""
    if not os.path.exists(DOCS_DATA):
        os.makedirs(DOCS_DATA)
    carregar = PyPDFDirectoryLoader(DOCS_DATA, glob="**/*.pdf")
    documentos = carregar.load()
    return documentos


def dividir_chunks(documentos):
    """Divide os documentos em blocos menores de texto"""
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )
    chunks = separador_documentos.split_documents(documentos)
    return chunks


def vetorizar_chunks(chunks):
    """Transforma os blocos de texto em vetores e salva no ChromaDB"""
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory=CAMINHO_DB)
    return db


def perguntar(pergunta_usuario, modelo_llm):
    """Faz a busca por similaridade e gera a resposta contextualizada com o GPT"""
    prompt_template = """
    Você é um assistente prestativo e especialista nos documentos fornecidos. 
    Responda à pergunta com base apenas no contexto abaixo. objetivo e conciso.

    Contexto:
    {contexto}

    Pergunta:
    {input_text}

    Resposta:
    """

    # Carrega o banco existente
    funcao_embeddings = OpenAIEmbeddings()
    
    if not os.path.exists(CAMINHO_DB):
        return "Erro: O banco de dados ainda não foi criado. Adicione PDFs na pasta 'data' e clique em 'Sincronizar PDFs' na barra lateral."
        
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embeddings)

    # Busca os 4 blocos mais parecidos com a pergunta
    resultados = db.similarity_search_with_relevance_scores(pergunta_usuario, k=4)
    
    # Validação de relevância
    if len(resultados) == 0 or resultados[0][1] < 0.65:
        return "Nenhum resultado relevante ou confiável foi encontrado nos documentos cadastrados para responder a essa pergunta."

    # Junta os conteúdos dos blocos encontrados
    texto_limpo = [doc.page_content for doc, score in resultados]
    contexto = "\n\n".join(texto_limpo)
    
    # Formata o prompt e invoca o modelo da OpenAI escolhido na tela
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt_formatado = prompt.format(input_text=pergunta_usuario, contexto=contexto)

    modelo = ChatOpenAI(model=modelo_llm, temperature=0)
    resposta_ai = modelo.invoke(prompt_formatado)
    
    return resposta_ai.content


# ==========================================
# 5. INTERFACE (Streamlit Main)
# ==========================================

# Cabeçalho da tela
st.markdown('<h1 class="main-title">🤖 API RAG - Mentor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Faça perguntas inteligentes aos seus PDFs usando Inteligência Artificial</p>', unsafe_allow_html=True)

# Configuração do Menu Lateral
st.sidebar.title("🛠️ Painel de Controle")
st.sidebar.markdown("---")

# Escolha do modelo do GPT pelo usuário dinamicamente
modelo_selecionado = st.sidebar.selectbox("Escolha o cérebro da IA:", ["gpt-4o-mini", "gpt-4o"])
st.sidebar.info(f"Modelo ativo: **{modelo_selecionado}**")

st.sidebar.markdown("---")
st.sidebar.subheader("Gerenciar Documentos")

# Botão na barra lateral para ler a pasta data e criar o banco Chroma
if st.sidebar.button("🔄 Sincronizar e Vetorizar PDFs"):
    with st.sidebar.spinner("Buscando arquivos na pasta 'data'..."):
        documentos = carregar_documentos()
        
        if not documentos:
            st.sidebar.error("Nenhum arquivo .pdf encontrado dentro da pasta 'data'!")
        else:
            with st.sidebar.spinner(f"Fatiando {len(documentos)} páginas encontradas..."):
                chunks = dividir_chunks(documentos)
                vetorizar_chunks(chunks)
            st.sidebar.success(f"Sucesso! {len(chunks)} chunks salvos no ChromaDB.")

# Área de busca central da tela
pergunta_usuario = st.text_input("O que você deseja saber hoje?", placeholder="Ex: Qual o prazo de entrega estipulado no relatório?")

# Ação ao clicar no botão principal de envio
if st.button("Enviar Pergunta"):
    if pergunta_usuario.strip() != "":
        # Caixa de processamento visual
        with st.spinner("Consultando banco de dados e gerando resposta..."):
            # Chama a função principal de inteligência artificial integrada
            resposta_final = perguntar(pergunta_usuario, modelo_selecionado)
            
        st.markdown("### 💡 Resposta do Mentor:")
        st.info(resposta_final)
    else:
        st.warning("Por favor, digite alguma dúvida antes de clicar em enviar.")