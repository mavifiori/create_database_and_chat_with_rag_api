from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

CAMINHO_DB = 'db'

def perguntar(pergunta_usuario):

    prompt_template = """
    Você é um assistente prestativo. Responda à pergunta com base apenas no contexto fornecido.
    Se não souber a resposta com base no contexto, diga que não encontrou a informação.
    Beja claro e conciso.

    Contexto:
    {contexto}

    Pergunta:
    {input_text}

    Resposta:
    """


    funcao_enbeddings = OpenAIEmbeddings()
    db= Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_enbeddings)

    if db is not None:
        print("Banco de dados carregado com sucesso!")

    # realizar a busca de similaridade usando o texto de entrada(embeddings)

    resultados = db.similarity_search_with_relevance_scores(pergunta_usuario, k=3)
    if len(resultados) == 0 or resultados[0][1] < 0.7:  # Verificar se o resultado é relevante o suficiente
        print("Nenhum resultado relevante encontrado no banco de dados.")
        return
    
    print(resultados)
    print(len(resultados))
    # extrair o texto dos resultados e criar um contexto para a resposta
    texto_limpo = []
    for doc, score in resultados:
        texto_limpo.append(doc.page_content)

    contexto = "\n\n".join(texto_limpo)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt_formatado = prompt.format(input_text=pergunta_usuario, contexto=contexto)

    modelo = ChatOpenAI()
    texto_resposta = modelo.invoke(prompt_formatado)
    print("Resposta gerada:")
    print(texto_resposta)

perguntar("Quais cursos são oferecidos pela instituição?")

