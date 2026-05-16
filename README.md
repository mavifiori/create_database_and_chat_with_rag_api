# 🤖 API RAG - Mentor IA

Uma aplicação inteligente de **RAG (Retrieval-Augmented Generation)** que permite aos usuários fazerem perguntas contextuais a documentos PDF locais utilizando a API da OpenAI para geração de respostas e o ChromaDB para armazenamento e busca vetorial. A interface gráfica é totalmente construída em Python utilizando o Streamlit.

---

## 🚀 Funcionalidades

*   **Vetorização de Documentos:** Upload e leitura automatizada de múltiplos arquivos PDF colocados na pasta local.
*   **Divisão Inteligente (Chunkiamento):** Quebra de textos longos utilizando técnicas de sobreposição para manter o contexto das frases.
*   **Busca por Similaridade:** Consulta vetorial para resgatar apenas os trechos mais relevantes do documento que respondam à dúvida do usuário.
*   **Interface Amigável:** Painel web interativo com Modo Escuro nativo, barra de progresso e seletores dinâmicos de modelos LLM.

---

## 🛠️ Ferramentas e Infraestrutura

O projeto utiliza ferramentas modernas de engenharia de dados e infraestrutura para garantir o isolamento do ambiente e a resolução de conexões:

*   **[Python 3.14+](https://www.python.org/)**: Linguagem base utilizada para todo o ecossistema do projeto.
*   **[Docker](https://www.docker.com/)**: Utilizado para containerização e gerenciamento de serviços externos de banco de dados (como redesenho de DNS e limites de cache via BuildKit).
*   **[Git & GitHub](https://github.com/)**: Ferramentas de controle de versão aplicadas para rastreamento de ramificações (`branches`) e salvamento seguro do código.

---

## 📚 Bibliotecas Utilizadas (Python Ecosystem)

As principais dependências do projeto estão divididas por suas respectivas responsabilidades dentro da arquitetura RAG:

### 🌟 Interface Gráfica
*   `streamlit`: Framework utilizado para transformar scripts Python em uma interface web interativa e estilizada sem necessidade de HTML/CSS.

### 🧠 Framework de IA & RAG (LangChain v0.3+)
*   `langchain`: Estrutura base para a orquestração dos componentes de inteligência artificial.
*   `langchain-core`: Módulo contendo as abstrações base do ecossistema, como os templates de prompts (`ChatPromptTemplate`).
*   `langchain-openai`: Integração oficial para se conectar aos modelos da OpenAI (`ChatOpenAI` e `OpenAIEmbeddings`).
*   `langchain-text-splitters`: Responsável pelo componente `RecursiveCharacterTextSplitter`, que divide os textos de forma otimizada.
*   `langchain-community`: Pacote comunitário que fornece carregadores externos, incluindo o `PyPDFDirectoryLoader`.

### 🗄️ Banco de Dados Vetorial
*   `langchain-chroma`: Extensão para gerenciar o **ChromaDB**, o banco de dados responsável por indexar e armazenar os embeddings gerados locais.

### 🔑 utilitários e Configurações
*   `python-dotenv`: Biblioteca utilizada para carregar credenciais confidenciais (como a `OPENAI_API_KEY`) a partir de um arquivo `.env` isolado, garantindo a segurança do código.

---
g
## 🔧 Como Configurar e Rodar o Projeto

### 1. Pré-requisitos
Certifique-se de ter o Python instalado e uma chave de API válida da OpenAI com créditos disponíveis.

### 2. Clonar o Repositório e Configurar o Ambiente
```bash
# Clone o projeto
git clone [https://github.com/seu-usuario/APIrag.git](https://github.com/seu-usuario/APIrag.git)
cd APIrag

# Crie o ambiente virtual
python -m venv .venv

# Ative o ambiente virtual (Windows PowerShell)
.venv\Scripts\Activate.ps1
```
### 3. Instalar as Dependências
```bash
pip install streamlit langchain langchain-core langchain-openai langchain-text-splitters langchain-community langchain-chroma python-dotenv
```
### 4. Configurar as Variáveis de Ambiente
Crie um arquivo chamado .env na raiz do projeto
```bash
OPENAI_API_KEY=sk-proj-suachaveaqui...
```
### 5. Executar a Aplicação
Crie uma pasta chamada data/, coloque seus arquivos .pdf dentro dela e execute o comando:
```bash
streamlit run app.py
```