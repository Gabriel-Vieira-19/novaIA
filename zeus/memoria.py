import chromadb
from chromadb.utils import embedding_functions
from crawler import CrawlerEducativo # Importa seu script anterior

class MemoriaIA:
    def __init__(self):
        # 1. Configura o Banco de Dados Local (salva na pasta ./banco_vetorial)
        self.chroma_client = chromadb.PersistentClient(path="./banco_vetorial")
        
        # 2. Configura o Modelo de Embedding Local (roda no seu processador/GPU)
        # O modelo 'all-MiniLM-L6-v2' é rápido, leve e bom para testes.
        self.embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2" 
        )

        # 3. Cria ou carrega a coleção de "conhecimento"
        self.colecao = self.chroma_client.get_or_create_collection(
            name="conhecimento_education",
            embedding_function=self.embedding_func
        )

    def aprender_url(self, url):
        crawler = CrawlerEducativo()
        texto_completo = crawler.extrair_texto_url(url)

        if not texto_completo:
            return "Falha ao ler URL."

        # Estratégia: Quebrar o texto em pedaços menores (chunks)
        # IAs entendem melhor parágrafos do que livros inteiros de uma vez
        chunks = self.quebrar_texto(texto_completo, tamanho=1000)

        # Prepara os dados para inserção
        ids = [f"{url}_{i}" for i in range(len(chunks))] # IDs únicos
        metadados = [{"origem": url} for _ in range(len(chunks))]

        print(f"Processando {len(chunks)} fragmentos de conhecimento...")
        
        # Insere no banco (Isso cria os embeddings automaticamente)
        self.colecao.add(
            documents=chunks,
            metadatas=metadados,
            ids=ids
        )
        return f"Aprendizado concluído: {url}"

    def quebrar_texto(self, texto, tamanho=1000):
        # Função simples para dividir texto. Em produção, usa-se 'RecursiveCharacterTextSplitter'
        return [texto[i:i+tamanho] for i in range(0, len(texto), tamanho)]

    def recuperar_conhecimento(self, pergunta):
        # Busca os 2 trechos mais relevantes para a pergunta
        resultados = self.colecao.query(
            query_texts=[pergunta],
            n_results=2
        )
        return resultados['documents'][0]

# --- Execução de Treinamento ---
if __name__ == "__main__":
    ia = MemoriaIA()
    
    # 1. Fase de Aprendizado
    print(ia.aprender_url("https://pt.wikipedia.org/wiki/Aprendizado_de_máquina"))
    
    # 2. Fase de Teste (Ver se ela lembra)
    pergunta = "O que é aprendizado de máquina?"
    print(f"\nPergunta: {pergunta}")
    
    resposta_memoria = ia.recuperar_conhecimento(pergunta)
    print("\n--- O que a IA recuperou da memória ---")
    for trecho in resposta_memoria:
        print(f"> {trecho}...")