import chromadb
from chromadb.utils import embedding_functions
from crawler import CrawlerEducativo 

class MemoriaIA:
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path="./banco_vetorial")
        self.embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2" 
        )
        self.colecao = self.chroma_client.get_or_create_collection(
            name="conhecimento_education",
            embedding_function=self.embedding_func
        )

    def aprender_url(self, url):
        crawler = CrawlerEducativo()
        texto_completo = crawler.extrair_texto_url(url)

        if not texto_completo: return "Falha ao ler URL."

        # Usa o novo quebrador inteligente
        chunks = self.quebrar_texto_inteligente(texto_completo)

        ids = [f"{url}_{i}" for i in range(len(chunks))]
        metadados = [{"origem": url} for _ in range(len(chunks))]

        print(f"Guardando {len(chunks)} parágrafos completos...")
        
        self.colecao.add(documents=chunks, metadatas=metadados, ids=ids)
        return f"Aprendizado concluído: {url}"

    def quebrar_texto_inteligente(self, texto, limite=1000):
        """
        Não corta palavras no meio. Tenta agrupar parágrafos inteiros.
        """
        # 1. Divide pelos parágrafos que o Crawler criou (\n\n)
        paragrafos = texto.split('\n\n')
        chunks_finais = []
        chunk_atual = ""

        for p in paragrafos:
            p = p.strip()
            if not p: continue

            # Se juntar o parágrafo atual ainda couber no limite, junta
            if len(chunk_atual) + len(p) < limite:
                chunk_atual += p + " "
            else:
                # Se não couber, salva o que tem e começa um novo
                if chunk_atual:
                    chunks_finais.append(chunk_atual.strip())
                chunk_atual = p + " "
        
        # Não esquece de adicionar o último pedaço
        if chunk_atual:
            chunks_finais.append(chunk_atual.strip())
            
        return chunks_finais

    def recuperar_conhecimento(self, pergunta):
        resultados = self.colecao.query(query_texts=[pergunta], n_results=1)
        if resultados['documents']:
            return resultados['documents'][0]
        return []