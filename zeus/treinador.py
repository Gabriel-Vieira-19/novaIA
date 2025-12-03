from crawler import CrawlerEducativo
from memoria import MemoriaIA
import time

# Lista de URLs para aprender
URLS_PARA_APRENDER = [
    "https://pt.wikipedia.org/wiki/Inteligência_artificial",
    "https://pt.wikipedia.org/wiki/Aprendizado_de_máquina",
    "https://pt.wikipedia.org/wiki/Python_(linguagem_de_programação)",
    "https://pt.wikipedia.org/wiki/Rede_neural_artificial",
    "https://pt.wikipedia.org/wiki/Processamento_de_linguagem_natural"
]

def iniciar_treinamento():
    print("--- 🚜 INICIANDO COLETA DE CONHECIMENTO ---")
    cerebro = MemoriaIA()
    olhos = CrawlerEducativo()
    
    total = len(URLS_PARA_APRENDER)
    
    for i, url in enumerate(URLS_PARA_APRENDER):
        print(f"\n[{i+1}/{total}] Processando: {url}")
        texto = olhos.extrair_texto_url(url)
        
        if texto:
            # --- CORREÇÃO AQUI: Usando o nome correto da função ---
            chunks = cerebro.quebrar_texto_inteligente(texto)
            
            ids_unicos = [f"doc_{i}_{idx}" for idx in range(len(chunks))]
            metadados = [{"origem": url} for _ in range(len(chunks))]
            
            cerebro.colecao.add(documents=chunks, metadatas=metadados, ids=ids_unicos)
            print(f"   > 💾 Guardado: {len(chunks)} blocos.")
        else:
            print("   > ❌ Falha ao ler site.")
            
        time.sleep(1)

    print("\n--- ✅ PROCESSO CONCLUÍDO ---")

if __name__ == "__main__":
    iniciar_treinamento()