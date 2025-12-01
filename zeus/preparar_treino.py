import chromadb
import os

def exportar_memoria_para_texto():
    print("--- 📂 Exportando memória do banco para arquivo de texto ---")
    
    # Conecta ao banco existente na pasta ./banco_vetorial
    client = chromadb.PersistentClient(path="./banco_vetorial")
    
    try:
        # Tenta pegar a coleção onde guardamos os estudos
        colecao = client.get_collection("conhecimento_education")
        
        # Pega TODOS os documentos
        dados = colecao.get()
        textos = dados['documents']
        
        if not textos:
            print("❌ O banco de memória está vazio! Rode o 'treinador.py' primeiro.")
            return

        # Cria/Sobrescreve o arquivo de texto
        caminho_arquivo = "dados_treino.txt"
        with open(caminho_arquivo, "w", encoding="utf-8") as f:
            # Junta todos os trechos separados por quebra de linha
            conteudo_total = "\n".join(textos)
            f.write(conteudo_total)
        
        print(f"✅ Sucesso! {len(textos)} fragmentos exportados.")
        print(f"📄 Arquivo criado: '{caminho_arquivo}' ({len(conteudo_total)} caracteres).")

    except Exception as e:
        print(f"❌ Erro ao acessar o banco: {e}")

if __name__ == "__main__":
    exportar_memoria_para_texto()