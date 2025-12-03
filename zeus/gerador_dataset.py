import random
import os

def gerar_dataset_unificado():
    print("--- 🤖 Gerando Dataset Híbrido (Técnico + Conversa) ---")
    
    texto_final = ""

    # 1. Tenta carregar o conhecimento técnico (que veio do preparar_treino.py)
    if os.path.exists("dados_treino.txt"):
        with open("dados_treino.txt", "r", encoding="utf-8") as f:
            conteudo_tecnico = f.read()
        print(f"   > Conhecimento técnico carregado: {len(conteudo_tecnico)} caracteres.")
        texto_final += conteudo_tecnico + "\n\n"
    else:
        print("   ⚠️ Aviso: Nenhum conhecimento técnico encontrado. Rode 'preparar_treino.py' antes se quiser que ela saiba fatos.")

    # 2. Gera conversas sintéticas (Para ela aprender a ser educada)
    saudacoes_user = [
        "Oi", "Olá", "E aí", "Tudo bem?", "Bom dia", "Boa tarde", "Boa noite", 
        "Fala tu", "Salve", "Opa"
    ]
    
    saudacoes_ia = [
        "Olá! Como posso ajudar com tecnologia hoje?", 
        "Oi! Estou pronta para responder.", 
        "Olá! Sou sua inteligência artificial local.", 
        "Opa! Vamos aprender algo novo?",
        "Oi! Pergunte-me sobre Python ou IA."
    ]
    
    # Mistura perguntas técnicas no meio das conversas para ela aprender o padrão
    perguntas_molde = [
        ("O que é Python?", "Python é uma linguagem de programação de alto nível."),
        ("Quem é você?", "Sou uma IA criada localmente em Python."),
        ("Como você funciona?", "Uso redes neurais artificiais para processar texto."),
        ("O que é IA?", "Inteligência Artificial é a simulação de inteligência humana por máquinas.")
    ]

    linhas_dialogo = []
    
    # Gera volume de dados (aumentei para criar mais robustez)
    print("   > Gerando diálogos sintéticos...")
    for _ in range(5000):
        tipo = random.choice(['saudacao', 'pergunta_fixa'])
        
        if tipo == 'saudacao':
            p = random.choice(saudacoes_user)
            r = random.choice(saudacoes_ia)
            # Formato explícito ajuda a rede a entender turnos
            linhas_dialogo.append(f"Usuario: {p}\nIA: {r}")
            
        elif tipo == 'pergunta_fixa':
            p, r = random.choice(perguntas_molde)
            linhas_dialogo.append(f"Usuario: {p}\nIA: {r}")

    texto_conversas = "\n\n".join(linhas_dialogo)
    texto_final += texto_conversas

    # 3. Salva o arquivo final Unificado
    with open("dados_treino.txt", "w", encoding="utf-8") as f:
        f.write(texto_final)
        
    print(f"✅ Dataset Unificado Gerado! Total: {len(texto_final)} caracteres.")
    print("👉 Agora rode o 'treinamento.py' novamente para ela aprender tudo isso!")

if __name__ == "__main__":
    gerar_dataset_unificado()