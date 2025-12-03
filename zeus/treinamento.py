import torch
import torch.nn as nn
import numpy as np
from meu_modelo import MinhaIAGenerativa
import os
import re
from collections import Counter

# --- Configurações ---
ARQUIVO_TREINO = "dados_treino.txt"
SEQ_LEN = 20       # Agora são 20 PALAVRAS por vez (não letras)
BATCH_SIZE = 32
EPOCHS = 200      # Menos épocas são necessárias em Word-Level
VOCAB_SIZE = 5000  # Limite de palavras que ela conhece (as mais usadas)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def tokenizar_texto(texto):
    # Separa pontuação de palavras para não "colar" (ex: "olá!" vira "olá", "!")
    texto = texto.lower()
    return re.findall(r"\w+|[^\w\s]", texto, re.UNICODE)

def carregar_dados_word_level(arquivo):
    print("--- 📚 Processando texto por PALAVRAS (Word-Level) ---")
    with open(arquivo, 'r', encoding='utf-8') as f:
        texto = f.read()
    
    tokens = tokenizar_texto(texto)
    print(f"Total de palavras no texto: {len(tokens)}")
    
    # Conta as palavras mais frequentes
    contagem = Counter(tokens)
    # Pega as N mais comuns
    vocabulario = sorted(contagem, key=contagem.get, reverse=True)[:VOCAB_SIZE]
    
    # Adiciona tokens especiais
    if "<UNK>" not in vocabulario: vocabulario.append("<UNK>") # Palavra desconhecida
    if "<PAD>" not in vocabulario: vocabulario.append("<PAD>") # Espaço vazio
    
    # Cria mapas
    word2int = {w: i for i, w in enumerate(vocabulario)}
    int2word = {i: w for i, w in enumerate(vocabulario)}
    
    # Codifica o texto inteiro
    encoded = []
    unk_count = 0
    for token in tokens:
        if token in word2int:
            encoded.append(word2int[token])
        else:
            encoded.append(word2int["<UNK>"])
            unk_count += 1
            
    print(f"Vocabulário aprendido: {len(vocabulario)} palavras únicas.")
    print(f"Palavras desconhecidas (<UNK>): {unk_count}")
    
    return vocabulario, word2int, int2word, np.array(encoded)

def treinar():
    if not os.path.exists(ARQUIVO_TREINO):
        print(f"ERRO: {ARQUIVO_TREINO} não existe.")
        return

    vocab, word2int, int2word, encoded = carregar_dados_word_level(ARQUIVO_TREINO)
    
    # Ajuste de segurança para texto pequeno
    if len(encoded) <= SEQ_LEN + 1:
        print("⚠️ Texto muito curto para treinar!")
        return

    modelo = MinhaIAGenerativa(len(vocab), 128, 256).to(DEVICE)
    optimizer = torch.optim.Adam(modelo.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    
    modelo.train()
    print(f"Iniciando treino no dispositivo: {DEVICE}")
    
    for epoch in range(EPOCHS):
        # Gera batch aleatório
        try:
            idx_inicio = np.random.randint(0, len(encoded) - SEQ_LEN - 1, BATCH_SIZE)
        except:
            continue # Pula se der erro de índice
            
        input_batch = np.zeros((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        target_batch = np.zeros((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        
        for i, idx in enumerate(idx_inicio):
            input_batch[i] = encoded[idx:idx+SEQ_LEN]
            target_batch[i] = encoded[idx+1:idx+SEQ_LEN+1]
            
        inputs = torch.from_numpy(input_batch).to(DEVICE)
        targets = torch.from_numpy(target_batch).to(DEVICE)
        
        h = modelo.inicializar_estados(BATCH_SIZE, DEVICE)
        h = tuple([each.data for each in h])
        
        modelo.zero_grad()
        output, h = modelo(inputs, h)
        
        loss = criterion(output, targets.view(-1))
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Época {epoch}/{EPOCHS} | Erro: {loss.item():.4f}")

    print("--- ✅ Treinamento Word-Level Concluído! ---")
    
    checkpoint = {
        'model_state': modelo.state_dict(),
        'word2int': word2int,
        'int2word': int2word,
        'vocab_size': len(vocab)
    }
    torch.save(checkpoint, 'minha_ia.pth')
    print("Cérebro salvo em 'minha_ia.pth'")

if __name__ == "__main__":
    treinar()