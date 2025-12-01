import torch
import torch.nn as nn
import numpy as np
from meu_modelo import MinhaIAGenerativa
import os

# --- Configurações de Treino ---
ARQUIVO_TREINO = "dados_treino.txt"
SEQ_LEN = 100      # Tamanho da frase que ela lê por vez
BATCH_SIZE = 32    # Quantas frases processa ao mesmo tempo
EPOCHS = 10000       # Quantas vezes ela vai reler o texto todo (quanto mais, mais inteligente)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def carregar_dados(arquivo):
    print("Processando texto...")
    with open(arquivo, 'r', encoding='utf-8') as f:
        texto = f.read()
    
    # Cria o "alfabeto" que a IA conhece
    chars = tuple(sorted(set(texto))) 
    int2char = dict(enumerate(chars))
    char2int = {ch: ii for ii, ch in int2char.items()}
    encoded = np.array([char2int[ch] for ch in texto])
    
    return chars, int2char, char2int, encoded

def treinar():
    if not os.path.exists(ARQUIVO_TREINO):
        print(f"ERRO: Arquivo '{ARQUIVO_TREINO}' não existe. Rode 'preparar_treino.py' antes!")
        return

    print(f"--- 🧠 Iniciando Treinamento Neural no: {DEVICE} ---")
    
    chars, int2char, char2int, encoded = carregar_dados(ARQUIVO_TREINO)
    print(f"Vocabulário aprendido: {len(chars)} caracteres únicos.")
    
    # Inicializa a Rede Neural (do arquivo meu_modelo.py)
    modelo = MinhaIAGenerativa(len(chars), 128, 256).to(DEVICE)
    optimizer = torch.optim.Adam(modelo.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    
    modelo.train()
    
    print(f"Treinando por {EPOCHS} épocas... (Isso pode demorar)")
    
    for epoch in range(EPOCHS):
        # Pega pedaços aleatórios do texto para treinar
        try:
            idx_inicio = np.random.randint(0, len(encoded) - SEQ_LEN - 1, BATCH_SIZE)
        except ValueError:
            print("⚠️ Texto muito curto! Use o treinador.py para ler mais sites primeiro.")
            return

        input_batch = np.zeros((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        target_batch = np.zeros((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        
        for i, idx in enumerate(idx_inicio):
            input_batch[i] = encoded[idx:idx+SEQ_LEN]
            target_batch[i] = encoded[idx+1:idx+SEQ_LEN+1] # Prevê a próxima letra
            
        inputs = torch.from_numpy(input_batch).to(DEVICE)
        targets = torch.from_numpy(target_batch).to(DEVICE)
        
        # Zera a memória da LSTM para o novo lote
        h = modelo.inicializar_estados(BATCH_SIZE, DEVICE)
        h = tuple([each.data for each in h])
        
        modelo.zero_grad()
        output, h = modelo(inputs, h)
        
        loss = criterion(output, targets.view(-1))
        loss.backward()
        optimizer.step()
        
        # Mostra o progresso a cada 20 épocas
        if epoch % 20 == 0:
            print(f"Época {epoch}/{EPOCHS} | Erro: {loss.item():.4f}")

    print("--- ✅ Treinamento Concluído! ---")
    
    # Salva o cérebro treinado
    checkpoint = {
        'model_state': modelo.state_dict(),
        'int2char': int2char,
        'char2int': char2int
    }
    torch.save(checkpoint, 'minha_ia.pth')
    print("Arquivo 'minha_ia.pth' salvo com sucesso!")

if __name__ == "__main__":
    treinar()