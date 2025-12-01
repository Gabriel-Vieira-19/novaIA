import torch
import torch.nn as nn

class MinhaIAGenerativa(nn.Module):
    def __init__(self, tamanho_vocabulario, dim_embedding, dim_oculta, num_camadas=2):
        super(MinhaIAGenerativa, self).__init__()
        
        # 1. Camada de Embedding: Transforma números (índices de letras) em vetores ricos
        # Ex: A letra 'A' (índice 1) vira um vetor [0.1, -0.5, ...]
        self.embedding = nn.Embedding(tamanho_vocabulario, dim_embedding)
        
        # 2. O Cérebro (LSTM): Processa a sequência e mantém "memória" do que já foi lido
        # batch_first=True significa que a entrada é (Lotes, Texto, Características)
        self.lstm = nn.LSTM(dim_embedding, dim_oculta, num_camadas, batch_first=True)
        
        # 3. Camada de Saída (Decodificador): Transforma a memória de volta em probabilidade de letras
        self.fc = nn.Linear(dim_oculta, tamanho_vocabulario)
        
    def forward(self, x, estados_ocultos):
        # Passo 1: Converter letras em vetores
        x = self.embedding(x)
        
        # Passo 2: Passar pela LSTM (atualizando a memória interna)
        out, (h_n, c_n) = self.lstm(x, estados_ocultos)
        
        # Passo 3: Decidir qual a próxima letra (pega apenas o último passo de tempo)
        out = out.reshape(out.shape[0] * out.shape[1], out.shape[2])
        out = self.fc(out)
        
        return out, (h_n, c_n)

    def inicializar_estados(self, batch_size, device):
        # Cria a memória vazia (zerada) para começar uma frase
        weight = next(self.parameters()).data
        hidden = (weight.new(2, batch_size, 256).zero_().to(device),
                  weight.new(2, batch_size, 256).zero_().to(device)) # 2 camadas, 256 neuronios
        return hidden