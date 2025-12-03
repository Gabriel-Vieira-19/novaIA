import torch
import torch.nn as nn

class MinhaIAGenerativa(nn.Module):
    def __init__(self, tamanho_vocabulario, dim_embedding, dim_oculta, num_camadas=2):
        super(MinhaIAGenerativa, self).__init__()
        
        # O Embedding agora mapeia PALAVRAS inteiras para vetores
        self.embedding = nn.Embedding(tamanho_vocabulario, dim_embedding)
        
        self.lstm = nn.LSTM(dim_embedding, dim_oculta, num_camadas, batch_first=True)
        
        # A saída é a probabilidade da próxima PALAVRA
        self.fc = nn.Linear(dim_oculta, tamanho_vocabulario)
        
    def forward(self, x, estados_ocultos):
        x = self.embedding(x)
        out, (h_n, c_n) = self.lstm(x, estados_ocultos)
        out = out.reshape(out.shape[0] * out.shape[1], out.shape[2])
        out = self.fc(out)
        return out, (h_n, c_n)

    def inicializar_estados(self, batch_size, device):
        weight = next(self.parameters()).data
        hidden = (weight.new(2, batch_size, 256).zero_().to(device),
                  weight.new(2, batch_size, 256).zero_().to(device))
        return hidden