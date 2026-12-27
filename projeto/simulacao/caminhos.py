"""Localização dos ficheiros de treino e dos resultados do projeto."""
from datetime import datetime
from pathlib import Path

from simulacao.config_neat import TIPOS_REDE
from simulacao.variantes import validar_ajuda

PROJETO = Path(__file__).resolve().parent.parent
MODELOS = PROJETO / 'modelos'
CONFIGURACOES = PROJETO / 'configuracoes'
RESULTADOS = PROJETO / 'resultados'
FICHEIROS_CONFIG = {tipo: f'{tipo}_config.ini' for tipo in TIPOS_REDE}


def pasta_variante(tipo_rede, ajuda_temporal='com', pasta=MODELOS):
    """Caminho partilhado pelo treino individual, treino em lote e inferência."""
    if tipo_rede not in TIPOS_REDE:
        raise ValueError(f'Tipo de rede inválido: {tipo_rede}')
    validar_ajuda(ajuda_temporal)
    return Path(pasta) / tipo_rede / f'{ajuda_temporal}_ajuda'


def caminho_modelo(tipo_rede, ajuda_temporal='com', pasta=MODELOS):
    """Procura primeiro o modelo organizado e aceita lotes antigos por opção."""
    atual = pasta_variante(tipo_rede, ajuda_temporal, pasta) / 'genoma.pkl'
    if atual.is_file():
        return atual
    antigos = {'neat': 'neat_manual', 'mlp': 'mlp_manual',
               'neat_recorrente': 'neat_recorrente'}
    sufixo = '_sem_ajuda' if ajuda_temporal == 'sem' else ''
    anterior = Path(pasta) / f'melhor_genoma_{antigos[tipo_rede]}{sufixo}.pkl'
    return anterior if anterior.is_file() else atual


def nova_pasta(base, prefixo):
    """Escolhe uma pasta livre sem substituir resultados anteriores."""
    nome = f'{prefixo}_{datetime.now():%Y%m%d_%H%M%S}'
    caminho = Path(base) / nome
    i = 1
    while caminho.exists():
        caminho = Path(base) / f'{nome}_{i}'
        i += 1
    return caminho


def caminho_registado(ficheiro):
    """Usa caminhos relativos ao projeto nos registos de novas avaliações."""
    ficheiro = Path(ficheiro).resolve()
    if ficheiro.is_relative_to(PROJETO):
        return ficheiro.relative_to(PROJETO).as_posix()
    return str(ficheiro)
