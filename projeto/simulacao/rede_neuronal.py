"""Rede neuronal do controlador, com topologia evoluída pela biblioteca neat-python.

Um único genoma com 28 entradas locais e 6 saídas:
  * saídas 0-2 -> comandos usados na PROCURA (sem recurso);
  * saídas 3-5 -> comandos usados no REGRESSO (com recurso).
Cada grupo de 3 saídas = correção lateral, correção frontal, ajuste de velocidade.

A evolução é feita pela neat-python (ver treinar.py e neat_config.ini). Aqui só
se converte o genoma numa rede NumPy rápida: a `FeedForwardNetwork` da
biblioteca é Python puro e seria o gargalo da simulação (milhares de decisões
por segundo simulado). A conversão reproduz exatamente a sua aritmética
(ativação tanh(2.5 z) da neat-python) e é verificada em testar_neat.py.

O genoma neutro (pesos e viéses a zero) produz saídas nulas e reproduz o
controlador Combinado.
"""
import pickle
from pathlib import Path
import numpy as np
import neat
from neat.graphs import feed_forward_layers

VERSAO_GENOMA = 'neatpython_v1'
ENTRADAS = 28
SAIDAS_POR_MODO = 3
SAIDAS = 2 * SAIDAS_POR_MODO
# Convenção da neat-python: entradas = chaves -1..-N; saídas = chaves 0..M-1.
CHAVES_ENTRADA = tuple(-(i + 1) for i in range(ENTRADAS))
CHAVES_SAIDA = tuple(range(SAIDAS))
FICHEIRO_CONFIG = Path(__file__).resolve().parent.parent / 'neat_config.ini'


def carregar_config(populacao=None):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         str(FICHEIRO_CONFIG))
    if populacao is not None:
        config.pop_size = int(populacao)
    return config


def zerar_genoma(genoma):
    """Põe pesos e viéses a zero: o genoma passa a reproduzir o Combinado."""
    for cg in genoma.connections.values():
        cg.weight = 0.0
    for ng in genoma.nodes.values():
        ng.bias = 0.0
    return genoma


def genoma_neutro(config=None):
    config = config or carregar_config()
    config.genome_config.innovation_tracker = neat.InnovationTracker()
    genoma = config.genome_type(0)
    genoma.configure_new(config.genome_config)
    return zerar_genoma(genoma)


def resumo_genoma(genoma):
    ocultos = sum(1 for k in genoma.nodes if k >= SAIDAS)
    ativas = sum(1 for c in genoma.connections.values() if c.enabled)
    return f'{ocultos} nós ocultos, {ativas}/{len(genoma.connections)} conexões ativas'


def guardar_genoma(caminho, genoma, **extra):
    with open(caminho, 'wb') as f:
        pickle.dump({'versao': VERSAO_GENOMA, 'genoma': genoma, **extra}, f)


def carregar_genoma(caminho):
    """Lê um genoma guardado. Levanta ValueError se o ficheiro for incompatível."""
    try:
        with open(caminho, 'rb') as f:
            dados = pickle.load(f)
    except Exception as erro:
        raise ValueError(f'Ficheiro de genoma ilegível ({erro}). '
                         'Volta a executar treinar.py.') from erro
    if not isinstance(dados, dict) or dados.get('versao') != VERSAO_GENOMA:
        versao = dados.get('versao') if isinstance(dados, dict) else None
        raise ValueError(f'Genoma incompatível (versão "{versao}", esperada '
                         f'"{VERSAO_GENOMA}"). Volta a executar treinar.py.')
    return dados['genoma']


class RedeNeuronal:
    """Rede feedforward NumPy equivalente à FeedForwardNetwork da neat-python."""

    def __init__(self, genoma):
        if not hasattr(genoma, 'nodes') or not hasattr(genoma, 'connections'):
            raise TypeError('RedeNeuronal espera um genoma da neat-python '
                            '(ver simulacao.rede_neuronal.carregar_genoma).')
        ativas = [k for k, cg in genoma.connections.items() if cg.enabled]
        camadas, _ = feed_forward_layers(CHAVES_ENTRADA, CHAVES_SAIDA, ativas)
        indice = {k: i for i, k in enumerate(CHAVES_ENTRADA)}
        for j, k in enumerate(CHAVES_SAIDA):
            indice[k] = ENTRADAS + j
        for n in sorted({n for camada in camadas for n in camada} - set(indice)):
            indice[n] = len(indice)
        total = len(indice)
        pesos = np.zeros((total, total))
        for (origem, destino) in ativas:
            if origem in indice and destino in indice:
                pesos[indice[origem], indice[destino]] += genoma.connections[(origem, destino)].weight
        self.total = total
        self.camadas = []
        for camada in camadas:
            nos = sorted(camada)
            colunas = np.asarray([indice[n] for n in nos], dtype=np.intp)
            vies = np.asarray([genoma.nodes[n].bias for n in nos])
            resposta = np.asarray([genoma.nodes[n].response for n in nos])
            self.camadas.append((colunas, np.ascontiguousarray(pesos[:, colunas]), vies, resposta))

    def _propagar(self, entradas):
        a = np.zeros(self.total)
        a[:ENTRADAS] = entradas
        for colunas, pesos, vies, resposta in self.camadas:
            a[colunas] = np.tanh(2.5 * (vies + resposta * (a @ pesos)))
        return a[ENTRADAS:ENTRADAS + SAIDAS]

    def prever(self, entradas, transporta_recurso=False):
        dados = np.asarray(entradas, dtype=float)
        if dados.shape != (ENTRADAS,):
            raise ValueError(f'Esperadas {ENTRADAS} entradas, recebidas {dados.shape}.')
        saida = self._propagar(dados)
        return saida[SAIDAS_POR_MODO:].copy() if transporta_recurso else saida[:SAIDAS_POR_MODO].copy()
