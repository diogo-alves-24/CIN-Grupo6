"""Inferência própria em NumPy: NEAT feedforward, NEAT recorrente e MLP.

28 entradas egocêntricas, 6 saídas: procura 0:3 e regresso 3:6. Ativação
mantida em tanh(2.5*z). A evolução, a ordenação do grafo e a recorrência são
implementadas no projeto; não se importa nenhuma biblioteca de NEAT.
"""
import math
import pickle
import random
from pathlib import Path
import numpy as np
from simulacao.config_neat import ConfiguracaoNEAT, TIPOS_REDE, VERSAO_MOTOR
from simulacao.neat_manual import GenomaNEAT, GeneNo, GeneConexao, RegistroInovacoes
from simulacao.rede_mlp import GenomaMLP
from simulacao.variantes import (INDICES_TEMPORAIS, VERSAO_ABLACAO,
                                 validar_ajuda, ajuda_genoma)

ENTRADAS = 28
SAIDAS_POR_MODO = 3
SAIDAS = 6
CHAVES_ENTRADA = tuple(-(i + 1) for i in range(ENTRADAS))
CHAVES_SAIDA = tuple(range(SAIDAS))
PASTA = Path(__file__).resolve().parent.parent
VERSOES = {'neat': 'neat_manual_v1', 'neat_recorrente': 'neat_recorrente_manual_v1',
           'mlp': 'mlp_manual_v1'}
VERSAO_GENOMA, VERSAO_MLP = VERSOES['neat'], VERSOES['mlp']
SUFIXOS = {'neat': '_neat_manual', 'neat_recorrente': '_neat_recorrente', 'mlp': '_mlp_manual'}
FICHEIROS_MODELO = {tipo: PASTA / f'melhor_genoma{sufixo}.pkl' for tipo, sufixo in SUFIXOS.items()}
FICHEIROS_CONFIG = {'neat': 'neat_config.ini', 'neat_recorrente': 'neat_recorrente_config.ini',
                    'mlp': 'mlp_config.ini'}


def sufixo_modelo(tipo_rede, ajuda_temporal='com'):
    validar_ajuda(ajuda_temporal)
    if tipo_rede not in TIPOS_REDE:
        raise ValueError(f'Tipo de rede inválido: {tipo_rede}')
    return SUFIXOS[tipo_rede] + ('_sem_ajuda' if ajuda_temporal == 'sem' else '')


def caminho_modelo(tipo_rede, ajuda_temporal='com', pasta=PASTA):
    return Path(pasta) / f'melhor_genoma{sufixo_modelo(tipo_rede, ajuda_temporal)}.pkl'


# As opções antigas continuam a selecionar os modelos com ajuda.
OPCOES_MODELO = {
    ('neat', 'com'): '--genoma',
    ('neat_recorrente', 'com'): '--genoma-recorrente',
    ('mlp', 'com'): '--genoma-mlp',
    ('neat', 'sem'): '--genoma-sem-ajuda',
    ('neat_recorrente', 'sem'): '--genoma-recorrente-sem-ajuda',
    ('mlp', 'sem'): '--genoma-mlp-sem-ajuda',
}


def adicionar_argumentos_modelos(parser):
    parser.add_argument('--pasta-modelos', type=Path, default=PASTA,
                        help='Pasta com os modelos; pode ser a saída de treinar_todas.py.')
    for (tipo, ajuda), opcao in OPCOES_MODELO.items():
        parser.add_argument(opcao, type=Path, default=None,
                            help=f'Modelo {tipo} {ajuda} ajuda; substitui o caminho da pasta.')


def caminhos_modelos(argumentos):
    return {(tipo, ajuda): (getattr(argumentos, opcao[2:].replace('-', '_'))
                            or caminho_modelo(tipo, ajuda, argumentos.pasta_modelos))
            for (tipo, ajuda), opcao in OPCOES_MODELO.items()}


def carregar_config(populacao=None, tipo_rede='neat', ajuda_temporal='com'):
    if tipo_rede not in TIPOS_REDE:
        raise ValueError(f'Tipo de rede inválido: {tipo_rede}')
    return ConfiguracaoNEAT(PASTA / FICHEIROS_CONFIG[tipo_rede], tipo_rede, populacao, ajuda_temporal)


def zerar_genoma(genoma):
    for gene in genoma.connections.values():
        gene.weight = 0.0
    for gene in genoma.nodes.values():
        gene.bias = 0.0
    return genoma


def genoma_neutro(config=None):
    config = config or carregar_config()
    cfg = config.genome_config
    genoma = GenomaMLP(0) if config.tipo_rede == 'mlp' else GenomaNEAT(0, config.tipo_rede)
    genoma.ajuda_temporal = config.ajuda_temporal
    genoma.configure_new(cfg, RegistroInovacoes(cfg.num_outputs + cfg.num_hidden), random.Random(0))
    return zerar_genoma(genoma)


def tipo_genoma(genoma):
    tipo = getattr(genoma, 'tipo_rede', None)
    if tipo not in TIPOS_REDE:
        raise ValueError('Genoma sem arquitetura reconhecida; usa carregar_genoma.')
    return tipo


def resumo_genoma(genoma):
    ocultos = sum(k >= SAIDAS for k in genoma.nodes)
    ativas = sum(c.enabled for c in genoma.connections.values())
    return f'{ocultos} nós ocultos, {ativas}/{len(genoma.connections)} conexões ativas'


def validar_genoma(genoma):
    if not isinstance(genoma, GenomaNEAT):
        raise ValueError('O ficheiro não contém um genoma do motor manual.')
    tipo_genoma(genoma)
    ajuda_genoma(genoma)
    if (genoma.num_inputs, genoma.num_outputs) != (ENTRADAS, SAIDAS):
        raise ValueError('O genoma exige sensores/saídas diferentes dos deste simulador.')
    if not set(CHAVES_SAIDA) <= set(genoma.nodes):
        raise ValueError('Faltam nós de saída no genoma.')
    for chave, no in genoma.nodes.items():
        if not isinstance(chave, int) or chave < 0 or no.key != chave:
            raise ValueError('Identificador de nó inválido.')
        if no.activation != 'tanh' or no.aggregation != 'sum':
            raise ValueError('Este executor suporta apenas tanh e sum.')
        if not all(math.isfinite(v) for v in (no.bias, no.response)):
            raise ValueError('Parâmetros neuronais não finitos.')
    inovacoes = set()
    for chave, gene in genoma.connections.items():
        if not isinstance(chave, tuple) or len(chave) != 2 or chave != gene.key:
            raise ValueError('Chave de ligação inválida.')
        origem, destino = chave
        if destino not in genoma.nodes or (origem not in genoma.nodes and origem not in CHAVES_ENTRADA):
            raise ValueError('Ligação a um nó inexistente.')
        if not math.isfinite(gene.weight) or gene.innovation in inovacoes:
            raise ValueError('Peso não finito ou inovação repetida.')
        inovacoes.add(gene.innovation)


def guardar_genoma(caminho, genoma, **extra):
    validar_genoma(genoma)
    dados = dict(extra, versao=VERSOES[tipo_genoma(genoma)],
                 motor=VERSAO_MOTOR, arquitetura=tipo_genoma(genoma), genoma=genoma,
                 ajuda_temporal=ajuda_genoma(genoma), versao_ablacao=VERSAO_ABLACAO)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + '.tmp')
    with temporario.open('wb') as f:
        pickle.dump(dados, f, protocol=pickle.HIGHEST_PROTOCOL)
    temporario.replace(caminho)


class _RegistoLegado:
    """Recebe apenas os atributos serializados dos genes da biblioteca antiga."""
    pass


class _LeitorGenoma(pickle.Unpickler):
    def find_class(self, modulo, nome):
        classes = {
            ('simulacao.neat_manual', 'GenomaNEAT'): GenomaNEAT,
            ('simulacao.neat_manual', 'GeneNo'): GeneNo,
            ('simulacao.neat_manual', 'GeneConexao'): GeneConexao,
            ('simulacao.rede_mlp', 'GenomaMLP'): GenomaMLP,
            ('neat.genome', 'DefaultGenome'): _RegistoLegado,
            ('neat.genes', 'DefaultNodeGene'): _RegistoLegado,
            ('neat.genes', 'DefaultConnectionGene'): _RegistoLegado,
        }
        if (modulo, nome) not in classes:
            raise pickle.UnpicklingError(f'Classe não suportada no modelo: {modulo}.{nome}')
        return classes[modulo, nome]


def _converter_legado(antigo, tipo):
    """Importação para inferência, sem executar/importar a biblioteca antiga.

    Conserva pesos, vieses, respostas, IDs e ligações ligadas/desligadas.
    O histórico e a origem do treino mantêm-se nos metadados. Não é retoma
    de uma população antiga nem conversão de um modelo feedforward em RNN.
    """
    novo = GenomaMLP(antigo.key) if tipo == 'mlp' else GenomaNEAT(antigo.key)
    novo.fitness = antigo.fitness
    for k, no in antigo.nodes.items():
        novo.nodes[k] = GeneNo(k, float(no.bias), float(no.response), no.activation, no.aggregation)
    for i, (k, gene) in enumerate(antigo.connections.items()):
        novo.connections[k] = GeneConexao(k, getattr(gene, 'innovation', i),
                                         float(gene.weight), bool(gene.enabled))
    return novo


def carregar_genoma(caminho, tipo_esperado=None, devolver_metadados=False, ajuda_esperada=None):
    try:
        with open(caminho, 'rb') as f:
            dados = _LeitorGenoma(f).load()
        if not isinstance(dados, dict):
            raise ValueError('Formato de modelo inválido.')
        versao = dados.get('versao')
        legado = versao in ('neatpython_v1', 'mlp_fixa_v1')
        if legado:
            tipo = 'mlp' if versao == 'mlp_fixa_v1' else 'neat'
            genoma = _converter_legado(dados['genoma'], tipo)
        elif versao in VERSOES.values():
            genoma = dados['genoma']
            tipo = tipo_genoma(genoma)
            if versao != VERSOES[tipo] or dados.get('arquitetura') != tipo:
                raise ValueError('Arquitetura e versão do modelo não correspondem.')
        else:
            raise ValueError(f'Versão de modelo desconhecida: {versao}')
        validar_genoma(genoma)
        ajuda = ajuda_genoma(genoma)
        ajuda_guardada = validar_ajuda(dados.get('ajuda_temporal', 'com'))
        if ajuda != ajuda_guardada:
            raise ValueError('A ajuda do genoma não corresponde aos metadados do modelo.')
        parametros = dados.get('parametros', {})
        if parametros.get('ajuda_temporal', ajuda) != ajuda:
            raise ValueError('A ajuda do treino não corresponde à do genoma.')
        if ajuda_esperada is not None and ajuda != validar_ajuda(ajuda_esperada):
            raise ValueError(f'O modelo foi treinado {ajuda} ajuda; esperava-se {ajuda_esperada} ajuda.')
        genoma.ajuda_temporal = ajuda
        if tipo_esperado is not None and tipo != tipo_esperado:
            raise ValueError(f'O ficheiro contém {tipo}; esperava-se {tipo_esperado}.')
        metadados = {k: v for k, v in dados.items() if k != 'genoma'}
        metadados['arquitetura'] = tipo
        metadados['ajuda_temporal'] = ajuda
        metadados['motor_inferencia'] = VERSAO_MOTOR
        metadados['importado_legado'] = legado
        if devolver_metadados:
            return genoma, metadados
        return genoma
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, pickle.UnpicklingError) as erro:
        raise ValueError(f'Não foi possível carregar {caminho}: {erro}') from erro


def _camadas_feedforward(genoma):
    """Ordenação topológica própria e seleção dos nós que chegam às saídas.

    Mantém a convenção do executor original: nós sem qualquer entrada ativa
    não são avaliados, permanecendo a zero. Isso inclui saídas desligadas.
    """
    ativas = [k for k, c in genoma.connections.items() if c.enabled]
    predecessores = {k: set() for k in genoma.nodes}
    for origem, destino in ativas:
        predecessores[destino].add(origem)
    # Valida o DAG completo, mesmo para componentes que não chegam às saídas.
    conhecidos = set(CHAVES_ENTRADA)
    restantes = set(genoma.nodes)
    while restantes:
        prontos = {n for n in restantes if predecessores[n] <= conhecidos}
        if not prontos:
            raise ValueError('O genoma feedforward contém um ciclo ativo.')
        conhecidos.update(prontos)
        restantes.difference_update(prontos)
    necessarios, pendentes = set(CHAVES_SAIDA), list(CHAVES_SAIDA)
    while pendentes:
        no = pendentes.pop()
        for origem in predecessores[no]:
            if origem >= 0 and origem not in necessarios:
                necessarios.add(origem)
                pendentes.append(origem)
    conhecidos = set(CHAVES_ENTRADA)
    camadas = []
    while True:
        camada = sorted(n for n in necessarios - conhecidos
                        if predecessores[n] and predecessores[n] <= conhecidos)
        if not camada:
            return camadas, ativas
        camadas.append(camada)
        conhecidos.update(camada)


class RedeNeuronal:
    """Feedforward sem estado persistente; pode ser partilhada pelo enxame."""
    def __init__(self, genoma):
        validar_genoma(genoma)
        self.ajuda_temporal = ajuda_genoma(genoma)
        if tipo_genoma(genoma) == 'neat_recorrente':
            raise ValueError('Um genoma recorrente exige RedeRecorrente.')
        camadas, ativas = _camadas_feedforward(genoma)
        indice = {k: i for i, k in enumerate(CHAVES_ENTRADA)}
        indice.update({k: ENTRADAS + j for j, k in enumerate(CHAVES_SAIDA)})
        for n in sorted({n for camada in camadas for n in camada} - set(indice)):
            indice[n] = len(indice)
        self.total = len(indice)
        pesos = np.zeros((self.total, self.total))
        for origem, destino in ativas:
            if origem in indice and destino in indice:
                pesos[indice[origem], indice[destino]] = genoma.connections[origem, destino].weight
        self.camadas = []
        for camada in camadas:
            colunas = np.asarray([indice[n] for n in camada], dtype=np.intp)
            vies = np.asarray([genoma.nodes[n].bias for n in camada])
            resposta = np.asarray([genoma.nodes[n].response for n in camada])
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
        if self.ajuda_temporal == 'sem':
            # A máscara vale para MLP, feedforward e recorrente, em todas as
            # utilizações (treino/avaliação/menu), sem alterar o vetor do chamador.
            dados = dados.copy()
            dados[list(INDICES_TEMPORAIS)] = 0.0
        saida = self._propagar(dados)
        inicio = SAIDAS_POR_MODO if transporta_recurso else 0
        return saida[inicio:inicio + SAIDAS_POR_MODO].copy()

    def reset(self):
        pass  # não possui memória temporal

    def nova_instancia(self):
        return self  # apenas operações sobre vetores locais a prever()


class RedeRecorrente(RedeNeuronal):
    """Atualização síncrona, uma vez por passo físico (0,05 s por omissão).

    h(t) = tanh(2.5 * (bias + response * (x(t)@W_in + h(t-1)@W_rec))).
    Todas as ligações entre nós internos/saídas usam o estado ANTERIOR.
    A memória não é partilhada, não altera os pesos e não atravessa episódios.
    """
    def __init__(self, genoma):
        validar_genoma(genoma)
        self.ajuda_temporal = ajuda_genoma(genoma)
        if tipo_genoma(genoma) != 'neat_recorrente':
            raise ValueError('RedeRecorrente exige um genoma neat_recorrente.')
        nos = sorted(genoma.nodes)
        indice = {k: i for i, k in enumerate(nos)}
        entradas = {k: i for i, k in enumerate(CHAVES_ENTRADA)}
        w_in = np.zeros((ENTRADAS, len(nos)))
        w_rec = np.zeros((len(nos), len(nos)))
        for (origem, destino), gene in genoma.connections.items():
            if not gene.enabled:
                continue
            if origem in entradas:
                w_in[entradas[origem], indice[destino]] = gene.weight
            else:
                w_rec[indice[origem], indice[destino]] = gene.weight
        bias = np.asarray([genoma.nodes[n].bias for n in nos])
        response = np.asarray([genoma.nodes[n].response for n in nos])
        self.parametros = (w_in, w_rec, bias, response)
        for matriz in self.parametros:
            matriz.setflags(write=False)
        self.reset()

    def reset(self):
        self.estado = np.zeros(len(self.parametros[2]))

    def _propagar(self, entradas):
        w_in, w_rec, bias, response = self.parametros
        self.estado = np.tanh(2.5 * (bias + response * (entradas @ w_in + self.estado @ w_rec)))
        return self.estado[:SAIDAS]

    def nova_instancia(self):
        nova = object.__new__(type(self))
        nova.parametros = self.parametros  # só parâmetros imutáveis são partilhados
        nova.ajuda_temporal = self.ajuda_temporal
        nova.reset()
        return nova


def criar_rede(genoma):
    return RedeRecorrente(genoma) if tipo_genoma(genoma) == 'neat_recorrente' else RedeNeuronal(genoma)
