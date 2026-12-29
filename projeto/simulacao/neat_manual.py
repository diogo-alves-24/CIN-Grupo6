"""Genes e operadores NEAT próprios, apenas com a biblioteca padrão.

Codificação direta; marcações históricas globais por população; mutação de
pesos/vieses e estrutura; cruzamento por inovação; distância para especiação.
População e inferência: evolucao.py e rede_neuronal.py. Esta implementação
não pretende reproduzir bit a bit a evolução da biblioteca neat-python.
"""
import copy
from dataclasses import dataclass
from simulacao.variantes import ajuda_genoma


@dataclass
class GeneNo:
    key: int
    bias: float = 0.0
    response: float = 1.0
    activation: str = 'tanh'
    aggregation: str = 'sum'


@dataclass
class GeneConexao:
    key: tuple
    innovation: int
    weight: float = 0.0
    enabled: bool = True


class RegistroInovacoes:
    """Registo persistente durante todo o treino, partilhado pela população.

Dividir a mesma inovação reutiliza o nó e as duas novas ligações.
Os IDs iniciais ocultos também são comuns, indispensável para a MLP fixa.
"""
    def __init__(self, primeiro_no):
        self.proximo_no = primeiro_no
        self.proxima_inovacao = 0
        self.ligacoes = {}
        self.divisoes = {}

    def ligacao(self, origem, destino):
        chave = (origem, destino)
        if chave not in self.ligacoes:
            self.ligacoes[chave] = self.proxima_inovacao
            self.proxima_inovacao += 1
        return self.ligacoes[chave]

    def dividir(self, conexao):
        if conexao.innovation not in self.divisoes:
            no = self.proximo_no
            self.proximo_no += 1
            origem, destino = conexao.key
            self.divisoes[conexao.innovation] = (
                no, self.ligacao(origem, no), self.ligacao(no, destino))
        return self.divisoes[conexao.innovation]


def cria_ciclo(ligacoes, origem, destino):
    """A aresta origem -> destino fecha um caminho destino -> origem?"""
    if origem == destino:
        return True
    sucessores = {}
    for a, b in ligacoes:
        sucessores.setdefault(a, []).append(b)
    pendentes, vistos = [destino], set()
    while pendentes:
        atual = pendentes.pop()
        if atual == origem:
            return True
        if atual not in vistos:
            vistos.add(atual)
            pendentes.extend(sucessores.get(atual, ()))
    return False


def _limitar(valor, cfg, prefixo):
    return max(getattr(cfg, prefixo + '_min_value'),
               min(getattr(cfg, prefixo + '_max_value'), valor))


def _iniciar_valor(cfg, prefixo, rng):
    return _limitar(rng.gauss(getattr(cfg, prefixo + '_init_mean'),
                             getattr(cfg, prefixo + '_init_stdev')), cfg, prefixo)


def _mutar_valor(valor, cfg, prefixo, rng):
    sorteio = rng.random()
    taxa = getattr(cfg, prefixo + '_mutate_rate')
    if sorteio < taxa:
        valor += rng.gauss(0.0, getattr(cfg, prefixo + '_mutate_power'))
    elif sorteio < taxa + getattr(cfg, prefixo + '_replace_rate'):
        return _iniciar_valor(cfg, prefixo, rng)
    return _limitar(valor, cfg, prefixo)


class GenomaNEAT:
    def __init__(self, key, tipo_rede='neat', num_inputs=28, num_outputs=6):
        self.key = key
        self.tipo_rede = tipo_rede
        self.ajuda_temporal = 'com'
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.nodes = {}
        self.connections = {}
        self.fitness = None

    def configure_new(self, cfg, inovacoes, rng):
        self.num_inputs, self.num_outputs = cfg.num_inputs, cfg.num_outputs
        self.nodes = {k: GeneNo(k, bias=_iniciar_valor(cfg, 'bias', rng))
                      for k in range(cfg.num_outputs + cfg.num_hidden)}
        self.connections = {}
        ocultos = list(range(cfg.num_outputs, cfg.num_outputs + cfg.num_hidden))
        entradas, saidas = cfg.input_keys, cfg.output_keys
        arestas = []
        if cfg.initial_connection != 'unconnected':
            if ocultos:
                arestas.extend((i, h) for i in entradas for h in ocultos)
                arestas.extend((h, o) for h in ocultos for o in saidas)
            if not ocultos or cfg.initial_connection == 'full_direct':
                arestas.extend((i, o) for i in entradas for o in saidas)
            if not cfg.feed_forward:
                # Memória disponível desde o início com pesos pequenos.
                arestas.extend((k, k) for k in self.nodes)
        for chave in arestas:
            self.connections[chave] = GeneConexao(
                chave, inovacoes.ligacao(*chave),
                _iniciar_valor(cfg, 'weight', rng), cfg.enabled_default)

    def copiar(self, nova_chave=None):
        filho = copy.deepcopy(self)
        if nova_chave is not None:
            filho.key, filho.fitness = nova_chave, None
        return filho

    def _pode_ativar(self, chave, cfg):
        if not cfg.feed_forward:
            return True
        ativas = [c.key for c in self.connections.values()
                  if c.enabled and c.key != chave]
        return not cria_ciclo(ativas, *chave)

    def adicionar_conexao(self, cfg, inovacoes, rng):
        origens = list(cfg.input_keys) + sorted(self.nodes)
        destinos = sorted(self.nodes)
        for _ in range(40):
            chave = (rng.choice(origens), rng.choice(destinos))
            existente = self.connections.get(chave)
            if existente is not None and existente.enabled:
                continue
            if not self._pode_ativar(chave, cfg):
                continue
            if existente is not None:
                existente.enabled = True
            else:
                self.connections[chave] = GeneConexao(
                    chave, inovacoes.ligacao(*chave), _iniciar_valor(cfg, 'weight', rng))
            return

    def adicionar_no(self, cfg, inovacoes, rng):
        candidatas = [c for c in self.connections.values() if c.enabled]
        if not candidatas:
            return
        antiga = rng.choice(candidatas)
        no, inovacao_1, inovacao_2 = inovacoes.dividir(antiga)
        if no in self.nodes:
            return
        origem, destino = antiga.key
        antiga.enabled = False
        self.nodes[no] = GeneNo(no)
        self.connections[(origem, no)] = GeneConexao((origem, no), inovacao_1, 1.0)
        self.connections[(no, destino)] = GeneConexao((no, destino), inovacao_2, antiga.weight)

    def mutar(self, cfg, inovacoes, rng):
        for gene in self.nodes.values():
            gene.bias = _mutar_valor(gene.bias, cfg, 'bias', rng)
        for gene in self.connections.values():
            gene.weight = _mutar_valor(gene.weight, cfg, 'weight', rng)
            if self.tipo_rede != 'mlp' and rng.random() < cfg.enabled_mutate_rate:
                if gene.enabled:
                    gene.enabled = False
                elif self._pode_ativar(gene.key, cfg):
                    gene.enabled = True
        if self.tipo_rede == 'mlp':
            return
        # Eventos independentes: podem ocorrer várias alterações no descendente.
        if rng.random() < cfg.node_add_prob:
            self.adicionar_no(cfg, inovacoes, rng)
        if rng.random() < cfg.conn_add_prob:
            self.adicionar_conexao(cfg, inovacoes, rng)
        if rng.random() < cfg.conn_delete_prob and self.connections:
            del self.connections[rng.choice(list(self.connections))]
        if rng.random() < cfg.node_delete_prob:
            ocultos = sorted(set(self.nodes) - set(cfg.output_keys))
            if ocultos:
                no = rng.choice(ocultos)
                del self.nodes[no]
                self.connections = {k: c for k, c in self.connections.items() if no not in k}

    @classmethod
    def cruzar(cls, pai, mae, chave, cfg, reproducao, rng):
        """Alinha por inovação; exclusivos vêm do mais apto, ou de ambos no empate.

No empate cada gene exclusivo tem probabilidade 1/2 de ser herdado. No caso
feedforward a união não pode ativar um ciclo, mesmo que os pais sejam DAGs.
"""
        if pai.tipo_rede != mae.tipo_rede:
            raise ValueError('Não se cruzam arquiteturas diferentes.')
        if ajuda_genoma(pai) != ajuda_genoma(mae):
            raise ValueError('Não se cruzam genomas com variantes de ajuda diferentes.')
        if pai.fitness < mae.fitness:
            pai, mae = mae, pai
        empate = pai.fitness == mae.fitness
        filho = type(pai)(chave)
        filho.tipo_rede = pai.tipo_rede
        filho.ajuda_temporal = ajuda_genoma(pai)
        filho.num_inputs, filho.num_outputs = pai.num_inputs, pai.num_outputs
        a = {c.innovation: c for c in pai.connections.values()}
        b = {c.innovation: c for c in mae.connections.values()}
        for inovacao in sorted(set(a) | set(b)):
            if inovacao in a and inovacao in b:
                if a[inovacao].key != b[inovacao].key:
                    raise ValueError('Uma inovação identifica ligações diferentes.')
                gene = copy.deepcopy(rng.choice((a[inovacao], b[inovacao])))
                if not (a[inovacao].enabled and b[inovacao].enabled):
                    gene.enabled = rng.random() >= reproducao.disabled_inheritance_prob
            else:
                if not empate and inovacao not in a:
                    continue
                if empate and rng.random() < 0.5:
                    continue
                gene = copy.deepcopy(a[inovacao] if inovacao in a else b[inovacao])
            if gene.enabled and cfg.feed_forward and not filho._pode_ativar(gene.key, cfg):
                gene.enabled = False
            filho.connections[gene.key] = gene
        nos = set(pai.nodes) | set(cfg.output_keys)
        if empate:
            nos.update(mae.nodes)
        for origem, destino in filho.connections:
            if origem >= 0:
                nos.add(origem)
            nos.add(destino)
        for no in sorted(nos):
            candidatos = [g.nodes[no] for g in (pai, mae) if no in g.nodes]
            filho.nodes[no] = copy.deepcopy(rng.choice(candidatos))
        return filho

    def distancia(self, outro, cfg):
        """cE*E/N + cD*D/N + cW*(diferença de pesos/ativação e de vieses).

E/D contam ligações por inovação, incluindo desligadas. N é o maior número
de ligações (mínimo 1). O termo paramétrico usa médias nos genes homólogos.
"""
        a = {c.innovation: c for c in self.connections.values()}
        b = {c.innovation: c for c in outro.connections.values()}
        comuns = set(a) & set(b)
        max_a, max_b = max(a, default=-1), max(b, default=-1)
        excesso = sum(i > max_b for i in set(a) - set(b))
        excesso += sum(i > max_a for i in set(b) - set(a))
        disjuntos = len(set(a) ^ set(b)) - excesso
        pesos = sum(abs(a[i].weight - b[i].weight)
                    + float(a[i].enabled != b[i].enabled) for i in sorted(comuns)) / max(1, len(comuns))
        nos_comuns = set(self.nodes) & set(outro.nodes)
        vieses = sum(abs(self.nodes[k].bias - outro.nodes[k].bias)
                     for k in sorted(nos_comuns)) / max(1, len(nos_comuns))
        n = max(1, len(a), len(b))
        return (cfg.compatibility_excess_coefficient * excesso / n
                + cfg.compatibility_disjoint_coefficient * disjuntos / n
                + cfg.compatibility_weight_coefficient * (pesos + vieses))
