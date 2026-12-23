"""Configuração do motor NEAT próprio, sem dependência de neat-python.

Conserva os nomes das secções INI para facilitar a leitura dos parâmetros
antigos. A implementação suporta tanh, soma e as ligações iniciais indicadas
abaixo; opções não implementadas são rejeitadas, nunca ignoradas.
"""
import configparser
import math
from dataclasses import dataclass, fields
from pathlib import Path
from simulacao.variantes import validar_ajuda

TIPOS_REDE = ('neat', 'neat_recorrente', 'mlp')
VERSAO_MOTOR = 'neat_manual_v1'


@dataclass
class ParametrosGenoma:
    num_inputs: int = 28
    num_outputs: int = 6
    num_hidden: int = 0
    feed_forward: bool = True
    initial_connection: str = 'full_direct'
    conn_add_prob: float = 0.15
    conn_delete_prob: float = 0.0
    node_add_prob: float = 0.05
    node_delete_prob: float = 0.0
    enabled_default: bool = True
    enabled_mutate_rate: float = 0.01
    activation_default: str = 'tanh'
    aggregation_default: str = 'sum'
    bias_init_mean: float = 0.0
    bias_init_stdev: float = 0.05
    bias_min_value: float = -3.0
    bias_max_value: float = 3.0
    bias_mutate_power: float = 0.10
    bias_mutate_rate: float = 0.15
    bias_replace_rate: float = 0.02
    weight_init_mean: float = 0.0
    weight_init_stdev: float = 0.05
    weight_min_value: float = -3.0
    weight_max_value: float = 3.0
    weight_mutate_power: float = 0.10
    weight_mutate_rate: float = 0.15
    weight_replace_rate: float = 0.02
    compatibility_excess_coefficient: float = 1.0
    compatibility_disjoint_coefficient: float = 1.0
    compatibility_weight_coefficient: float = 0.4

    @property
    def input_keys(self):
        return tuple(-(i + 1) for i in range(self.num_inputs))

    @property
    def output_keys(self):
        return tuple(range(self.num_outputs))


@dataclass
class ParametrosEspecies:
    compatibility_threshold: float = 0.15
    target_species: int = 5
    threshold_decrease: float = 1.10
    threshold_increase: float = 1.60
    threshold_min: float = 0.001
    threshold_max: float = 10.0


@dataclass
class ParametrosEstagnacao:
    max_stagnation: int = 15
    species_elitism: int = 2


@dataclass
class ParametrosReproducao:
    elitism: int = 1
    survival_threshold: float = 0.30
    min_species_size: int = 1
    crossover_rate: float = 0.75
    disabled_inheritance_prob: float = 0.75


@dataclass
class ParametrosPopulacao:
    pop_size: int = 50
    fitness_threshold: float = 1e12
    no_fitness_termination: bool = True


def _ler_secao(parser, nome, classe):
    if nome not in parser:
        raise ValueError(f'Falta a secção [{nome}] na configuração.')
    secao = parser[nome]
    permitidos = {f.name for f in fields(classe)}
    desconhecidos = set(secao) - permitidos
    if desconhecidos:
        raise ValueError(f'Opções não suportadas em [{nome}]: {sorted(desconhecidos)}')
    valores = {}
    for campo in fields(classe):
        if campo.name not in secao:
            continue
        if campo.type is bool:
            valor = secao.getboolean(campo.name)
        else:
            valor = campo.type(secao[campo.name])
        if isinstance(valor, float) and not math.isfinite(valor):
            raise ValueError(f'{campo.name} tem de ser finito.')
        valores[campo.name] = valor
    return classe(**valores)


class ConfiguracaoNEAT:
    def __init__(self, ficheiro, tipo_rede='neat', populacao=None, ajuda_temporal='com'):
        if tipo_rede not in TIPOS_REDE:
            raise ValueError(f'Tipo de rede inválido: {tipo_rede}')
        self.tipo_rede = tipo_rede
        self.ajuda_temporal = validar_ajuda(ajuda_temporal)
        parser = configparser.ConfigParser(interpolation=None)
        with Path(ficheiro).open(encoding='utf-8') as f:
            parser.read_file(f)
        secao_genoma = 'GenomaMLP' if tipo_rede == 'mlp' else 'DefaultGenome'
        self.genome_config = _ler_secao(parser, secao_genoma, ParametrosGenoma)
        self.species_set_config = _ler_secao(parser, 'DefaultSpeciesSet', ParametrosEspecies)
        self.stagnation_config = _ler_secao(parser, 'DefaultStagnation', ParametrosEstagnacao)
        self.reproduction_config = _ler_secao(parser, 'DefaultReproduction', ParametrosReproducao)
        self.population_config = _ler_secao(parser, 'NEAT', ParametrosPopulacao)
        if populacao is not None:
            self.population_config.pop_size = int(populacao)
        self.validar()

    @property
    def pop_size(self):
        return self.population_config.pop_size

    def validar(self):
        g = self.genome_config
        s = self.species_set_config
        r = self.reproduction_config
        t = self.stagnation_config
        if self.pop_size < 4:
            raise ValueError('População mínima: 4.')
        if (g.num_inputs, g.num_outputs) != (28, 6) or g.num_hidden < 0:
            raise ValueError('O controlador exige 28 entradas, 6 saídas e num_hidden >= 0.')
        if g.feed_forward != (self.tipo_rede != 'neat_recorrente'):
            raise ValueError('feed_forward deve ser False apenas para neat_recorrente.')
        if g.activation_default != 'tanh' or g.aggregation_default != 'sum':
            raise ValueError('Este motor implementa ativação tanh e agregação sum.')
        if g.initial_connection not in ('full_direct', 'full_nodirect', 'unconnected'):
            raise ValueError('initial_connection deve ser full_direct, full_nodirect ou unconnected.')
        for nome in ('conn_add_prob', 'conn_delete_prob', 'node_add_prob',
                     'node_delete_prob', 'enabled_mutate_rate', 'bias_mutate_rate',
                     'bias_replace_rate', 'weight_mutate_rate', 'weight_replace_rate'):
            if not 0 <= getattr(g, nome) <= 1:
                raise ValueError(f'{nome} deve pertencer a [0, 1].')
        for prefixo in ('bias', 'weight'):
            if getattr(g, prefixo + '_mutate_rate') + getattr(g, prefixo + '_replace_rate') > 1:
                raise ValueError(f'Probabilidades de mutação/substituição de {prefixo} somam mais de 1.')
            if getattr(g, prefixo + '_min_value') > getattr(g, prefixo + '_max_value'):
                raise ValueError(f'Limites de {prefixo} invertidos.')
            if getattr(g, prefixo + '_init_stdev') < 0 or getattr(g, prefixo + '_mutate_power') < 0:
                raise ValueError(f'Desvios de {prefixo} não podem ser negativos.')
        if min(g.compatibility_excess_coefficient, g.compatibility_disjoint_coefficient,
               g.compatibility_weight_coefficient) < 0:
            raise ValueError('Coeficientes de compatibilidade devem ser não negativos.')
        if not (0 < s.threshold_min <= s.compatibility_threshold <= s.threshold_max):
            raise ValueError('Limites/limiar de compatibilidade inválidos.')
        if s.target_species < 1 or min(s.threshold_increase, s.threshold_decrease) <= 1:
            raise ValueError('Espécies alvo >= 1 e fatores adaptativos > 1.')
        if t.max_stagnation < 1 or t.species_elitism < 1:
            raise ValueError('Estagnação >= 1 e pelo menos uma espécie protegida.')
        if r.elitism < 1 or r.min_species_size < r.elitism or r.min_species_size > self.pop_size:
            raise ValueError('Exige-se 1 <= elitism <= min_species_size <= população.')
        if not 0 < r.survival_threshold <= 1:
            raise ValueError('survival_threshold deve pertencer a ]0, 1].')
        if not 0 <= r.crossover_rate <= 1 or not 0 <= r.disabled_inheritance_prob <= 1:
            raise ValueError('Probabilidades de cruzamento/herança inválidas.')
        if self.tipo_rede == 'mlp':
            if (g.num_hidden < 1 or g.initial_connection != 'full_nodirect'
                    or not g.enabled_default or any((g.conn_add_prob, g.conn_delete_prob,
                    g.node_add_prob, g.node_delete_prob, g.enabled_mutate_rate))):
                raise ValueError('MLP exige camada oculta densa e estrutura fixa, sem ligações desligadas.')

    def save(self, caminho):
        """Guarda os parâmetros efetivos, incluindo valores predefinidos."""
        parser = configparser.ConfigParser(interpolation=None)
        secoes = [('NEAT', self.population_config),
                  ('GenomaMLP' if self.tipo_rede == 'mlp' else 'DefaultGenome', self.genome_config),
                  ('DefaultSpeciesSet', self.species_set_config),
                  ('DefaultStagnation', self.stagnation_config),
                  ('DefaultReproduction', self.reproduction_config)]
        for nome, obj in secoes:
            parser[nome] = {campo.name: str(getattr(obj, campo.name)) for campo in fields(obj)}
        with Path(caminho).open('w', encoding='utf-8') as f:
            f.write(f'# Motor {VERSAO_MOTOR}; arquitetura {self.tipo_rede}; ajuda temporal {self.ajuda_temporal}\n')
            parser.write(f)
