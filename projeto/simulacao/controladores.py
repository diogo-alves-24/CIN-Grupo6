"""Passeio aleatório, feromonas e controlador neuronal híbrido, sem Boids."""
import math
import random
import pygame
from simulacao.configuracao import ALCANCE_SENSORES

MODOS_POR_REDE = {'neat': 'Neuroevolução', 'mlp': 'MLP', 'neat_recorrente': 'NEAT Recorrente'}
MODO_POR_VARIANTE = {(tipo, ajuda): nome + (' sem ajuda' if ajuda == 'sem' else '')
                     for ajuda in ('com', 'sem') for tipo, nome in MODOS_POR_REDE.items()}
VARIANTE_POR_MODO = {modo: variante for variante, modo in MODO_POR_VARIANTE.items()}
REDE_POR_MODO = {modo: variante[0] for modo, variante in VARIANTE_POR_MODO.items()}
AJUDA_POR_MODO = {modo: variante[1] for modo, variante in VARIANTE_POR_MODO.items()}
MODOS_NEURONAIS = tuple(VARIANTE_POR_MODO)
# As cinco teclas anteriores conservam a ordem; 6, 7 e 8 são as novas variantes.
MODOS = ('Aleatório', 'RW + Feromonas', *MODOS_NEURONAIS)
NOMES_MODOS = ('RANDOM WALK', 'RW + FEROMONAS',
               'NEAT | COM AJUDA', 'MLP | COM AJUDA', 'NEAT REC | COM AJUDA',
               'NEAT | SEM AJUDA', 'MLP | SEM AJUDA', 'NEAT REC | SEM AJUDA')

def normalizar(vetor):
    return vetor.normalize() if vetor.length_squared() > 0.00001 else pygame.Vector2()

class ControladorAleatorio:
    def __init__(self, rng=random):
        self.rng = rng
        self.rotacao = self.rng.uniform(-1, 1)
        self.tempo_ate_rotacao = self.rng.uniform(.1, 1)

    def direcao(self, delta_tempo, observacao, agente):
        self.tempo_ate_rotacao -= delta_tempo
        if self.tempo_ate_rotacao <= 0:
            self.tempo_ate_rotacao = self.rng.uniform(.2, 1)
            self.rotacao = self.rng.uniform(-1, 1)
        frente = pygame.Vector2(math.cos(agente.orientacao), math.sin(agente.orientacao))
        return frente.rotate_rad(self.rotacao * .38)

class ControladorEnxame:
    def __init__(self, modo, rng=random):
        self.modo = modo
        self.aleatorio = ControladorAleatorio(rng)

    def direcao(self, delta_tempo, observacao, agente):
        obs = observacao
        base = self.aleatorio.direcao(delta_tempo, obs, agente)

        if agente.transporta_recurso:
            # Regresso por feromonas locais, sem posição global nem odometria.
            regresso = obs.direcao_ninho if obs.ninho_visivel else obs.direcao_casa
            vetor = normalizar(regresso) * (9.0 if obs.ninho_visivel else 5.0)
            if vetor.length_squared() < 0.01:
                # Sem pista: explorar até recuperar um trilho de casa.
                vetor = base * 1.5
            vetor += normalizar(obs.direcao_obstaculo) * (7 if obs.distancia_obstaculo < 45 else .5)
            return normalizar(vetor) if vetor.length_squared() > .001 else base

        vetor = base * 0.9
        vetor += normalizar(obs.direcao_obstaculo) * (5 if obs.distancia_obstaculo < 42 else .8)
        if obs.recursos:
            vetor += obs.direcao_recurso * 5
        else:
            vetor += normalizar(obs.direcao_comida) * (2.3 if agente.papel == 'RECOLHEDOR' else .65)
        return normalizar(vetor) if vetor.length_squared() > .001 else base


class ControladorNeuronal:
    """Controlador híbrido comum a NEAT feedforward, recorrente e MLP (6 saídas: procura e regresso).

    Entradas e correções de direção no referencial do próprio agente.
    O genoma neutro (todos zeros) reproduz o RW + Feromonas, incluindo a velocidade.
    São construídos os mesmos sinais locais; o executor neuronal mascara os
    seis descritores temporais na variante sem ajuda. As saídas 0-2 comandam
    a procura e as 3-5 o regresso (ver rede_neuronal.py).
    """
    GANHO = 1.5

    def __init__(self, rede, rng=random):
        self.rede = rede
        self.base = ControladorEnxame('RW + Feromonas', rng)

    def direcao(self, delta_tempo, observacao, agente):
        o = observacao
        referencia = self.base.direcao(delta_tempo, o, agente)
        fx, fy = math.cos(agente.orientacao), math.sin(agente.orientacao)
        frente = pygame.Vector2(fx, fy)
        lateral = pygame.Vector2(-fy, fx)
        afastamento = normalizar(o.direcao_obstaculo)

        def ego(v):  # (à frente, à esquerda)
            return v.x * fx + v.y * fy, -v.x * fy + v.y * fx

        ninho = o.direcao_ninho if o.ninho_visivel else pygame.Vector2()
        # Mantém 28 entradas: slots 13, 14 e 18 (base 1) de fuga ficam a zero.
        dados = []
        for v in (referencia, o.direcao_casa, o.direcao_comida, o.direcao_recurso,
                  afastamento, ninho,
                  pygame.Vector2()):
            dados.extend(ego(v))
        dados.extend((
            float(agente.transporta_recurso),
            min(1.0, o.feromona_casa / 8.0),
            min(1.0, o.feromona_comida / 8.0),
            0.0,  # entrada de tempo de fuga desativada nesta ablação
            agente.progresso_local,
            min(1.0, agente.tempo_sem_recursos / 12.0),
            min(1.0, o.distancia_obstaculo / ALCANCE_SENSORES),
            o.contraste_comida_lateral,
            float(o.ninho_visivel),
            min(1.0, o.recursos / 4.0),
            # Memória LOCAL: sem localização do ninho nem mapa global.
            min(1.0, agente.tempo_com_recurso / 40.0),
            agente.indice_ciclo,                 # 0 = percurso direto; 1 = quase circular
            agente.rotacao_recente,             # rotação assinada nas últimas ~5 s
            agente.progresso_recente,           # distância líquida / máxima possível
        ))
        saida = self.rede.prever(dados, agente.transporta_recurso)
        # Saída 2 em [-1, 1]: comando contínuo de velocidade. Zero mantém
        # a velocidade do RW + Feromonas; não se ultrapassa VELOCIDADE_MAXIMA.
        agente.comando_velocidade = float(saida[2])
        ajuste = lateral * float(saida[0]) + frente * float(saida[1])
        forca = ajuste.length()
        if forca < 1e-9:           # genoma neutro: comportamento idêntico ao RW + Feromonas
            return referencia
        vetor = referencia + ajuste * self.GANHO
        # Reflexo de segurança local, proporcional ao desvio introduzido pela rede
        # (não altera o RW + Feromonas quando a rede não corrige nada).
        if o.distancia_obstaculo < 28:
            vetor += afastamento * 3.5 * min(1.0, forca)
        return normalizar(vetor) if vetor.length_squared() > 0.0001 else referencia
