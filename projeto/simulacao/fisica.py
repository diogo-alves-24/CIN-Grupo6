"""Discos rígidos no plano. O índice de vizinhança só é usado pela física."""
import math
import random
from collections import defaultdict

from pygame import Vector2
from simulacao.configuracao import (RAIO_AGENTE, RAIO_NINHO, POSICAO_NINHO,
                                   LARGURA, ALTURA, RAIO_RECURSO)

DIAMETRO = 2 * RAIO_AGENTE
PASSO_MAX = 0.05
CELULA = 2 * DIAMETRO
VELOCIDADE_MOVEL = 24.0


def distribuir(agentes, obstaculos, recursos, semente):
    """Grelha hexagonal a partir do ninho. Os primeiros N lugares são comuns."""
    passo = DIAMETRO + 1
    angulo = random.Random(f'partida:{semente}').uniform(0, 360)
    usados = 0
    # Raios sucessivos permitem equipas grandes sem gerar toda a arena para N=18.
    raio = 3
    while usados < len(agentes):
        candidatos = []
        for j in range(-2*raio, 2*raio+1):
            for i in range(-raio, raio+1):
                v = Vector2(i + (j % 2)*.5, j*math.sqrt(3)/2)
                if v.length_squared() <= raio**2:
                    candidatos.append(v)
        candidatos.sort(key=lambda v: v.length_squared())
        usados = 0
        for v in candidatos:
            p = POSICAO_NINHO + v.rotate(angulo)*passo
            if not (RAIO_AGENTE <= p.x <= LARGURA-RAIO_AGENTE and
                    RAIO_AGENTE <= p.y <= ALTURA-RAIO_AGENTE):
                continue
            if any(p.distance_to(o.centro) < o.raio+RAIO_AGENTE for o in obstaculos):
                continue
            if any(p.distance_to(r.posicao) <= RAIO_AGENTE+RAIO_RECURSO for r in recursos):
                continue
            agente = agentes[usados]
            agente.posicao = p
            agente.posicao_referencia = p.copy()
            agente.pode_depositar_casa = v.length()*passo <= RAIO_NINHO
            usados += 1
            if usados == len(agentes):
                return
        if raio*passo > math.hypot(LARGURA, ALTURA)/2:
            raise ValueError('Sem espaço livre para todos os agentes.')
        raio *= 2


def intercepta(inicio, fim, centro, distancia):
    """Distância mínima ao segmento, incluindo contactos tangenciais de entrada."""
    if fim.distance_squared_to(centro) <= distancia**2:
        return True
    if inicio.distance_squared_to(centro) > (distancia + inicio.distance_to(fim))**2:
        return False
    d = fim - inicio
    v = centro - inicio
    if not d.length_squared() or d.dot(v) <= 0:
        return False
    t = min(1., d.dot(v)/d.length_squared())
    return (v-d*t).length_squared() <= distancia**2


def chave(p):
    return int(p.x//CELULA), int(p.y//CELULA)


class Contactos:
    """Atualização sequencial com exclusão mútua e prioridade rotativa."""
    def __init__(self, agentes):
        self.celulas = defaultdict(dict)
        for a in agentes:
            self.celulas[chave(a.posicao)][a.numero] = a
        self.anteriores = set()
        self.atuais = set()
        self.total = 0

    def tentar(self, agente, destino):
        inicio = agente.posicao
        x, y = origem = chave(inicio)
        # O passo físico limita o percurso a 5,75 px. O raio de pesquisa
        # também cobre o caso de uma correção de posição junto a um obstáculo.
        alcance = math.ceil((inicio.distance_to(destino)+DIAMETRO)/CELULA)
        bloqueado = False
        for i in range(x-alcance, x+alcance+1):
            for j in range(y-alcance, y+alcance+1):
                celula = self.celulas.get((i, j))
                if not celula:
                    continue
                for numero, outro in celula.items():
                    if numero == agente.numero:
                        continue
                    if not intercepta(inicio, destino, outro.posicao, DIAMETRO):
                        continue
                    par = (min(numero, agente.numero), max(numero, agente.numero))
                    self.atuais.add(par)
                    bloqueado = True
        if bloqueado:
            # Um choque cancela o avanço e desvia o agente para o lado.
            agente.orientacao += math.pi/2
            return inicio.copy()
        nova = chave(destino)
        if nova != origem:
            del self.celulas[origem][agente.numero]
            self.celulas[nova][agente.numero] = agente
        return destino

    def fechar_passo(self):
        self.total += len(self.atuais - self.anteriores)
        self.anteriores, self.atuais = self.atuais, set()


class Movimento:
    """Cada obstáculo percorre uma reta e inverte o sentido se o avanço não for livre."""
    def __init__(self, obstaculos, semente):
        rng = random.Random(f'movimento:{semente}')
        self.velocidades = [Vector2(VELOCIDADE_MOVEL, 0).rotate(rng.uniform(0, 360))
                            for _ in obstaculos]
        self.percurso = 0.0

    def avancar(self, dt, obstaculos, recursos, agentes):
        for o, v in zip(obstaculos, self.velocidades):
            p = o.centro + v*dt
            margem = o.raio + 15
            # As posições originais dos recursos ficam protegidas mesmo depois da recolha.
            if (not (margem <= p.x <= LARGURA-margem and margem <= p.y <= ALTURA-margem)
                    or p.distance_to(POSICAO_NINHO) < o.raio+RAIO_NINHO+50
                    or any(p.distance_to(r.posicao) < o.raio+22 for r in recursos)
                    or any(b is not o and p.distance_to(b.centro) < o.raio+b.raio+30
                           for b in obstaculos)):
                v *= -1
                continue
            choque = False
            for a in agentes:
                if intercepta(o.centro, p, a.posicao, o.raio+RAIO_AGENTE):
                    a.impacto_movel = True
                    choque = True
            if choque:
                v *= -1
            else:
                self.percurso += o.centro.distance_to(p)
                o.centro = p
