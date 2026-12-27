import os
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from avaliar import executar_tarefa, criar_condicoes, resumir, comparar
from simulacao.mundo import Simulacao


class AvaliacaoTests(unittest.TestCase):
    def test_episodio_sem_entregas_preserva_metricas_indefinidas(self):
        c=criar_condicoes(['desempenho'])[0]
        r=executar_tarefa(('Aleatório',None,9001,c,.1,.05,'agrupado'))
        self.assertEqual(r['entregues'],0)
        self.assertEqual(r['num_recursos'],36)
        self.assertIsNone(r['energia_por_entrega'])
        self.assertIsNone(r['t_transp_entregues'])
        self.assertIsNone(r['t100_sucesso'])
        self.assertEqual(r['t100'],.1)
        self.assertEqual(r['taxa_recolha'],0)
        self.assertEqual(r['entregas_por_segundo_limite'],0)
        resumo=resumir([r])
        s=next(x for x in resumo if x['metrica']=='t100_sucesso')
        self.assertEqual(s['n'],0)
        self.assertIsNone(s['media'])

    def test_mesma_semente_reproduz_mapa_entre_controladores_e_escalas(self):
        def mapa(modo,n):
            sim=Simulacao(modo,semente=9001,cenario='variado',num_agentes=n)
            return [(r.posicao.x,r.posicao.y) for r in sim.recursos]
        referencia=mapa('Aleatório',18)
        for n in (10,50,200):
            self.assertEqual(mapa('RW + Feromonas',n),referencia)

    def test_comparacoes_ambientais_incluem_referencias_manuais(self):
        rs=[dict(condicao=c,modo='Aleatório',semente=s,entregues=e)
            for c,e in [('nominal',10),('ruido_10',8)] for s in (1,2)]
        cs=comparar(rs)
        c=next(x for x in cs if x['tipo']=='condicoes' and x['metrica']=='entregues')
        self.assertEqual(c['n'],2)
        self.assertEqual(c['delta'],-2)
        self.assertEqual(c['ic95'],[-2,-2])


if __name__=='__main__':
    unittest.main()
