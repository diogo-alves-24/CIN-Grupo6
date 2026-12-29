"""Tabela de comparação por condição e médias globais.

python tabela.py
python tabela.py resultados/repeticao/resultados.json --saida resultados/repeticao/tabela.html

Lê os resultados guardados e cria uma tabela HTML autónoma.
"""
import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

PAGINA = """<!doctype html>
<html lang="pt-PT">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Comparação dos modelos · CIN</title>
<style>
:root{--ink:#202a2d;--sub:#526165;--rule:#d8dfdf;--accent:#056452}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
main{max-width:1360px;margin:clamp(28px,5vw,68px) auto;padding:0 clamp(16px,4vw,48px)}
header{display:flex;align-items:center;justify-content:space-between;gap:14px 28px;flex-wrap:wrap}
h1{font:normal clamp(1.75rem,3.2vw,2.4rem)/1.15 Georgia,"Times New Roman",serif;letter-spacing:-.03em;margin:0}
label{display:flex;align-items:center;gap:10px;font-size:.92rem;color:var(--sub);max-width:100%}
select{font:inherit;font-weight:500;min-width:170px;max-width:100%;color:var(--ink);background:#fff;border:1px solid #acb9b8;border-radius:4px;padding:8px 10px}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
#amostra{margin:9px 0 24px;color:var(--sub);font-size:.92rem}
.resumo,table{font-variant-numeric:tabular-nums lining-nums}
.resumo{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));column-gap:clamp(20px,4vw,50px);border-top:2px solid var(--ink);margin:0 0 26px}
.resumo article{padding:15px 0 16px;border-bottom:1px solid var(--rule)}
.resumo h2{color:var(--sub);font-size:.9rem;line-height:1.35;font-weight:500;margin:0}
.resumo strong{display:block;color:var(--accent);font-size:clamp(1.45rem,2.15vw,1.8rem);line-height:1.17;font-weight:600;letter-spacing:-.025em;margin:5px 0}
.resumo small{display:block;font-size:.9rem;line-height:1.35}
div[role="region"]{overflow-x:auto}
table{width:100%;border-spacing:0;border-top:1.5px solid var(--ink);border-bottom:1.5px solid var(--ink);font-size:.95rem;white-space:nowrap}
th,td{text-align:right;padding:11px 12px}
thead th{font-weight:600;font-size:.865rem;line-height:1.25;color:#314042;vertical-align:bottom;background:#f2f5f4;border-bottom:1px solid #b2bfbc}
tbody th{text-align:left;font-weight:500;background:white}
th:first-child{text-align:left;position:sticky;left:0}
td:nth-child(2),th:nth-child(2){text-align:center}
tbody tr+tr>*{border-top:1px solid #e8eceb}
tbody tr.grupo>*{border-top-color:#bdc9c7}
tbody tr:hover>*{background:#f4f8f6}
td span{color:var(--accent);font-weight:700}
footer{margin-top:14px;color:var(--sub);font-size:.86rem;line-height:1.55}
#global{margin-top:42px}
#global h2{margin:0;font:normal clamp(1.45rem,2.4vw,1.9rem)/1.2 Georgia,"Times New Roman",serif;letter-spacing:-.02em}
#protocolo-global{margin:7px 0 16px;font-size:.92rem;color:var(--sub)}
#lider-global{margin:0 0 15px;line-height:1.5;font-size:1rem}
#lider-global strong{color:var(--accent);font-weight:650}
#medias-globais tr.lider>*{background:#edf6f2}
#medias-globais tr.lider th{box-shadow:inset 3px 0 var(--accent)}
#medias-globais tr.lider td:last-child{font-weight:700;color:var(--accent)}
@media print{#global{break-before:page;margin-top:0}}
@media(max-width:800px){
  .resumo{grid-template-columns:repeat(2,minmax(0,1fr));column-gap:22px}
  th,td{padding:10px 9px}
}
@media(max-width:540px){
  header{gap:16px}
  label{width:100%;justify-content:space-between}
  select{flex:1;min-width:0}
  #amostra{margin:12px 0 16px;font-size:.875rem}
  .resumo{grid-template-columns:1fr;margin-bottom:20px}
  .resumo article{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:3px 10px;padding:10px 0}
  .resumo strong{grid-column:2;grid-row:1/3;font-size:1.2rem;margin:0}
  .resumo h2,.resumo small{font-size:.85rem}
  table{font-size:.875rem}
  th:first-child{max-width:125px;white-space:normal}
}
@media print{
  main{margin:0;padding:0}
  .resumo{grid-template-columns:repeat(3,1fr);margin:12px 0}
  .resumo article{display:block;padding:8px 0}
  .resumo strong{font-size:14pt}
  .resumo h2,.resumo small,thead th,footer{font-size:8pt}
  table{font-size:9pt}
  td,th{padding:7px 4px}
  div[role="region"]{overflow:visible}
}
</style>
</head>
<body>
<main>
<header><h1>Comparação dos modelos</h1><label>Condição <select id="condicao"></select></label></header>
<p id="amostra"></p>
<section class="resumo" aria-label="Valores em destaque na condição selecionada" aria-live="polite">
  <article data-metrica="concluiu" data-criterio="max">
    <h2>Maior taxa de conclusão</h2>
    <strong></strong><small></small>
  </article>
  <article data-metrica="t100" data-criterio="min" data-unidade="s">
    <h2>Menor T100 médio</h2>
    <strong></strong><small></small>
  </article>
  <article data-metrica="energia_por_entrega" data-criterio="min" data-unidade="u.a.">
    <h2>Menor energia por entrega</h2>
    <strong></strong><small></small>
  </article>
  <article data-metrica="cobertura" data-criterio="max">
    <h2>Maior cobertura da arena</h2>
    <strong></strong><small></small>
  </article>
  <article data-metrica="colisoes" data-criterio="min">
    <h2>Menos colisões com obstáculos</h2>
    <strong></strong><small></small>
  </article>
  <article data-metrica="fitness" data-criterio="max">
    <h2>Maior <i>fitness</i> média</h2>
    <strong></strong><small></small>
  </article>
</section>
<div tabindex="0" role="region" aria-label="Valores médios por modelo">
<table aria-label="Comparação dos modelos" aria-describedby="nota">
<thead><tr><th scope="col">Modelo</th><th scope="col">Ajuda<br>temporal</th><th scope="col">Entregas</th><th scope="col">Conclusão</th><th scope="col">T100<br>(s)</th><th scope="col">Energia<br>total</th><th scope="col">Energia por<br>entrega</th><th scope="col">Colisões<br>obstáculos</th><th scope="col">Colisões<br>entre agentes</th><th scope="col">Cobertura</th><th scope="col">Fitness</th></tr></thead>
<tbody id="valores"></tbody>
</table>
</div>
<footer id="nota"></footer>
<section id="global" aria-labelledby="titulo-global">
<h2 id="titulo-global">Médias globais</h2>
<p id="protocolo-global"></p>
<p id="lider-global"></p>
<div tabindex="0" role="region" aria-label="Resultados médios em todas as condições">
<table aria-labelledby="titulo-global" aria-describedby="protocolo-global nota-global">
<thead><tr><th scope="col">Modelo</th><th scope="col">Ajuda<br>temporal</th><th scope="col">Entregas</th><th scope="col">Conclusão</th><th scope="col">T100<br>(s)</th><th scope="col">Energia<br>total</th><th scope="col">Energia por<br>entrega</th><th scope="col">Colisões<br>obstáculos</th><th scope="col">Colisões<br>entre agentes</th><th scope="col">Cobertura</th><th scope="col">Fitness</th></tr></thead>
<tbody id="medias-globais"></tbody>
</table>
</div>
<footer id="nota-global">A linha destacada corresponde à maior <i>fitness</i> média. Esta pontuação dá prioridade às entregas. Um travessão numa coluna numérica indica que faltam valores válidos em pelo menos uma condição.</footer>
</section>
<noscript>Ativa o JavaScript para ver os valores guardados.</noscript>
</main>
<script type="application/json" id="dados">__DADOS__</script>
<script>
(() => {
  const estudo = JSON.parse(document.getElementById('dados').textContent);
  const seletor = document.getElementById('condicao');
  const corpo = document.getElementById('valores');
  const nomes = {nominal:'Nominal', agentes_10:'10 agentes', agentes_50:'50 agentes',
    agentes_200:'200 agentes', obstaculos_deslocados:'Obstáculos deslocados',
    obstaculos_moveis:'Obstáculos móveis', combinado:'Ruído 10% + falhas 10%',
    obstaculos_densos:'Obstáculos densos', ruido_10:'Ruído 10%', ruido_20:'Ruído 20%',
    falhas_10:'Falhas 10%', falhas_30:'Falhas 30%'};
  const ordem = ['Aleatório','RW + Feromonas','MLP','Neuroevolução','NEAT Recorrente'];
  const base = m => m.replace(/ sem ajuda$/, '');
  const modelos = [...estudo.modos].sort((a,b) => ordem.indexOf(base(a))-ordem.indexOf(base(b)) || a.length-b.length);
  const decimal = new Intl.NumberFormat('pt-PT',{minimumFractionDigits:2,maximumFractionDigits:2});
  const percentagem = new Intl.NumberFormat('pt-PT',{style:'percent',maximumFractionDigits:1});
  const campos = ['entregues','concluiu','t100','energia','energia_por_entrega','colisoes','colisoes_agentes','cobertura','fitness'];
  function media(linhas, chave) {
    const numeros = linhas.filter(r => chave !== 'energia_por_entrega' || r.entregues > 0)
      .map(r => r[chave]).filter(Number.isFinite);
    return numeros.length ? numeros.reduce((a,b) => a+b, 0) / numeros.length : null;
  }
  function formatar(valor, chave) {
    if (!Number.isFinite(valor)) return '—';
    return (chave === 'concluiu' || chave === 'cobertura' ? percentagem : decimal).format(valor);
  }
  function nomeModelo(tipo) {
    return tipo === 'Neuroevolução' ? 'NEAT' : tipo === 'NEAT Recorrente' ? 'NEAT Rec' : tipo;
  }
  function variante(m) {
    const tipo = base(m);
    if (ordem.slice(0,2).includes(tipo)) return nomeModelo(tipo);
    return nomeModelo(tipo) + (tipo === m ? ' com ajuda' : ' sem ajuda');
  }
  function destaques(medias) {
    const melhores = {};
    for (const item of document.querySelectorAll('.resumo [data-metrica]')) {
      const {metrica: chave, criterio, unidade} = item.dataset;
      const valores = medias.map(linha => linha[chave]).filter(Number.isFinite);
      const valor = item.querySelector('strong');
      const detalhe = item.querySelector('small');
      detalhe.removeAttribute('title');
      if (!valores.length) {
        valor.textContent = '—';
        detalhe.textContent = 'Sem dados válidos';
        continue;
      }
      const melhor = criterio === 'max' ? Math.max(...valores) : Math.min(...valores);
      const texto = formatar(melhor, chave);
      valor.textContent = texto + (unidade ? ' ' + unidade : '');
      if (chave === 'concluiu' && melhor === 0) {
        detalhe.textContent = 'Nenhum modelo concluiu a tarefa';
        continue;
      }
      if (chave === 't100' && medias.every(linha => linha.concluiu === 0)) {
        detalhe.textContent = 'Todos atingiram o limite de tempo';
        continue;
      }
      // A tabela e o resumo usam a mesma precisão para identificar empates.
      const lideres = modelos.filter((m,i) => formatar(medias[i][chave], chave) === texto);
      const todos = lideres.length === modelos.length;
      detalhe.textContent = lideres.length === 1 ? variante(lideres[0])
        : todos ? 'Igual em todos os modelos' : 'Empate entre ' + lideres.length + ' modelos';
      if (lideres.length > 1) detalhe.title = lideres.map(variante).join(' · ');
      if (!todos) melhores[chave] = new Set(lideres);
    }
    return melhores;
  }
  // Usa as mesmas médias por condição nas duas tabelas, antes de arredondar.
  const resultados = new Map();
  for (const cond of estudo.condicoes) {
    const linhas = estudo.simulacoes.filter(r => r.condicao === cond.nome);
    const grupos = modelos.map(m => linhas.filter(r => r.modo === m));
    resultados.set(cond.nome, {
      quantidades: grupos.map(g => g.length),
      medias: grupos.map(g => Object.fromEntries(campos.map(k => [k, media(g,k)])))
    });
  }

  function preencherTabela(destino, medias, melhores = {}, lideres = new Set()) {
    destino.replaceChildren();
    modelos.forEach((m,i) => {
      const tipo = base(m);
      const tr = destino.insertRow();
      if (i && tipo !== base(modelos[i-1]) && !ordem.slice(0,2).includes(tipo)) tr.classList.add('grupo');
      if (lideres.has(m)) tr.classList.add('lider');
      const th = document.createElement('th');
      th.scope = 'row';
      th.textContent = nomeModelo(tipo);
      tr.append(th);
      tr.insertCell().textContent = ordem.slice(0,2).includes(tipo) ? '—' : tipo === m ? 'Sim' : 'Não';
      for (const chave of campos) {
        const celula = tr.insertCell();
        const texto = formatar(medias[i][chave],chave);
        if (melhores[chave]?.has(m)) {
          const marca = document.createElement('span');
          marca.className = chave;
          marca.textContent = texto;
          marca.title = 'Melhor média nesta condição';
          celula.append(marca);
        } else {
          celula.textContent = texto;
        }
      }
    });
  }

  function mostrar() {
    const cond = estudo.condicoes.find(c => c.nome === seletor.value);
    const {quantidades, medias} = resultados.get(cond.nome);
    const n = Math.min(...quantidades) === Math.max(...quantidades) ? quantidades[0] : Math.min(...quantidades)+'–'+Math.max(...quantidades);
    document.getElementById('amostra').textContent = 'Médias de '+n+' simulações por modelo · '+cond.num_agentes+' agentes · '+(estudo.num_recursos || 36)+' recursos · Limite de '+estudo.duracao+' s';
    preencherTabela(corpo, medias, destaques(medias));
    document.getElementById('nota').textContent = 'Os valores a negrito correspondem aos destaques acima. O T100 mede o tempo até à última entrega e assume o limite de '+estudo.duracao+' s nas simulações incompletas. A energia por entrega exclui simulações sem entregas. Cada choque entre dois agentes conta uma vez por par em contacto contínuo.';
  }

  function mostrarGlobal() {
    const condicoes = [...resultados.values()];
    const n = condicoes.length;
    const globais = modelos.map((m,i) => {
      const linha = {};
      for (const chave of campos) {
        const valores = condicoes.map(c => c.medias[i][chave]);
        linha[chave] = valores.every(Number.isFinite)
          ? valores.reduce((total,x) => total + x, 0) / n : null;
      }
      return linha;
    });
    const contagens = modelos.map((m,i) => condicoes.reduce((soma,c) => soma + c.quantidades[i], 0));
    const total = Math.min(...contagens) === Math.max(...contagens)
      ? contagens[0] : Math.min(...contagens) + '–' + Math.max(...contagens);
    document.getElementById('protocolo-global').textContent =
      (n === 1 ? '1 condição' : n + ' condições com o mesmo peso') + ' · ' + total +
      ' simulações por modelo · A seleção acima só afeta a primeira tabela.';
    const resumo = document.getElementById('lider-global');
    const pontuacoes = globais.map(linha => linha.fitness).filter(Number.isFinite);
    const lideres = new Set();
    if (pontuacoes.length) {
      const maxima = Math.max(...pontuacoes);
      const texto = formatar(maxima, 'fitness');
      modelos.forEach((m,i) => {
        if (formatar(globais[i].fitness, 'fitness') === texto) lideres.add(m);
      });
      const nomes = document.createElement('strong');
      nomes.textContent = [...lideres].map(variante).join(' · ');
      const rotulo = lideres.size === 1 ? 'Maior fitness média' : 'Empate na maior fitness média';
      resumo.replaceChildren(rotulo + ' (' + texto + ') — ', nomes);
    } else {
      resumo.textContent = 'Não há dados de fitness suficientes para uma comparação global.';
    }
    preencherTabela(document.getElementById('medias-globais'), globais, {}, lideres);
  }
  for (const c of estudo.condicoes) {
    let nome = nomes[c.nome] || c.nome;
    if (c.nome === 'combinado') {
      const perfil = c.perfil_obstaculos === 'moveis' ? 'móveis' : 'originais';
      nome = c.num_agentes + ' agentes · ' + perfil + ' · ' + nome;
    }
    seletor.add(new Option(nome, c.nome));
  }
  if (estudo.condicoes.some(c => c.nome === 'nominal')) seletor.value = 'nominal';
  seletor.addEventListener('change',mostrar);
  mostrar();
  mostrarGlobal();
})();
</script>
</body>
</html>
"""


def gerar_tabela(dados, destino):
    campos = (
        "modo", "condicao", "entregues", "concluiu", "t100", "energia",
        "energia_por_entrega", "colisoes", "colisoes_agentes", "cobertura", "fitness"
    )
    if not all(dados.get(k) for k in ("modos", "condicoes", "duracao", "simulacoes")):
        raise ValueError("Escolhe o resultados.json completo da avaliação.")
    resumo = {
        "modos": dados["modos"],
        "condicoes": dados["condicoes"],
        "duracao": dados["duracao"],
        "num_recursos": dados.get("num_recursos", 36),
        "simulacoes": [
            {campo: linha.get(campo) for campo in campos}
            for linha in dados["simulacoes"]
        ],
    }
    texto = json.dumps(resumo, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    texto = texto.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(PAGINA.replace("__DADOS__", texto), encoding="utf-8")
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ficheiro", type=Path, nargs="?",
                        default=RAIZ / "resultados" / "resultados.json")
    parser.add_argument("--saida", type=Path,
                        help="Destino opcional da tabela HTML.")
    args = parser.parse_args()
    dados = json.loads(args.ficheiro.read_text(encoding="utf-8"))
    origem = args.ficheiro.resolve()
    pasta = RAIZ if origem == RAIZ / "resultados" / "resultados.json" else origem.parent
    print(gerar_tabela(dados, args.saida or pasta / "tabela.html").resolve())
