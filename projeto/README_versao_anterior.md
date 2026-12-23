# Forrageamento Espacial — Semana 7

Versão principal **sem modo de fuga**, com RW + Feromonas, NEAT e MLP fixa 28–10–6,
paredes nos sensores e fitness incluindo o tempo recolha → entrega.
Acrescenta avaliação de convergência, novos obstáculos, escalabilidade e robustez.

**Usa os teus modelos e históricos atuais.** O pacote preserva o NEAT antigo e o
histórico originalmente partilhados; não inclui os teus treinos locais posteriores
nem uma MLP treinada. Não substituas os teus modelos atuais pelos antigos do ZIP.
Os modelos dos testes de desenvolvimento não são incluídos.

## Instalação

```bash
python -m pip install -r requirements.txt
```

Acrescenta apenas matplotlib para gerar gráficos PNG e relatórios HTML locais.
Os scripts devem ser executados na pasta `projeto`.

## 1. Visualização: mostrar os novos mapas

```bash
python main.py
```

Menu: 1 Random Walk, 2 RW + Feromonas, 3 NEAT, 4 MLP.
Durante uma simulação:

| Tecla | Ação |
| --- | --- |
| C | Alternar próximo, agrupado, disperso e distante |
| O | Alternar obstáculos originais, deslocados e densos |
| N | Nova semente: outra distribuição de recursos/mapa |
| A | Alternar 18, 10, 50 e 200 agentes |
| B | Alternar sensores normais, ruído 10/20 e falhas 10/30 |
| R | Repetir exatamente as condições iniciais atuais |
| M | Menu, mantendo as condições para escolher outro controlador |
| P | Velocidade de reprodução 1×/2×/4×/8× |
| Espaço | Pausa |
| S / F / T / H | Sensores / feromonas / tipo de pista / painel |
| Esc | Sair |

C/O/N/A/B reiniciam a execução: não acrescentam obstáculos durante o episódio.
O painel identifica semente, perfil de obstáculos, agentes e perturbações.
Os mapas são os mesmos gerados pelo benchmark.

Também podes escolher as condições de arranque:

```bash
python main.py --cenario disperso --semente 7001 --obstaculos deslocados --agentes 50 --sensores ruido_10
```

Modelos noutra pasta: `--genoma caminho/neat.pkl --genoma-mlp caminho/mlp.pkl`.

## 2. Avaliação completa da Semana 7

Com ambos os modelos finais disponíveis:

```bash
python avaliar_semana7.py --duracao 180 --processos 4
```

Por omissão: 20 sementes 7001–7020, 4 controladores e 10 condições = **800 simulações**:

- Nominal: 18 agentes, obstáculos originais, sensores normais.
- Escalabilidade: 10, 50 e 200 agentes.
- Obstáculos: deslocados e densos, com 18 agentes e sensores normais.
- Robustez: ruído 0,10 e 0,20; falhas 0,10 e 0,30, cada qual isoladamente.

Cada ensaio altera um fator face à condição nominal. Os modelos ficam congelados,
sem aprendizagem durante os testes. Usa sementes que não tenham sido utilizadas
no treino nem para escolher hiperparâmetros. O script avisa se detetar sobreposição
com sementes de treino nos metadados disponíveis ou um modelo de outra versão.
Modelos antigos sem metadados exigem confirmação manual.

Por omissão o script exige os dois modelos neuronais. Para avaliar apenas os
controladores disponíveis: `--permitir-modelos-em-falta`; a omissão é registada.
Isso não completa a comparação NEAT/MLP se faltar um deles.

### Escolher modelos, testes ou sementes

```bash
python avaliar_semana7.py --genoma experiencias/neat/melhor_genoma.pkl --genoma-mlp experiencias/mlp/melhor_genoma_mlp.pkl --saida resultados_semana7
python avaliar_semana7.py --testes escalabilidade --duracao 180 --processos 1
python avaliar_semana7.py --testes obstaculos robustez --sementes 7001 7002 7003 7004
```

Escolher menos sementes serve para verificar o fluxo; resultados finais devem
usar uma amostra suficiente e equilibrada entre os quatro cenários. Não interpretes
um teste de poucos segundos como comparação de desempenho.

### Saídas

Abre `resultados_semana7/relatorio.html` no navegador. Contém tabelas e gráficos.
A pasta inclui:

- `resultados.json`: condições, versões, hashes/modelos, resultados e comparações;
- `simulacoes.csv`: valores de cada execução;
- `resumo.csv`: médias, desvios, IC95% e nº de observações válidas;
- `comparacoes.csv`: diferenças emparelhadas por semente;
- `desempenho.png` e `eficiencia.png`;
- `parciais.jsonl`: resultados guardados à medida que terminam (não é retoma automática).

Há comparações NEAT − manual, MLP − manual e MLP − NEAT em cada condição.
Para cada controlador, compara-se também cada condição com o nominal. Delta é
**condição/candidato menos referência**: aumento de tempo/energia ou redução de
entregas indica degradação. Valores negativos podem indicar melhoria.
IC95% bootstrap são descritivos, sem correção para testes múltiplos; com apenas
uma semente não se apresenta IC. Incluir zero não prova equivalência.

## 3. O que os testes medem

### Adaptação a obstáculos não vistos

- `original`: geometria da versão anterior.
- `deslocados`: novas posições/raios reproduzíveis por semente; mesmo número de
  obstáculos do original, exceto próximo (sem obstáculos), que recebe quatro.
- `densos`: mantém os originais e acrescenta três.

Os recursos e o ninho não mudam ao trocar o perfil. Os obstáculos novos não cobrem
recursos nem o ninho; têm margens entre si e as bordas. São mapas estáticos criados
antes de executar. O treino continua a usar apenas os originais. A experiência
mede generalização/reação de uma política congelada, não aprendizagem online nem
recuperação após uma alteração dinâmica durante a execução.

### Escalabilidade

Usa N = 10, 50 e 200. O mapa e os recursos são iguais para a mesma semente,
independentemente de N ou controlador. Mantêm-se **36 recursos**: é um teste de
carga de trabalho fixa, não de recursos proporcionais ao número de agentes.
A configuração nominal N=18 preserva a sequência e mapas antigos.

Mede entregas, conclusão, tempo, energia total, energia/agente, entregas/agente,
energia/entrega, entregas/segundo, tempo real e CPU por segundo simulado.
Não há colisões entre formigas, como na versão anterior; não se deve concluir
sobre congestionamento físico real com base neste modelo.

Tempos computacionais dependem da máquina e da concorrência. Para avaliar custo
computacional com menos interferência, usa `--processos 1` e repete as execuções.
O tempo simulado não é o tempo real de execução. As simulações terminam quando
entregam tudo, portanto o custo bruto também depende de quanto tempo simularam.

### Robustez dos sensores

O ruído é gaussiano: parâmetro r dá desvio angular 90×r graus (9° para r=0,10),
erro de distância 90×r píxeis e erro de intensidade 12×r unidades. As quantidades
de recursos recebem erro com escala 4×r e são arredondadas para inteiros >=0.
Contraste lateral é limitado a [-1,1]. As deteções de recurso/ninho só são perturbadas
quando presentes; não se criam recursos ou ninhos fictícios.

As falhas são transitórias e independentes, por grupo de sensor e por passo de
0,05 s, com probabilidade f. Grupos: obstáculos/paredes, recursos, casa, comida,
ninho. Falha significa leitura ausente: vetor/intensidade zero, sem ninho/recurso
observado, ou distância de obstáculo igual ao alcance. Não é avaria permanente
de f% das formigas. Não são alterados carga, memória, colisões físicas ou métricas.

Cada agente tem um gerador separado, determinado por semente e identificador;
as perturbações não consomem o gerador de aleatoriedade do mundo. Todos os
controladores passam pelos mesmos sensores. Random Walk ignora as observações,
logo é um controlo negativo e não deve degradar com estes testes de sensores.

## 4. Análise de convergência

Não exige voltar a treinar:

```bash
python analisar_convergencia.py --historicos historico_treino.json historico_treino_mlp.json
```

Ou vários treinos:

```bash
python analisar_convergencia.py --historicos "experiencias/**/historico_treino*.json" --saida convergencia
```

Gera `convergencia/relatorio.html`, `resumo.json` e figuras PNG com:

- melhor fitness acumulada e média da população por geração;
- entregas, t100 e energia do campeão da geração;
- fitness por número de avaliações, se o histórico contém população/sementes;
- última melhoria acima de uma tolerância e gerações sem melhoria;
- geração em que se atingiu 95% do ganho observado nesse treino.

A tolerância predefinida é 0,1 **pontos de fitness** e a janela de patamar são 5
gerações; muda com `--tolerancia`/`--janela`. São indicadores descritivos: patamar
não prova ótimo e 95% do ganho observado não é 95% de uma solução ótima.

Não se sobrepõem fitness com duração, versão, sementes, população, fuga ou pesos
da agregação diferentes. Históricos sem metadados suficientes ficam isolados.
O histórico antigo incluído no ZIP pode ser analisado, mas não é automaticamente
comparável a um treino recente. Para obter uma comparação direta, usa os dois
históricos atuais com condições iguais. Vários treinos por rede permitem observar
variabilidade; as linhas mostradas são execuções individuais, não IC entre treinos.

## 5. Ablação da fuga

Mantém a versão com fuga noutra pasta e executa `avaliar.py` nas duas, com os mesmos
modelos, sementes, duração e sensores. Depois:

```bash
python comparar_ablacao.py --com-fuga resultados_com_fuga.json --sem-fuga resultados_sem_fuga.json
```

Gera HTML, JSON e CSV com diferenças sem fuga − com fuga e IC95% emparelhados.
Exige modos/sementes iguais e verifica os nomes dos cenários. Os ficheiros antigos
não permitem verificar todas as condições/modelos; deves garantir essa igualdade.
A comparação imediata com o mesmo modelo e a comparação após treinar em cada
variante são perguntas diferentes. Fitness não é usada nesta comparação, para
não misturar fórmulas de versões antigas. Usa a versão com fuga que já tinha
paredes nos sensores e rapidez de transporte, não versões mais antigas.

## Avaliação individual e treino

`avaliar.py` mantém o formato original do JSON e acrescenta um `.meta.json`.
Também aceita condições isoladas:

```bash
python avaliar.py --duracao 180 --processos 4 --agentes 50 --obstaculos densos --ruido 0.1 --falha 0.0
```

O treino continua nominal, sem fuga, com 18 agentes e sensores normais:

```bash
python treinar.py --rede neat --geracoes 40 --populacao 50 --duracao 180 --processos 4 --sementes 67 68 69 70
python treinar.py --rede mlp --geracoes 40 --populacao 50 --duracao 180 --processos 4 --sementes 67 68 69 70
```

Para preservar modelos, usa `--pasta-saida experiencias/nome`. Para repetir com
outra inicialização evolutiva, usa `--semente-evolucao 2027`. A MLP continua treinada
por evolução de pesos/vieses; NEAT evolui também estrutura. Ambos usam 28 entradas,
6 saídas e a mesma política base. Nenhum modo reativa a fuga.

## Fitness preservada

```text
1000 * entregas + 350 * rapidez_global + 100 * rapidez_transporte
+ 150 * conclusao_rapida + 35 * progresso_regresso + 80 * cobertura
- 120 * energia_normalizada - 70 * colisoes_normalizadas - 50 * bloqueado_normalizado
```

Seleção: 80% da média + 20% do pior quartil. O novo código de avaliação não altera
estes pesos nem treina implicitamente. Custo computacional não entra na fitness.
`t100` recebe o limite em execuções incompletas. Energia por entrega é indefinida
sem entregas (null); as médias excluem esses casos e indicam n válido.

## Testes

```bash
python testar_fitness.py
python testar_projeto.py
python testar_neat.py
python testar_mlp.py
python testar_paredes_transporte.py
python testar_sem_fuga.py
python testar_semana7.py
```

Verificam implementação, não demonstram superioridade. Os testes curtos usados no
desenvolvimento não substituem os ensaios com duração normal e modelos finais.
Para concluir a Semana 7, executa os estudos e interpreta os resultados no relatório.
