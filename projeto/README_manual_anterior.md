# Forrageamento espacial: NEAT manual e NEAT recorrente

Esta versão implementa no próprio projeto o motor evolutivo e os executores
neuronais, sem `neat-python`. Mantém o simulador, as 28 entradas, as 6 saídas,
o controlador híbrido de feromonas, a fitness e as condições de avaliação.

**Não foram executados testes, treinos, benchmarks ou simulações nesta entrega.**
Os modelos e resultados antigos incluídos no ZIP são os da versão recebida e
não constituem resultados desta implementação. Não há um modelo recorrente
pré-treinado: é necessário treiná-lo.

A MLP original usava inferência própria em NumPy, mas herdava o genoma e os
operadores evolutivos da biblioteca. Agora a MLP também utiliza o motor próprio,
mantendo a arquitetura fixa 28-10-6. A evolução manual não é bit a bit igual à
da biblioteca; os hiperparâmetros podem precisar de ajuste após os teus testes.

## Instalação

Python 3.10 ou superior. Executar estes comandos dentro da pasta `projeto`:

```bash
python -m pip install -r requirements.txt
```

Dependências: NumPy, Pygame e Matplotlib. Não é necessário instalar neat-python,
nem para carregar os dois modelos antigos incluídos.

## Treinar e comparar os dois NEAT

Estes são comandos para executar localmente, não resultados já obtidos.
O exemplo usa 30 gerações, população 50, duração 200 s e sementes 101–104,
como os históricos recebidos. Ambos avaliam 6 000 episódios de treino.

```bash
python treinar.py --rede neat --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede neat_recorrente --geracoes 30 --populacao 50 --duracao 200 --processos 4
python avaliar.py --redes neat neat_recorrente --duracao 300 --processos 4 --saida resultados_comparacao_manual
```

O avaliador inclui sempre Random Walk e RW + Feromonas. Com os dois NEAT,
20 sementes e as 10 condições predefinidas, são 800 simulações de avaliação.
Para apenas o cenário nominal, acrescentar `--testes desempenho`.

Abrir `resultados_comparacao_manual/relatorio.html` depois da avaliação. Os
CSV/JSON incluem a diferença **NEAT Recorrente menos Neuroevolução** (o nome
interno mantido para NEAT feedforward), por condição, com IC95% emparelhados.
Valores negativos em tempo/energia favorecem a recorrente; em entregas, positivos.

## MLP e os três modos

```bash
python treinar.py --rede mlp --geracoes 30 --populacao 50 --duracao 200 --processos 4
python avaliar.py --duracao 300 --processos 4
```

Sem `--redes`, a avaliação pede os três modelos novos e inclui os dois controladores
manuais: 1 000 simulações na bateria completa. Um modelo solicitado em falta provoca
um erro explícito, a menos que se use `--permitir-modelos-em-falta`.

Para reutilizar a MLP antiga, sem a apresentar como treinada pelo motor novo:

```bash
python avaliar.py --redes neat neat_recorrente mlp --genoma-mlp melhor_genoma_mlp.pkl
```

A origem antiga fica assinalada nos metadados e avisos. Para comparar algoritmos
de treino, treinar também uma MLP nova com o mesmo orçamento e sementes.

## Ficheiros gerados

Os nomes novos evitam substituir os modelos e históricos recebidos.

| `--rede` | Modelo | Histórico | Configuração efetiva |
|---|---|---|---|
| `neat` | `melhor_genoma_neat_manual.pkl` | `historico_treino_neat_manual.json` | `config_treino_neat_manual.ini` |
| `neat_recorrente` | `melhor_genoma_neat_recorrente.pkl` | `historico_treino_neat_recorrente.json` | `config_treino_neat_recorrente.ini` |
| `mlp` | `melhor_genoma_mlp_manual.pkl` | `historico_treino_mlp_manual.json` | `config_treino_mlp_manual.ini` |

Um novo treino da mesma arquitetura na mesma pasta substitui os seus resultados.
Para conservar várias execuções, usar `--pasta-saida` e `--semente-evolucao`:

```bash
python treinar.py --rede neat --semente-evolucao 2027 --pasta-saida experiencias/neat_2027
python treinar.py --rede neat_recorrente --semente-evolucao 2027 --pasta-saida experiencias/recorrente_2027
python avaliar.py --redes neat neat_recorrente --genoma experiencias/neat_2027/melhor_genoma_neat_manual.pkl --genoma-recorrente experiencias/recorrente_2027/melhor_genoma_neat_recorrente.pkl --saida resultados_2027
```

As configurações de entrada são `neat_config.ini`, `neat_recorrente_config.ini`
e `mlp_config.ini`. Os `config_treino*.ini` são snapshots de saída, não os ficheiros
que `treinar.py` lê. O novo leitor rejeita opções não suportadas; os snapshots
antigos da biblioteca foram preservados apenas como registo histórico.

## Visualização

```bash
python main.py
```

Teclas do menu:

1. Random Walk.
2. RW + Feromonas.
3. NEAT manual feedforward.
4. MLP.
5. NEAT recorrente.

Os botões neuronais precisam do respetivo modelo treinado. Também se pode clicar.
Para escolher modelos noutra pasta ou visualizar os antigos:

```bash
python main.py --genoma experiencias/neat_2027/melhor_genoma_neat_manual.pkl --genoma-recorrente experiencias/recorrente_2027/melhor_genoma_neat_recorrente.pkl
python main.py --genoma melhor_genoma.pkl --genoma-mlp melhor_genoma_mlp.pkl
```

Durante a simulação: C muda cenário, O obstáculos, N semente, A número de agentes,
B perturbação sensorial, R repete as mesmas condições, M regressa ao menu.
C/O/N/A/B/R criam uma nova simulação, incluindo memória recorrente nova a zero.
Espaço pausa; P muda a velocidade de reprodução; S/F/T/H controlam a apresentação.
Acelerar a reprodução mantém o passo físico de 0,05 s e não altera a recorrência.

## Implementação do NEAT manual

- `simulacao/neat_manual.py`: genes dos nós e ligações, inovação histórica,
  cruzamento, mutação, prevenção de ciclos e distância de compatibilidade.
- `simulacao/evolucao.py`: população, especiação, sharing, seleção, elitismo,
  estagnação e controlo do tamanho da população.
- `simulacao/config_neat.py`: parâmetros e leitura/validação dos INI.
- `simulacao/rede_neuronal.py`: ordenação do grafo, inferência NumPy feedforward
  e recorrente, gravação e importação dos modelos antigos.
- `simulacao/rede_mlp.py`: especialização de topologia fixa.
- `treinar.py`: avaliação do enxame por genoma, multiprocessamento e históricos.

O registo de inovações pertence à população e dura todo o treino. A mesma ligação
recebe o mesmo identificador, e a divisão da mesma ligação reutiliza o identificador
do novo nó e das duas novas ligações. A MLP começa com IDs ocultos comuns.

O cruzamento alinha genes de ligação pelas inovações. Genes exclusivos são herdados
do progenitor mais apto; num empate, cada exclusivo de ambos tem probabilidade 1/2.
Genes homólogos são escolhidos uniformemente. Se um dos pais desativou uma ligação,
a probabilidade de a manter desligada é configurável (0,75 por omissão). A união de
dois grafos feedforward também é verificada para impedir ciclos ativos.

Mutação: perturbação gaussiana ou reinicialização de pesos/vieses, ativação/desativação
de ligações, adição de ligação e divisão de uma ligação por um novo nó. As taxas de
eliminação de nós e ligações estão implementadas, mas começam a zero. Na MLP, a
configuração e o método de mutação mantêm a estrutura fixa e as ligações ativas.
Adicionar um nó introduz uma nova não linearidade tanh; não preserva exatamente a
função anterior, mesmo com pesos 1 e peso original nas duas novas ligações.

Compatibilidade: excesso e disjunção de inovações normalizados pelo maior número
de ligações, mais diferenças médias de pesos, ativação das ligações e vieses dos
nós homólogos. Cada espécie mantém um representante e histórico de estagnação.
O limiar é ajustado entre gerações para aproximar o número de espécies de 5.
Representantes sobreviventes são preservados; aumentar o limiar não funde espécies
existentes automaticamente. A estagnação remove espécies sem progresso, exceto
as melhores protegidas. Se não couberem as quotas mínimas, sobrevivem as melhores.

A atribuição de descendentes usa fitness normalizada com sharing por dimensão de
espécie. Quotas inteiras são distribuídas por maiores restos, mantendo exatamente
a população pedida. Os melhores indivíduos por espécie passam sem mutação.
Os pais são escolhidos na fração superior de cada espécie. O motor tem um RNG
privado, separado dos RNG do simulador e das perturbações dos sensores.

## Semântica da recorrência

A configuração recorrente permite ciclos e inicia também laços próprios nos nós
internos/saídas existentes, com pesos pequenos. Esses laços são ligações evolutivas
normais, que podem ser alteradas/desativadas. A versão feedforward não os permite.

Cada decisão aplica uma atualização síncrona:

```text
h(t) = tanh(2.5 * (bias + response * (x(t) @ W_in + h(t-1) @ W_rec)))
```

`h` inclui nós ocultos e saídas. As entradas sensoriais são as atuais; todas as
ligações entre nós internos/saídas usam o estado anterior, incluindo as ligações
entre camadas. Assim, caminhos internos mais longos introduzem atraso temporal.
Não se itera a rede até estabilizar. São calculadas sempre as seis saídas e só
depois se selecionam as três correspondentes à carga do agente.

Cada agente tem um vetor de estado próprio. Apenas as matrizes imutáveis são
partilhadas, para evitar duplicar parâmetros. A memória conserva-se durante as
mudanças procura/regresso, mas é reiniciada em cada episódio. Os pesos permanecem
fixos durante cada avaliação; não existe aprendizagem online nem plasticidade.

O genoma guarda explicitamente a arquitetura, evitando carregar uma recorrente
como feedforward. A memória transitória não é serializada no modelo nem passada
entre agentes ou sementes. O genoma neutro tem pesos e vieses zero, incluindo
ligações recorrentes, pelo que mantém a referência RW + Feromonas.

O passo de avaliação importa: mudar 0,05 s altera a escala temporal da RNN.
O avaliador avisa quando o passo difere do registado no treino. O treino usa
`PASSO = 0.05`. Os indicadores de memória local que já existiam nas 28 entradas
continuam presentes em ambos os modos, para isolar esta alteração de arquitetura.

## Modelos antigos e limitações

Os dois modelos recebidos e os históricos/resultados antigos foram conservados
sem alterações. O carregador reconhece `neatpython_v1` e `mlp_fixa_v1` e importa
os seus dados para os genes próprios, mantendo os parâmetros de inferência.
Não importa `neat` durante esta operação. O carregamento legado não foi executado
nesta entrega. As classes serializadas aceites são enumeradas no carregador.

A inferência feedforward mantém tanh(2,5z), o uso do parâmetro `response` e a
convenção anterior de deixar nós sem entradas ativas a zero. Não se garante
reprodução bit a bit em máquinas/versões NumPy diferentes. A evolução manual é
um algoritmo próprio com escolhas documentadas, não uma conversão dos treinos
antigos. Guardar o melhor genoma não é um checkpoint da população: não existe
retoma do treino nem se deve cruzar genomas de populações diferentes, cujos
registos de inovação são independentes.

A comparação continua a usar sensores locais e o mesmo controlador base de
feromonas. A fitness escalar e os seus pesos foram preservados. Os testes de
obstáculos colocam os obstáculos antes da execução; não são obstáculos móveis.
A carga mantém-se em 36 recursos para N=10, 50 e 200. Não há colisões entre agentes.

O README recebido está em `README_versao_anterior.md` apenas como histórico;
alguns scripts aí referidos já não existiam no ZIP original. Os comandos válidos
para esta entrega são os deste README. Os PDFs do artigo não foram atualizados.
