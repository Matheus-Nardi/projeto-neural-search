<div align="center">

# 🎮 Amazontins

**Busca neural de jogos: descreva com suas palavras, encontre entre 46.533.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![HTMX](https://img.shields.io/badge/HTMX-3366CC?logo=htmx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logo=qdrant&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)

[Resultados](#-resultados) · [Demo](#-a-demo) · [Como funciona](#-como-funciona) · [Como rodar](#-como-rodar) · [Documentação](#-documentação)

<img src="docs/figuras/readme/busca_neural.webp" width="900" alt="Busca neural por 'relaxing farming game to play with friends', com várias edições de Stardew Valley entre os primeiros resultados">

</div>

## 💡 O projeto

> **Como escolher poucos itens relevantes num catálogo enorme, rápido o bastante para o usuário não esperar?**

Este repositório responde à pergunta com um **estudo comparativo** e uma **loja de demonstração**, que executa os métodos ao vivo. Usamos o recorte *Video Games* do [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/): o texto de uma avaliação faz o papel da busca, e o jogo avaliado é a resposta correta.

Comparamos popularidade, TF-IDF, BM25, busca neural (BGE-M3, original e ajustado por nós) e busca híbrida, sempre com as mesmas consultas e o mesmo catálogo.

| Pergunta | Resposta curta |
|---|---|
| A busca neural recupera itens mais relevantes? | **Sim, depois do ajuste ao domínio.** O modelo original perde para o BM25; o ajustado acha o jogo certo em 62 de cada 100 buscas, contra 40. |
| Quanto custa usar busca aproximada (ANN)? | **Quase nada.** O HNSW é cerca de 23 vezes mais rápido e deixa de achar o jogo certo em só 4 de cada 1.000 buscas. |
| Os resultados são confiáveis? | **Sim, dentro do que foi medido.** A divisão é temporal, e o teste foi rodado uma única vez. As consultas, porém, são simuladas ([limitações](#limitações)). |

## 📊 Resultados

Medidos em **12.085 consultas de teste**, todas posteriores ao período de treino.

<div align="center">
<img src="docs/figuras/relatorio/resultados_teste.png" width="820" alt="Porcentagem das buscas com o jogo certo entre os 100 primeiros: popularidade 5%, neural original 33%, BM25 40%, BM25 com todas as avaliações 46%, neural ajustado 62%, híbrido com popularidade 64%">
</div>

| Método | Recall@100 | NDCG@10 | Recall@100 em jogos novos |
|---|---:|---:|---:|
| Popularidade | 0,055 | 0,008 | 0,000 |
| Neural original (BGE-M3) | 0,329 | 0,134 | 0,358 |
| TF-IDF | 0,361 | 0,108 | 0,398 |
| BM25 | 0,396 | 0,140 | 0,445 |
| BM25 com todas as avaliações | 0,461 | 0,175 | 0,409 |
| **Neural ajustado** ⭐ | **0,620** | **0,287** | **0,633** |
| Híbrido com popularidade | 0,636 | 0,279 | 0,597 |

- **Recall@100**: em que parte das buscas o jogo certo está entre os 100 primeiros.
- **NDCG@10**: quão perto do topo ele aparece, entre os 10 primeiros.
- **Jogos novos**: sem nenhuma avaliação no treino. São 52% das consultas de teste.

O híbrido encontra um pouco mais, mas piora o topo da lista e os jogos novos. Por isso, o recomendado é o **neural ajustado**. A tabela completa, com intervalos de confiança de 95%, está em [T11-teste.md](docs/notas/T11-teste.md).

### De onde vem o ganho

O BM25 só encontra um jogo quando a busca repete palavras do texto dele. O ajuste fino ensinou o modelo a ligar **a linguagem de quem joga** à **linguagem da loja**, e a maior diferença aparece quando as duas têm poucas palavras em comum.

<div align="center">
<img src="docs/figuras/relatorio/palavras_em_comum.png" width="820" alt="Acerto do BM25, do neural original e do neural ajustado conforme as palavras em comum entre a busca e o texto do jogo">
</div>

### Busca exata × aproximada

<div align="center">
<img src="docs/figuras/relatorio/ann_resumo.png" width="820" alt="Comparação entre busca exata, HNSW, IVF e IVF-PQ em tempo, parte da lista exata mantida e acerto">
</div>

Com o HNSW, a procura entre os vetores cai de 15,9 ms para 0,7 ms por consulta. Na demo, uma busca curta leva **74 ms** (mediana, sem a rede), e a maior parte desse tempo é gasta para transformar o texto em vetor.

## 🛒 A demo

<img src="docs/figuras/readme/loja.webp" alt="Página inicial da Amazontins, com sugestões de busca e os jogos mais avaliados">

### Busca em português, catálogo em inglês

A mesma consulta, *"jogo de fazenda relaxante para jogar com amigos"*, nos dois métodos. O BM25 procura as palavras "para", "jogo" e "com"; o neural entende o pedido. Esse uso é só demonstração e não entrou na avaliação.

| Neural ajustado | BM25 |
|:---:|:---:|
| <img src="docs/figuras/readme/busca_pt_neural.webp" alt="Busca neural em português, com jogos de fazenda nos primeiros resultados"> | <img src="docs/figuras/readme/busca_pt_bm25.webp" alt="BM25 em português, com jogos sem relação com fazenda"> |

### Por que este jogo apareceu?

Nos métodos lexicais, a página do jogo mostra quanto cada palavra pesou na pontuação e onde ela está no texto.

<img src="docs/figuras/readme/explicacao.webp" alt="Página de um jogo com a explicação do BM25: a palavra farming responde por 96% da pontuação">

### E se o texto do jogo incluísse avaliações?

Um botão troca o texto pesquisado, e os selos mostram o que subiu, caiu ou entrou na lista.

<img src="docs/figuras/readme/com_reviews.webp" alt="Busca neural com avaliações no texto do jogo, com selos de subiu, caiu e entrou">

### Os experimentos, na própria tela

`/metricas` compara o texto com e sem avaliações. `/experimentos` reúne o teste final, as versões do ajuste fino, os híbridos e o *reranker*.

<img src="docs/figuras/readme/experimentos.webp" alt="Página de experimentos com o resultado final de cada método no teste">

<sub>Nesta captura, "BGE-M3 base" é o neural original e "F2" é o neural ajustado. As telas atuais já usam os nomes claros.</sub>

## 🧠 Como funciona

Uma busca passa por duas etapas: a **geração de candidatos** reduz 46.533 jogos a 100, e o **ranqueamento** define a ordem.

<div align="center">
<img src="docs/figuras/relatorio/arquitetura_busca.png" width="820" alt="Arquitetura da busca: catálogo, representação e índice; depois consulta, geração de candidatos e ranqueamento">
</div>

### O ajuste fino

O [BGE-M3](https://huggingface.co/BAAI/bge-m3) foi treinado com cerca de **302 mil pares** (avaliação → jogo avaliado), todos do período de treino. A cada par, o treino aproxima o vetor da avaliação do vetor do jogo certo e o afasta de outros jogos, inclusive de alguns parecidos, mas errados. Tudo rodou em uma RTX 3080 de 10 GB.

### Os dados

O recorte original tem 4,6 milhões de avaliações e 137 mil itens. Ficaram no catálogo só os jogos, e a divisão segue o tempo: **aprender com o passado, testar no futuro**.

<div align="center">
<img src="docs/figuras/relatorio/divisao_temporal.png" width="820" alt="Linha do tempo com treino até agosto de 2021, validação até julho de 2022 e teste até março de 2023">
</div>

| Parte | Período | Volume | Uso |
|---|---|---:|---|
| Treino | até 11/08/2021 | 1.391.241 avaliações | popularidade, ajuste fino e texto com avaliações |
| Validação | até 16/07/2022 | 14.595 consultas | escolha de parâmetros e modelos |
| Teste | até 31/03/2023 | 12.085 consultas | medição final, uma única vez |

### Limitações

- As consultas são avaliações reais, escritas depois do uso, e não buscas digitadas em uma loja.
- Só um jogo conta como correto em cada busca; outros jogos adequados contam como erro.
- Algumas avaliações citam o título do jogo (2,7% no teste). O efeito foi medido à parte, na validação.

A discussão completa está na [seção 7 do relatório](docs/relatorio/07-ameacas.md).

## 🚀 Como rodar

Os dados, os vetores e o modelo ajustado **não estão no Git**, por causa do tamanho. Para a demo lexical (popularidade, TF-IDF e BM25), baixe *Video Games* no [site do dataset](https://amazon-reviews-2023.github.io/), descompacte os dois arquivos `.jsonl` em `raw/` e rode:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.dados.gerar            # catálogo, consultas e popularidade
uvicorn src.web.main:app             # http://127.0.0.1:8000
```

A busca neural e a híbrida precisam também de `requirements-neural.txt`, do modelo e dos vetores em `artefatos/`. O processo de treino está em [I02.md](docs/notas/I02.md), e os demais experimentos, nas [notas técnicas](docs/notas/).

## 📁 Estrutura

```
src/
├── dados/       catálogo, consultas, popularidade e texto com avaliações
├── busca/       popularidade, TF-IDF, BM25, neural e híbrido
├── neural/      pares de treino, ajuste fino, vetorização, reranker e Qdrant
├── ann/         busca exata × aproximada
├── avaliacao/   métricas, variações e teste final
└── web/         demo (FastAPI + Jinja2 + HTMX)
scripts/         exploração dos dados, tuning e filas de treino
notebooks/       exploração inicial
tests/           testes automatizados
docs/            relatório, notas, diário e figuras
raw/             dados brutos (fora do Git)
artefatos/       arquivos gerados (fora do Git)
```

Todo motor segue o mesmo contrato, `buscar(consulta, k)`, usado tanto pela avaliação quanto pela loja.

## 📚 Documentação

| Documento | Conteúdo |
|---|---|
| [Relatório](docs/relatorio/) | texto por seção, do caso de uso à conclusão |
| [Diário de exploração](docs/diario-exploracao.md) | o que vimos nos dados e o que decidimos |
| [Guia de métricas](docs/guia-metricas.md) | o que cada métrica mede |
| [Notas técnicas](docs/notas/) | uma por tarefa ou experimento |
| [Plano do projeto](docs/plano-projeto.md) | escopo, decisões e andamento |

## 👥 Autores

**Matheus Nardi** e **Italo Vieira**

Projeto A2 de Tópicos Especiais em Sistemas de Recomendação, UNITINS, 2026/2. Professora: Msc. Tamirys Virgulino.

<sub>Demonstração acadêmica, sem vínculo com a Amazon. Dados: Hou *et al.*, [*Bridging Language and Items for Retrieval and Recommendation*](https://arxiv.org/abs/2403.03952), McAuley Lab (UCSD), 2024. As imagens dos produtos pertencem aos respectivos donos.</sub>
