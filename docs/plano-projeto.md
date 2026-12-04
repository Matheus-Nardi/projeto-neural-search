# Plano do projeto (definido em 26/11/2026)

Ponto de partida para a implementação. Meta: algo ambicioso, porém **fazível** até **04/12/2026**.
Ideia central: a demo **mostra o experimento ao vivo**, e cada função da tela responde a uma pergunta da avaliação.

As decisões sobre dados (catálogo, consultas, relevância, divisão temporal) estão em `diario-exploracao.md` e `relatorio/02-dados.md`.

**Execução:** o desenvolvimento é multiagente no Orca. As tarefas, dependências, status e esquemas detalhados dos arquivos estão em `tarefas.md`; onde divergirem do resumo abaixo, vale `tarefas.md`.

## Situação em 26/11

- Exploração e decisões sobre os dados: praticamente fechadas.
- Esqueleto criado (`src/`, `artefatos/`, `.gitignore`, `README.md`) e Git no branch `main` com o commit inicial. Remoto privado desde 26/11: `Matheus-Nardi/projeto-neural-search` (Italo convidado). Os arquivos gerados em parquet ficam em `artefatos/`.
- Fundação, arquivos base, métricas e loja prontos (T00, T01, T03, T04); motores léxicos e popularidade prontos (T02).
- O Italo tem trabalho de motor neural na máquina dele (a seção 5 do Documento de Escopo cita TF-IDF, BM25, BGE-M3, Qdrant e testes com parte dos dados). **Ainda não recebido nem conferido.**
- A mensagem de alinhamento para o Italo foi redigida; a resposta dele está pendente.

## Divisão de trabalho

**Matheus (CPU):** arquivos base em parquet, popularidade, BM25, script de métricas, comparação exata x ANN, front da demo.
**Italo (máquina melhor):** embeddings, Qdrant, busca neural; reranker se sobrar tempo.

O Italo vetoriza a partir dos arquivos base, para os dois usarem os mesmos dados.

## Stack

- **FastAPI + Jinja2 + HTMX**, CSS próprio ou Tailwind. Parquet + DuckDB. (Angular descartado pelo escopo; Streamlit descartado por preferência do Matheus.)
- Se o front ficar ruim ou fora do pretendido, dar um passo atrás.
- Visual inspirado em loja online, com nome próprio (**Amazontins**, escolhido em 26/11), aviso de demo acadêmica e sem logotipo da Amazon.
- FAISS para Flat x ANN (HNSW, IVF); Qdrant no motor do Italo.
- Docker Compose para a demo (`web` + `qdrant`), tarefa T12. Referência visual do front em `design/amazon.design.md`.

## Estrutura de código

```
src/
  dados/       gera catalogo, consultas e popularidade
  busca/       popularidade.py, bm25.py, neural.py
  avaliacao/   metricas.py
  web/         main.py, rotas, templates/, static/
```

Todo motor segue o mesmo contrato, `buscar(consulta, k) -> list[Resultado]`, usado pela avaliação e pelo site.
A latência é medida num script separado, direto no motor e sempre na mesma máquina.

## Contrato de dados

| Arquivo | Conteúdo |
|---|---|
| `catalogo` | jogos: `parent_asin`, texto (título + features + descrição), imagem, preço, nota média no treino |
| `consultas_val`, `consultas_test` | `query_id`, texto da review, `parent_asin` relevante; sem texto repetido do mesmo usuário no mesmo jogo |
| `popularidade` | contagem por jogo, só no treino |
| `resultados/<metodo>` | `query_id`, `parent_asin`, `posicao` (top 100) |
| vetores (do Italo) | `.npy` do catálogo e das consultas, cada um com a lista de IDs na mesma ordem |

Conferência: cerca de 46,5 mil jogos e 12.085 consultas de teste após a deduplicação.
Com um item relevante por consulta, Recall@K = HitRate@K.

## Rotas da demo

| Rota | Função |
|---|---|
| `/` | Loja com os populares |
| `/buscar?q=...&metodo=...` | Resultados da busca |
| `/jogo/{parent_asin}?q=` | Detalhes do jogo e peso de cada termo no TF-IDF e no BM25 |
| `/comparar/{query_id}` | Métodos lado a lado, destacando o jogo correto |
| `/metricas` | Tabelas e gráficos |

## Pacote principal

| Destaque | O que aparece | Responde a | Esforço |
|---|---|---|---|
| Arena de busca | BM25, neural e híbrido lado a lado, jogo correto destacado, tempo de cada um | Pergunta 1 | Baixo |
| Busca híbrida | BM25 + neural com Reciprocal Rank Fusion | Seções 3 e 6 | Baixo |
| Controle de ANN | Slider de `efSearch` com ANN Recall e latência no gráfico | Pergunta 2 | Médio |
| Busca em português | Consulta em PT achando jogos descritos em inglês (BGE-M3). Só demonstração, não avaliada | Seção 6 | Quase zero |
| Modo "sem cola" | Esconde o nome do jogo nas consultas e mede a queda de cada método | Pergunta 3 | Médio |

**Extras, só se sobrar tempo:** reranker nos top 100; consultas reescritas por LLM (como no Amazon-C4); "por que este resultado?".
**Fora do escopo:** chatbot, login, recomendação personalizada, mapa 3D de embeddings.

## Cronograma com corte

| Até | Entrega | Se atrasar |
|---|---|---|
| 27/11 | Estrutura, Git, arquivos base, BM25 e loja funcionando | Nada é cortado |
| 29/11 | Métricas, neural plugado, arena e híbrido | "Sem cola" sai da tela e fica só no relatório |
| 30/11 | ANN com slider | Vira gráfico estático |
| 01/12 | Extras | Pulam todos |
| 02–03/12 | Relatório, fluxogramas, slides e ensaio | Sem funcionalidade nova |

## Próximo passo

- **Feito (26/11):** T00, T01 e T03 integradas no `main`; arquivos base em `artefatos/`.
- **Decidido:** limpar o HTML dos textos (feito); Recall@100 e NDCG@10 como métricas principais, por enquanto.
- **Feito:** T02 integrada (baselines na validação). T13 integrada (itens suspeitos). **Decidir:** ver `pendencias.md`.
- **Feito (26/11):** BM25 e TF-IDF ajustados na validação e adotados (Recall@100: BM25 0,381; TF-IDF 0,360).

- **Feito (26/11):** T14, página de detalhes com a explicação léxica (substitui o link para a Amazon).
- **Feito (26/11):** acabamento visual da loja (`src/web/static/polimento.css`, fonte Figtree local): topo em uma linha, destaque com capas, cards novos, método em botões e as 3 palavras que mais pesaram em cada resultado.
- **Feito (26/11):** página de detalhes simplificada: método usado na busca em destaque, barra com a composição do score por termo (mesma cor no texto), cálculos e comparação recolhidos.

- **Feito (26/11):** T09, modo "sem cola" na validação (nas 456 consultas que citam o título, Recall@100 do BM25 cai de 0,888 para 0,386; na validação inteira, de 0,381 para 0,365).

- **Feito (26/11):** rascunho da seção 3 (`relatorio/03-metodos.md`), enviado ao Google Docs; fluxograma, neural e híbrido pendentes.
- **Feito (26/11):** seção 3.6 (demo) no texto local e no Google Docs, com capturas novas.
- **Decidido (27/11):** escopo da comparação: TF-IDF, BM25 e **BGE-M3** (denso, único modelo neural, limite de 2.048 tokens), cada um **sem** e **com** reviews do treino (10 mais votadas por jogo, até 500 caracteres cada). MiniLM e BLaIR saem do plano principal (MiniLM como reserva se o BGE-M3 não rodar até 28/11).
- **Feito (27/11):** T15, catálogo com as reviews mais votadas (`artefatos/com_reviews_uteis/`) e TF-IDF e BM25 na validação (Recall@100: BM25 0,449; TF-IDF 0,428). Branch integrado no `main`. **Falta:** enviar o catálogo ao Italo.
- **Feito (27/11):** T16, aba "Comparar texto" na página do jogo (texto sem e com reviews, partes identificadas). Requer `python -m src.dados.segmentos`.
- **Feito (27/11):** T08, parte 1: página `/metricas` comparando sem e com reviews (validação). **Falta:** `/comparar` e a revisão da dupla nas duas telas.
- **Feito (29/11):** `/metricas` redesenhada (cards, gráficos com cor por versão do texto e aviso de *cold-start*) e barra de score removida dos cards.
- **Feito (29/11):** T17, opção "Sem reviews | Com reviews" em `/buscar`, com subiu, caiu e entrou. O índice com reviews é montado no primeiro uso; para montar na subida, `PROJETO_REVIEWS_NA_SUBIDA=1`.
- **Feito (30/11–02/12):** embeddings do Italo (BGE-M3 base, F2 e F2_rev, sem e com reviews; validação e teste) em `artefatos/vetores/`.
- **A decidir:** montar o índice com reviews sempre na subida; recolher o IC e as métricas secundárias na tela; unificar cores e formato pt-BR.
- **Decidido (01/12):** relatório enxuto (cerca de 14 páginas de texto, foco em figuras e diagramas), revisado **seção por seção no próprio Google Docs**; figuras e diagramas são inseridos à mão por Matheus.
- **Feito (01/12):** seções 1 e 2 enxutas aplicadas no Google Docs (faltam as figuras e a atualização do sumário). **Próximo:** seção 3.
- **Feito (01/12):** seção 3 enxuta aplicada no Google Docs, com capturas novas da demo; neural, híbrido e Figuras 3 a 6 a inserir. **Decidido (01/12, Matheus):** não medir ANN com modelo substituto (MiniLM) nem dados que não representem o cenário real; a seção 4 espera os vetores do BGE-M3.
- **Feito (01/12):** seção 7 aplicada no Google Docs; Figura 7 a inserir. **Próximo:** seção 5.
- **Respondido pela professora (01/12):** na atividade, o teste A/B é "uma comparação entre algoritmos/métricas para verificar a relevância e grau de certeza do seu resultado". A 7.3 passou a ser a comparação pareada entre alternativas, com IC de 95%.
- **Feito (02/12):** I03 com 83 rodadas na validação (`docs/notas/I03.md`), incluindo a grade BM25 × neural. Decisões D1-D11, E1 e E2 em `docs/notas/I02-plano-execucao.md`: **BGE-M3 ajustado (F2)** como modelo neural principal; lista do teste aprovada pela dupla.
- **Feito (02/12):** busca neural (F2, Qdrant) e híbrida na demo, também com reviews (T06, T07); página `/experimentos`; os 3 jogos sem título ficam fora só da demo.
- **Feito (02/12):** T05, busca exata × ANN com os vetores da F2: exata 16 ms por consulta; HNSW 0,7 ms com Recall@100 real 0,619 contra 0,623; PQ 35× menor e perde 0,073 (`src/ann/`, `docs/figuras/ann_recall_latencia.png`).
- **Feito (02/12):** reranker sem treino e ajustado em todas as 1ª etapas (validação): ajuda os métodos fracos, piora a F2 sozinho; a fusão com a F2 dá +0,015 de NDCG@10, fora do teste (proposta de A/B na seção 7).
- **Feito (02/12):** T11, teste rodado uma única vez (`docs/notas/T11-teste.md`): F2 0,620 / 0,287; BM25 0,396 / 0,140; BGE-M3 sem ajuste 0,329 / 0,134.
- **Feito (03/12):** branch do Italo integrado no `main` local. A seção 3 ficou na versão enxuta; a versão longa dele está em `git show ced5d29:docs/relatorio/03-metodos.md`. A demo roda na máquina do Italo.
- **Feito (03/12):** nomes claros em `/experimentos` e `/metricas`, com legenda: BGE-M3 base = **neural original**; F2 = **neural ajustado**; F2_rev = neural ajustado + treino extra com reviews; BM25 ajustado = BM25 com pesos aprendidos; H3 (o da demo, sem reviews) = híbrido simples; H7 (o do teste) = híbrido de 3 listas; rodadas A, T1, T2, T4, T6 e F = versões 1 a 6, e F2 = versão 7. Usar os mesmos nomes no relatório; código e arquivos mantêm os internos.
- **Feito (03/12):** seção 5 e Apêndice A aplicados no Google Docs, com a Figura 8 inserida. **Decidido:** figura conta a história, uma tabela pequena no texto e tabelas completas no apêndice; mesmo formato nas seções 4, 6 e 7.
- **Feito (03/12):** seção 4 e Apêndice B aplicados no Google Docs; Figura 7 (`figuras/relatorio/ann_resumo.png`) a inserir. Tempo total da busca neural medido na demo: mediana de 74 ms (consulta curta) e 101 ms (avaliação inteira).
- **Feito (03/12):** seção 3 atualizada no Google Docs (ajuste fino, híbridos e *reranker*); Quadros 6 e 7 antigos viraram 7 e 8. Seção 6 aplicada (Figura 9, `figuras/relatorio/palavras_em_comum.png`, a inserir).
- **Feito (03/12):** seção 7 reescrita e aplicada: o estudo inteiro apresentado como uma série de testes A/B, com o teste final. **Decidido (Matheus):** sem proposta de teste com usuários.
- **Feito (03/12):** conclusão (seção 8) aplicada no Google Docs e seção 1 atualizada (neural original e ajustado, híbrido, testes A/B). Texto do relatório completo.
- **Feito (03/12):** revisão de formatação no Google Docs: corpo em 12 pt, títulos em 12 pt, fontes `Elaborado pelos autores (2026)` separadas das notas, tabelas sem bordas laterais e quebras de página (31 páginas). **Falta (à mão):** numeração de página e atualização do sumário.
- **Decidido (03/12):** a demonstração saiu da seção 3 e virou o **Apêndice C** no Google Docs (Figuras 8 e 9; as antigas 7, 8 e 9 viraram 5, 6 e 7). Conclusão enxugada para uma página. Os nomes de arquivos em `docs/figuras/` e os `.md` do relatório mantêm a numeração antiga.
- **Em teste (03/12):** explicação visual do neural na página do jogo (mapa de vizinhos, palavras e trechos), no branch `feat/explicacao-neural`. Falta o Italo conferir com o modelo real (resultado e tempo) antes de integrar.
- **Feito (03/12):** os quatro aspectos da arquitetura pedidos pela professora (entrada, prioridade, sinais e custo por item) entraram na 3.1 do Google Docs como Quadro 3 (os seguintes subiram um número, até o 9). Figuras 3 e 4 regeradas com os nomes neural original e ajustado; **falta trocá-las à mão** no Google Docs (`figuras/relatorio/arquitetura_busca.png` e `fluxo_experimento.png`).
- **Falta (03/12):** atualizar o sumário, leitura final no Google Docs e ensaio.
- **Decidido e feito (03/12, Matheus):** na demo cada método abre no texto em que se saiu melhor: **BM25 e TF-IDF com reviews** (teste: BM25 Recall@100 0,396 → 0,440; TF-IDF medido só na validação), **neural e híbrido sem** (0,620 contra 0,615). A opção "Texto do jogo" continua valendo para as buscas seguintes; trocar de método volta ao padrão dele. Os índices lexicais com reviews são montados na subida (cerca de 1,4 GB a mais); `PROJETO_REVIEWS_NA_SUBIDA=1` monta todos e `0`, nenhum.
- **Decidido e feito (03/12, Matheus):** a busca da demo abre no **neural** (neural ajustado, o recomendado); sem os vetores na máquina, abre no BM25. O card de abertura passou a convidar a buscar também em português.
- **Feito (03/12):** slides da apresentação no Google Slides (modelo do Slidesgo, 12 slides, encerramento e 1 de reserva), com as falas e o roteiro da demo nas notas do apresentador: https://docs.google.com/presentation/d/1XccSMXK7zk-28SquzxoAqEgLDssYVHjDgOr3tfRF_F4/edit. Formato: cerca de 9 min de slides e 5 de demo, sem alternar. **Falta:** revisão da dupla e ensaio.
- **Feito (03/12):** slides ampliados para acompanhar o relatório (pedido do Italo): de 12 para 22 slides, mais encerramento e reserva. Novos: exploração dos dados, funil do catálogo, "vimos → decidimos", embeddings, ajuste fino, *tuning*, matriz de avaliação, alternativas ao ajuste, índices ANN e testes A/B. TF-IDF incluído no gráfico principal. Falas nas notas (cerca de 19 min, mais 5 de demo). A versão anterior está no Drive, em "Backup 03/12 - slides antes da ampliação". **Falta:** revisão da dupla e ensaio.
- **Decidido e feito (03/12, Matheus):** slides remontados como uma história que responde às três perguntas da avaliação: o neural original perde para o BM25, e vence depois do ajuste. São 20 slides, mais o encerramento, e 9 de reserva com as tabelas e os gráficos detalhados. O exemplo da avaliação passou a ser `val_08709` (Stardew Valley, fora dos 100 primeiros no BM25). Falas reescritas (cerca de 17 min, mais 5 de demo): Apresentador 2 fica com a virada (slides 9 a 15). Versão anterior no Drive: "Backup 03/12 (2) - slides com 22, antes do storytelling". **Falta:** revisão da dupla, o Italo testar a frase do Stardew na demo com o neural e ensaio.
- **Feito (03/12):** slide 8 passou a usar a **validação** (BM25 38%, TF-IDF 36%, neural original 30%, popularidade 6%), para o teste só aparecer no slide 13; slide 16 ganhou o **ANN Recall@100** (93%). Falas ajustadas. Versão anterior no Drive: "Backup 03/12 (3)". **Conferido na demo do Italo:** na `val_08709`, o Stardew Valley fica em **53º** no neural ajustado (sem reviews) e fora dos 100 no BM25; é acerto no Recall@100, mas não aparece na tela (20 resultados). Para a demo ao vivo, candidata: `val_00503` (Animal Crossing: 2º no neural, fora dos 100 no BM25 sem e com reviews).
- **Decidido e feito (03/12, Matheus):** slide 20 usa a busca "cozy farming simulation and pixel art", **com reviews** nos dois métodos (Stardew Valley em 1º no neural, fora dos 100 no BM25). A busca em português ficou no roteiro da demo, nas notas do slide.
- **Feito (03/12):** `README.md` reescrito (apresentação, resultados do teste, capturas da demo e como rodar); imagens em `figuras/readme/`.

## Pendências

Sugestões aguardando avaliação e próximas tarefas: [`pendencias.md`](pendencias.md).

- ~~Italo: modelos usados~~: BGE-M3 (base e ajustado), embeddings completos (catálogo, validação e teste), ver `notas/I01.md` e `I02.md`.
- Confirmar com a professora se a demo conta para a nota.
- Documento de Escopo, seção 5: trocar o exemplo em português por um real e incluir o baseline de popularidade.
