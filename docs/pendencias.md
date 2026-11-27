# Pendências para avaliar (pausa de 26/11/2026)

Sugestões do orquestrador ainda **não decididas**. Quando decidir, registrar no diário e apagar daqui.

## Decisões

| # | Sugestão | Por quê | Recomendação | Seções |
|---|---|---|---|---|
| 2 | Quatro itens duvidosos: `B0721GGGS9`, `B002BSA298`, `B0030H8I4K`, `B003MQMD2W` (detalhes em `notas/T13.md`) | consoles ou sensor com jogo incluído e um estojo com descrição de jogo | não marcar só por virem em pacote; registrar o critério | 7 |
| 3 | Conferir à mão uma amostra dos itens marcados | a conferência foi do agente; 33 jogos reais em 249; limiar de inclusão não uniforme entre categorias | a dupla conferir antes de citar os números | 7 |
| 4 | Fixar versões no `requirements.txt` | reprodutibilidade | antes da T11 | código |

## A fazer

- Revisar em dupla a aba "Comparar texto" e a página `/metricas` (integradas em 27/11).
- BGE-M3 na `/metricas`: rodar `avaliar` com `bge` e `bge_reviews`; falta o IC pareado sem x com reviews.
- Italo (se for usar a aba): rodar `python -m src.dados.segmentos` ou receber `segmentos.parquet`.

- Escopo de 27/11 (sem e com reviews; BGE-M3): levar às seções 2, 3, 5, 6 e 7, incluindo a limitação do `helpful_vote` e o prejuízo aos itens novos.
- Italo: enviar `catalogo_com_reviews.zip` e rodar o BGE-M3 nos dois catálogos (I01).

- Acabamento visual e detalhes integrados no `main` e enviados ao GitHub (26/11): conferir no navegador o efeito do mouse, os botões de método, a busca pela barra do topo e os blocos recolhidos dos detalhes.
- Seção 5: usar os baselines ajustados (diário, "Ajuste final adotado").
- Seção 3 (no Docs e em `relatorio/03-metodos.md`): revisar em dupla; fazer o fluxograma; preencher o neural e o híbrido; conferir as quebras de página das Tabelas 10 e 11.
- Stopwords de 318 palavras removem "call" e "fire": declarar na seção 7 (ou testar uma lista com exceções, só na validação).

- **Explicar no relatório e na apresentação** (pedido de Matheus, 26/11) quais campos dos metadados e das reviews são usados e para quê: a busca compara o texto da review (consulta) só com título + features + descrição do catálogo; o jogo avaliado é o gabarito. Na comparação principal as reviews não são indexadas; na variante "com reviews" (27/11) entram só reviews do treino. Incluir um exemplo real e um diagrama (seções 1, 2 e 3). Seção 1 feita (Figura 1); faltam as seções 2 e 3 e a apresentação.

- Seção 2 do relatório: declarar as 40/42 consultas abaixo de 100 caracteres após limpar o HTML.
- Google Docs: atualizar o sumário; padronizar "reviews"/"avaliações" e a linha "Fonte"; enxugar repetições entre 1.1, 1.3, 2.1, 2.3 e 2.4.
- Seção 7: incluir a mudança nas notas, o pré-treino do BLaIR (`sample_pretraining_data.py`), o efeito da popularidade e o ruído do catálogo (itens retirados da antiga 3.11 do Docs).
- Revisar o rascunho da seção 1 (`relatorio/01-caso-de-uso.md`) e fechar os itens [PENDENTE]: limite de latência e modelo neural.
- Italo: enviar `artefatos/sem_cola/consultas_val_sem_cola.parquet` para medir o neural sem o título; levar a T09 às seções 5 e 7.
- Declarar na seção 7 a limitação dos itens que não são jogos (rascunho: o catálogo usa a categoria "Games" do dataset, que tem erros; os itens foram sinalizados por regra incompleta e não removidos).
- Google Docs: inserir à mão as Figuras 7 a 9 (`figuras/web/`) nos marcadores da 3.6; refazer as capturas quando o neural e o híbrido entrarem na tela.
- Italo: conferir se aceitou o convite e recebeu o recado sobre a I01 (arquivos enviados em 26/11; coluna `id` nos `_ids.parquet`).
- Confirmar com a professora se a demo conta para a nota.

## Próximas tarefas liberadas

| Tarefa | Depende de | Observação |
|---|---|---|
| T05 exata x ANN | nada | pode começar com vetores sintéticos ou MiniLM (exigiria instalar a parte neural) |
| D01 seções 1 e 7 | nada | redação |
| T08 comparar e métricas (web) | T03, T04 (prontas) | demo |
| T06 e T07 neural e híbrido | entrega de Italo | bloqueadas |
