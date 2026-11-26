# Projeto A2 — Neural Search em Sistemas de Recomendação

Disciplina: Tópicos Especiais em Sistemas de Recomendação 2026/2 (UNITINS) — Profa. Msc. Tamirys Virgulino Dupla: Matheus Nardi e Italo Vieira Entrega/apresentação: **04/12/2026** — vale a nota única do semestre. Idioma de trabalho: português (o dataset está em inglês).

## Fase atual: IMPLEMENTAÇÃO (desde 26/11/2026)

A exploração terminou. **Antes de trabalhar, siga o plano abaixo** (stack, divisão com o Italo, contrato de dados, cronograma e próximo passo). Onde este arquivo divergir do plano (ex.: demo em Streamlit, decisões em aberto), **vale o plano**.

@docs/plano-projeto.md

Ao ajudar:

- Explique o que fizer. Matheus está consolidando os conceitos e precisa defender cada número e escolha na apresentação.
- Mantenha `docs/plano-projeto.md` atualizado quando uma entrega for concluída ou o plano mudar.
- Todo achado relevante deve ser registrado em `docs/[diario-exploracao.md](http://diario-exploracao.md)` no formato **"vi X → decidimos/precisamos decidir Y"** (isso vira a seção 2 do relatório).
- Ao sugerir uma decisão, diga qual seção do relatório ela alimenta.

## Pergunta base (da professora)

> Como escolher poucos itens relevantes num catálogo enorme, rápido o bastante para o usuário não esperar?

## Perguntas que norteiam a avaliação

1. A busca neural recupera itens mais relevantes do que as alternativas simples?
2. Quanto se perde ao usar busca aproximada (ANN) no lugar da busca exata, e quanto se ganha em velocidade?
3. Os resultados são confiáveis, ou podem estar inflados por vazamento de dados, viés ou métrica mal escolhida?

## Entregáveis

Relatório + Código + Apresentação. A avaliação do andamento é pela documentação. O produto final é um **estudo comparativo/experimento** (não um app como na A1): a resposta à pergunta base com evidências. Uma demo simples (ex.: Streamlit) é opcional — confirmar com a professora.

Estrutura mínima do relatório:

1. Caso de uso e pergunta base aplicada
2. Dados, definição de relevância e divisão temporal
3. Baselines e modelo neural (geração de candidatos e ranking)
4. Busca exata contra ANN: ANN Recall e latência
5. Resultados pela matriz de avaliação: recuperação, ranking e qualidade da lista
6. Benefícios: o que explica o ganho
7. Ameaças à validade e proposta de teste A/B
8. Conclusão: a resposta à pergunta base para este caso

A professora também espera fluxogramas: da arquitetura de recomendação e do código.

## Dataset

Amazon Reviews 2023 (McAuley Lab, UCSD) — recorte **Video Games**.

- Site: [https://amazon-reviews-2023.github.io/](https://amazon-reviews-2023.github.io/) · HF: `McAuley-Lab/Amazon-Reviews-2023`
- Dois arquivos `.jsonl.gz`: reviews (rating, title, text, user_id, parent_asin, timestamp, verified_purchase, helpful_vote…) e metadados dos itens (title, description, features, price, images…).
- Arquivos grandes: ler em streaming / por amostra; não abrir descompactado em editor.
- O dataset oferece splits padrão (incluindo por timestamp) — verificar e considerar usar.

## Conceitos-chave (como já foram explicados ao Matheus)

- **Arquitetura em duas etapas**: geração de candidatos (embeddings + busca vetorial; prioriza velocidade e cobertura) → ranqueamento (sinais ricos: popularidade, recência, nota, diversidade).
- **TF-IDF** = vetor esparso, uma dimensão por palavra → busca léxica (baseline, já visto na A1).
- **Embedding** = vetor denso onde posição = significado, aprendido por treino contrastivo (aproximar pares positivos, afastar negativos). Pares de texto → proximidade semântica; pares de comportamento (co-consumo) → proximidade de gosto (≈ filtragem colaborativa).
- Consulta e itens devem ser vetorizados **pelo mesmo modelo**.
- **ANN Recall** (ANN vs busca exata) ≠ **Recall@K** de recomendação (vs o que o usuário consumiu).
- Matriz de avaliação: recuperação (Recall@K, HitRate@K), ranking (NDCG@K, MRR), qualidade da lista (cobertura, diversidade, novidade).

## Direções já discutidas (não decididas)

- Baselines: popularidade, TF-IDF/BM25; neural; opcionalmente híbrido.
- Modelos de embedding: comparar um genérico (`all-MiniLM-L6-v2`) com o especializado **BLaIR** (treinado pelo mesmo laboratório neste dataset). ⚠️ Risco de vazamento: BLaIR foi treinado com dados deste dataset — checar o período e documentar na seção 7.
- Índices: FAISS (biblioteca em memória) para comparar busca exata (Flat) vs ANN (HNSW, IVF, PQ).
- Divisão temporal obrigatória (treino = passado, teste = futuro).

## Decisões em aberto (a exploração deve informar)

1. Enquadramento: **busca** (texto → jogos) ou **recomendação** (histórico do usuário → jogos)? Ideia: usar texto de review como consulta e o item avaliado como relevante (como o Amazon-C4).
2. Filtrar só jogos? A categoria pode incluir consoles, controles e acessórios.
3. Definição de relevância (ex.: nota ≥ 4? só 5?) — depende da distribuição das notas.
4. Recorte de usuários/itens (ex.: k-core) e ponto de corte temporal.
5. Que texto representa o item (title + description + features?) e como tratar itens sem texto.

## Roteiro de exploração

1. Ler página do dataset e seção de dados do paper do BLaIR (campos, splits).
2. Olhar 10–20 registros brutos de cada arquivo: tipos de item, qualidade das descrições, tom das reviews.
3. Medir: nº de reviews/usuários/itens; distribuição de notas; reviews por usuário; reviews por item (concentração/popularidade); reviews por ano; campos de texto vazios.
4. Fechar o enquadramento (decisão 1) com base no que foi visto.

## Sobre o Matheus

Dev com background em Java/Spring Boot + Angular; prefere o ecossistema Java, mas o projeto usará Python (FAISS, sentence-transformers). Aprende melhor por contraste e exemplos concretos; relacione com Mineração de Dados (cosseno, k-means, vetorização) quando ajudar.