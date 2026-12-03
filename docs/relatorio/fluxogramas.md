# Fluxogramas (rascunho)

> **Status:** 02/12. Figuras geradas em `docs/figuras/fluxograma_arquitetura.png` e `docs/figuras/fluxograma_codigo.png` (Mermaid 11.4.1, renderizado no Chrome sem janela).

## Figura A — Arquitetura de busca (o que acontece numa consulta)

```mermaid
flowchart LR
    U["Usuário digita a busca<br/>(no estudo: o texto de uma avaliação)"] --> V["BGE-M3 ajustado<br/>texto → vetor de 1.024 números"]
    U --> L["BM25<br/>palavras da busca"]
    subgraph C["Etapa 1 · geração de candidatos"]
        V --> I["Índice HNSW (Qdrant)<br/>100 vizinhos mais próximos<br/>ANN: 0,7 ms × 16 ms da exata"]
        L --> IL["Índice invertido<br/>100 jogos com mais palavras em comum"]
        I --> F["Fusão RRF (híbrido, opcional)"]
        IL --> F
    end
    subgraph R["Etapa 2 · ranqueamento (testada)"]
        F --> RR["Reranker cross-encoder<br/>lê busca + jogo juntos"]
    end
    I -->|recomendado| T["Top 10 mostrado ao usuário"]
    RR -.->|proposta de teste A/B| T
    CAT[("Catálogo: 46.533 jogos<br/>vetorizados uma vez")] --> I
    CAT --> IL
```

## Figura B — Fluxo do experimento (código)

```mermaid
flowchart TD
    RAW[("raw/: avaliações e metadados<br/>Amazon Reviews 2023, Video Games")] --> D["src/dados: catálogo, consultas, popularidade<br/>divisão temporal: treino | validação | teste"]
    D --> LEX["src/busca: popularidade, TF-IDF, BM25<br/>parâmetros na validação"]
    D --> P["src/neural/pares: avaliação do treino → jogo"]
    P --> N["src/neural/negativos: jogos parecidos mas errados"]
    N --> FT["src/neural/finetune: ajuste do BGE-M3 em rodadas<br/>(A → T1 → T2 → T4 → T6 → F → F2)"]
    FT --> EX["src/neural/exportar: vetores do catálogo e das consultas<br/>+ top 100 por busca exata"]
    LEX --> VAR["src/avaliacao/variacoes: 83 variações na validação<br/>(avaliações no texto, BM25 ajustado, popularidade, híbridos)"]
    EX --> VAR
    EX --> RRK["src/neural/reranker + rerank_fatorial<br/>reranker em todas as 1ª etapas"]
    EX --> ANN["src/ann/benchmark: exata × HNSW × IVF × PQ"]
    VAR --> LISTA{{"Lista do teste fixada pela dupla"}}
    RRK --> LISTA
    LISTA --> TESTE["src/avaliacao/teste_final<br/>teste lido uma única vez"]
    TESTE --> REL["Relatório: seções 4, 5, 6, 7 e 8"]
    ANN --> REL
    EX --> WEB["src/web: demo Amazontins<br/>neural, híbrido, /experimentos"]
```
