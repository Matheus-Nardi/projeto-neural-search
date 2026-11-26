# Interpretação dos dados: o que a exploração nos diz

Os números vêm de `notebooks/01_exploracao_inicial.ipynb` mais três consultas complementares
(cold start, recorte só de jogos e confirmação do split oficial). A base é completa, sem amostragem.

---

## A conclusão em uma frase

> **Os dados empurram para BUSCA por texto (texto → jogo), e não para recomendação por histórico.**
> Quase ninguém tem histórico, e metade dos jogos do período de teste nem existia no treino.
> Só uma representação baseada no *conteúdo* (texto) consegue lidar com isso, e é exatamente o que
> a busca neural faz bem.

As descobertas abaixo sustentam essa frase, em ordem de importância.

---

## Descoberta 1: os usuários quase não têm histórico

| Número | Valor |
|---|---|
| Reviews por usuário (média) | **1,67** |
| Usuários com só 1 review | **72%** (75% entre jogos) |
| Usuários com 5+ reviews | 4% |
| Densidade da matriz usuário × item | 0,0012% |
| Reviews do teste feitas por usuário que existia no treino | **só 22%** (17% entre jogos) |

**O que significa:** recomendação por histórico ("você jogou X, então vai gostar de Y") precisa de
um X. Em 78% dos casos de teste, o usuário nunca apareceu antes. É a matriz usuário×item de Mineração
de Dados, mas tão vazia que a filtragem colaborativa não tem de onde tirar sinal.

**E o k-core?** Com k=5, a recomendação ficaria viável, mas sobram só 95 mil usuários (3%) e 25,6 mil
itens. Estudaríamos um "mundo" artificial de usuários hiperativos e itens populares, o que seria
uma ameaça à validade.

**→ Decisão 1 (enquadramento):** busca. *(seções 1 e 2 do relatório)*

---

## Descoberta 2: metade do catálogo do teste é novo (cold start de itens)

| Número | Valor |
|---|---|
| Itens avaliados no teste que **não existiam no treino** | **48%** |
| Reviews do teste sobre itens conhecidos | 54% (52% entre jogos) |

**O que significa:** um modelo que aprende só com comportamento (co-consumo) não tem vetor para quase
metade dos itens do teste. Já um embedding de **texto** gera o vetor do jogo novo no dia em que ele
entra no catálogo, só com o título e a descrição.

**Por que isso é ouro para o relatório:** é um *benefício explicável* da busca neural de texto
(seção 6, "o que explica o ganho"). Dá para separar os resultados em itens antigos e novos e
mostrar onde o neural ganha da popularidade. A popularidade, por definição, não recomenda o que
é novo.

**→** Separar os resultados por "item visto no treino / item novo". *(seções 5 e 6)*

---

## Descoberta 3: o catálogo "Video Games" é 2/3 acessórios

| | Catálogo inteiro | Só jogos (`categories[-1] = 'Games'`) |
|---|---|---|
| Itens | 137 mil | **46,5 mil** |
| Reviews | 4,6 M | **1,5 M** (33%) |
| Itens sem descrição | 37,7% | **16,4%** |
| Itens só com título | 19,2% | **9,0%** |
| Concentração (top 1% dos itens) | 40,7% das reviews | 37,6% |
| % notas 5 / ≥ 4 | 61% / 74% | 61% / 76% |

**O que significa:** headsets, mouses, capas e controles são avaliados por outros critérios
(durabilidade, bateria, encaixe), e o texto deles é outro. Misturar tudo deixa o caso de uso
confuso. O recorte só de jogos **tem texto muito melhor** (metade dos itens sem descrição) e
mantém as outras características estatísticas quase iguais.

**→ Decisão 2:** filtrar só jogos. O caso de uso vira "encontrar o jogo certo entre ~46 mil".
Também resolve o ruído (apareceu até um anticaspa na amostra). *(seções 1 e 2)*

---

## Descoberta 4: a popularidade é muito concentrada

| Número | Valor |
|---|---|
| Top 1% dos itens | **41%** das reviews |
| Top 10% dos itens | 80% das reviews |
| Mediana de reviews por item | **4** |

**O que significa:** cauda longa forte. O baseline "recomende os mais populares" vai acertar muito
em Recall/HitRate, porque a maior parte do que as pessoas avaliam *é* popular. Os mais populares
nem são jogos: são protetor de tela, headset e controle.

**→** O baseline de popularidade é obrigatório. As métricas de **qualidade da lista** (cobertura,
novidade) são onde o neural deve mostrar valor. Se reportarmos só Recall, a conclusão pode ficar
enviesada (pergunta 3 da professora). *(seções 3, 5 e 7)*

---

## Descoberta 5: notas em "J" (61% são 5 estrelas)

| Nota | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| % | 12,7 | 5,4 | 7,4 | 13,3 | **61,1** |

**O que significa:** "nota ≥ 4" marcaria 3 de cada 4 reviews como relevantes, então quase não
discrimina. Mas no enquadramento de **busca**, a relevância é mais simples: **o item relevante é o
jogo que a review descreve**, como no Amazon-C4. Uma review negativa ainda descreve o jogo.

**→ Decisão 3 (sugestão):** relevância binária = o item avaliado. A nota vira filtro opcional
(ex.: rodar também só com notas ≥ 4, como teste de sensibilidade). *(seção 2)*

---

## Descoberta 6: muitas reviews não servem como consulta

| Número | Valor |
|---|---|
| Mediana de tamanho | 129 caracteres (~25 palavras) |
| Reviews com menos de 50 caracteres | **26%** |

**O que significa:** "Great game!" ou "chegou rápido" não descrevem jogo nenhum, então nenhum modelo
acerta. Usar essas reviews como consulta derruba todos os métodos igualmente e esconde as
diferenças entre eles.

**→** Filtro de tamanho mínimo nas consultas (ex.: ≥ 100 caracteres; a definir). *(seções 2 e 3)*

### ⚠️ Armadilha descoberta aqui: o nome do jogo dentro da review
Muitas reviews citam o título ("Skyrim is amazing..."). Aí a busca vira *casar o nome* e o
TF-IDF acerta de graça. Isso **infla** os resultados, que é exatamente o tipo de ameaça que a
pergunta 3 da professora pede para investigar. **Precisa ser medido** (próxima consulta).
O Amazon-C4 contornou isso reescrevendo as reviews em consultas com um LLM. *(seção 7)*

---

## Descoberta 7: tempo e divisão temporal

| Janela (split oficial ✅ conferido no site) | Período | Reviews |
|---|---|---|
| Treino | até 2021-08-11 | 3,9 M |
| Validação | 2021-08-11 → 2022-07-16 | 349 mil |
| Teste | depois de 2022-07-16 | 370 mil |

- O volume explode a partir de 2013 e tem pico em 2020. **2023 vai só até setembro.**
- Antes de 2010, menos de 40% das compras são verificadas. Os dados antigos são de outra natureza.

**→ Decisão 4 (sugestão):** usar o **split oficial** (`t1 = 1628643414042`, `t2 = 1658002729837`).
É reprodutível, citável e compatível com o BLaIR. Na busca, o split ainda importa por três motivos:
a popularidade é calculada só no treino, as consultas de teste vêm do futuro, e é preciso
**checar se o BLaIR viu o período de teste no treinamento dele** (vazamento). *(seções 2 e 7)*

---

## Descoberta 8: integridade (pequena, mas obrigatória)

- **0** reviews sem metadados: a junção é perfeita.
- **58 mil** pares usuário-item repetidos. Deduplicar antes do split.
- 167 mil `asin` para 137 mil `parent_asin`. Usar `parent_asin` como identificador do jogo (edições
  e plataformas agrupadas).

---

## Resumo das decisões (para validar com o Italo)

| # | Decisão | Sugestão baseada nos dados | Status |
|---|---|---|---|
| 1 | Enquadramento | **Busca**: texto da review → jogo | a validar |
| 2 | Filtrar só jogos? | **Sim**, `categories[-1] = 'Games'` (46,5 mil itens) | a validar |
| 3 | Relevância | Item avaliado na review (binária) | a validar |
| 4 | Recorte / split | **Sem k-core**; split oficial por timestamp | a validar |
| 5 | Texto do item | title + features + description (fallback: só título, 9%) | a validar |

## Próximas explorações (curtas)

1. **% de reviews que citam o título do jogo.** Mede o risco de inflação (seção 7). É a mais importante.
2. **Ler 20 reviews de jogos com ≥ 100 caracteres.** Funcionam como "consulta"? Ajuda a calibrar o filtro.
3. **Período de treino do BLaIR** (paper, seção de dados): ele viu reviews depois de 2022-07-16?
