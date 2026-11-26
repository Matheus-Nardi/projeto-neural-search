# Regras de formatação ABNT para o relatório

Guia de formatação do relatório do Projeto A2. Serve de referência para qualquer ferramenta usada na redação (Google Docs, LaTeX ou outra). Cada regra indica a norma de origem.

> **Status:** rascunho montado a partir das normas ABNT vigentes que conheço. As normas são pagas e são revisadas com frequência. Os itens marcados com **[conferir]** devem ser checados com a professora, com o manual de normalização da UNITINS ou com a versão atual da norma antes da entrega.

## 1. Normas de referência

| Norma | Assunto | Usada em |
|---|---|---|
| NBR 14724 | Trabalhos acadêmicos: estrutura e apresentação gráfica | Estrutura, margens, fonte, espaçamento, paginação, ilustrações |
| NBR 6024 | Numeração progressiva das seções | Títulos e subtítulos |
| NBR 6027 | Sumário | Sumário |
| NBR 6028 | Resumo | Resumo e palavras-chave |
| NBR 10520 | Citações em documentos | Citações no texto |
| NBR 6023 | Referências | Lista de referências |
| IBGE, *Normas de apresentação tabular* | Tabelas | Tabelas |

**[conferir]** A NBR 14724 teve revisão em 2024 e a NBR 10520 em 2023. Os valores deste guia (margens, fonte, espaçamento) vêm da formulação tradicional, que se manteve nas revisões, mas confirme na versão em uso pela instituição.

## 2. Página

| Item | Regra |
|---|---|
| Papel | A4 (21,0 × 29,7 cm), branco |
| Margem superior | 3 cm |
| Margem esquerda | 3 cm |
| Margem inferior | 2 cm |
| Margem direita | 2 cm |
| Impressão | Só frente (anverso) para entrega digital. Em impressão frente e verso, as margens esquerda e direita se invertem no verso |
| Cor | Texto em preto. Cor só em ilustrações |

## 3. Texto

| Item | Regra |
|---|---|
| Fonte | Uma só família em todo o documento. Times New Roman ou Arial (a norma não fixa a família) |
| Tamanho do texto | 12 pt |
| Tamanho menor (uniforme) | 10 pt para citações longas, notas de rodapé, paginação, legendas e fontes de figuras e tabelas |
| Alinhamento | Justificado |
| Espaçamento entre linhas | 1,5 no texto corrido |
| Espaçamento simples (1,0) | Citações longas, notas de rodapé, referências, legendas e fontes de figuras e tabelas, resumo, natureza do trabalho |
| Recuo da primeira linha | 1,25 cm (prática usual; a norma não fixa o valor) |
| Entre parágrafos | Sem linha em branco extra. O recuo marca o parágrafo |
| Referências entre si | Separadas por uma linha em branco simples |
| Itálico | Termos em língua estrangeira (*features*, *timestamp*, *tokens*, *et al.*) |
| Siglas | Na primeira ocorrência, nome por extenso seguido da sigla entre parênteses: "busca aproximada de vizinhos mais próximos (ANN)" |
| Código e identificadores | Fonte monoespaçada (por exemplo, Courier New 10 pt) para `parent_asin`, nomes de arquivos e trechos de código. É convenção do projeto, a ABNT não trata do assunto |

## 4. Paginação

- Todas as folhas contam como páginas, a partir da folha de rosto. A numeração só **aparece** a partir da primeira folha da parte textual (a introdução, ou a seção 1 do relatório).
- Algarismos arábicos, no canto **superior direito**, a 2 cm da borda superior. O último algarismo fica a 2 cm da borda direita.
- Apêndices e anexos seguem a numeração do texto, sem reiniciar.
- Fonte da numeração: 10 pt.

## 5. Estrutura do trabalho

A NBR 14724 divide o trabalho em três partes.

| Parte | Elementos | Obrigatório |
|---|---|---|
| Pré-textual | Capa, folha de rosto, errata, folha de aprovação, dedicatória, agradecimentos, epígrafe, resumo, *abstract*, listas (ilustrações, tabelas, abreviaturas), sumário | Capa, folha de rosto, resumo e sumário |
| Textual | Introdução, desenvolvimento, conclusão | Sim |
| Pós-textual | Referências, glossário, apêndice, anexo, índice | Referências |

**[conferir]** O que a professora exige de elementos pré-textuais (capa, folha de rosto, resumo, sumário, listas). A estrutura mínima pedida no enunciado cobre só a parte textual, com 8 seções.

### Mapeamento para o relatório

| Elemento ABNT | No nosso relatório |
|---|---|
| Parte textual | As 8 seções do enunciado, nesta ordem: 1 Caso de uso e pergunta base; 2 Dados, relevância e divisão temporal; 3 Baselines e modelo neural; 4 Busca exata contra ANN; 5 Resultados; 6 Benefícios; 7 Ameaças à validade e teste A/B; 8 Conclusão |
| Referências | Ao final, depois da seção 8 |
| Apêndice | Fluxogramas do código e tabelas extensas, se não couberem no texto |

## 6. Títulos e numeração das seções (NBR 6024)

- Numeração progressiva em algarismos arábicos, até no máximo cinco níveis (seção primária a quinária). O relatório deve usar até três: `2`, `2.1`, `2.1.1`.
- O número fica à esquerda do título, separado dele por um espaço. Sem ponto, hífen ou travessão depois do número: `2.1 Divisão temporal`, e não `2.1. Divisão temporal`.
- Títulos alinhados à esquerda.
- Diferenciação gráfica por nível:

| Nível | Exemplo | Formato |
|---|---|---|
| Primário | `2 DADOS` | MAIÚSCULAS, negrito |
| Secundário | `2.1 Divisão temporal` | Minúsculas, negrito |
| Terciário | `2.1.1 Cortes oficiais` | Minúsculas, itálico |
| Quaternário | `2.1.1.1 ...` | Minúsculas, sem destaque |

- Cada seção primária começa em página nova (prática usual).
- Entre o título e o texto, uma linha em branco (espaço de 1,5).
- **Títulos sem número**, centralizados, em maiúsculas e negrito: RESUMO, ABSTRACT, SUMÁRIO, LISTA DE ILUSTRAÇÕES, REFERÊNCIAS, APÊNDICE, ANEXO. Folha de aprovação, dedicatória e epígrafe não levam título.
- Não deixar título sozinho no fim da página. Ao menos duas linhas do texto devem acompanhá-lo.

## 7. Alíneas e listas

- Cada alínea é identificada por letra minúscula seguida de parêntese: `a)`, `b)`, `c)`.
- O texto da alínea começa com letra minúscula. Termina com ponto e vírgula, exceto a penúltima (que termina com "; e") e a última (que termina com ponto).
- A frase que introduz as alíneas termina com dois-pontos.
- Subalíneas usam travessão, com recuo maior.

```
O experimento compara três métodos:
a) popularidade;
b) busca lexical (TF-IDF); e
c) busca neural.
```

## 8. Ilustrações (figuras, quadros, gráficos, fluxogramas)

- **Identificação acima** da ilustração: designação, número sequencial em arábico, travessão e título. Exemplo: `Figura 1 – Arquitetura de duas etapas`.
- **Fonte abaixo**, sempre, mesmo quando a ilustração é do próprio autor: `Fonte: Elaborado pelos autores (2026).` Para dado de outra origem: `Fonte: McAuley Lab (2024).`
- Legenda e fonte em 10 pt, espaçamento simples.
- Ilustração centralizada, o mais perto possível do trecho que a cita.
- Citar no texto pelo número ("a Figura 3 mostra..."), antes de ela aparecer.
- Numeração própria para cada tipo (Figura, Quadro, Gráfico), contínua ao longo do trabalho.
- Legível: eixos nomeados, unidades, texto da figura no mesmo tamanho aproximado do texto.

## 9. Tabelas (IBGE)

- Título **acima**: `Tabela 1 – Volume do recorte Video Games`. Numeração própria, contínua.
- Fonte **abaixo**: `Fonte: Dados da pesquisa (2026).`
- Sem traços verticais nas laterais (tabela aberta nas extremidades). Traços horizontais só no topo, abaixo do cabeçalho e no fim.
- Números alinhados por casa decimal, com o mesmo número de casas por coluna. Vírgula como separador decimal.
- Célula sem dado: traço (–). Dado zero: `0`.
- Se a tabela passar de uma página, repetir o cabeçalho e não colocar o traço final na primeira página.
- Tabela é o que apresenta dados numéricos. Texto organizado em linhas e colunas é **quadro**, e tem as laterais fechadas.

## 10. Citações no texto (NBR 10520)

Sistema autor-data. Todos os autores citados no texto entram em Referências, e vice-versa.

| Tipo | Regra | Exemplo |
|---|---|---|
| Chamada dentro de parênteses | Sobrenome em MAIÚSCULAS | (HOU *et al.*, 2024) |
| Chamada integrada ao texto | Sobrenome normal, ano entre parênteses | Hou *et al.* (2024) |
| Órgão ou entidade | Nome em maiúsculas | (McAULEY LAB, 2024) |
| Mais de três autores | Primeiro autor e *et al.* | (HOU *et al.*, 2024) |
| Citação direta | Exige a página | (HOU *et al.*, 2024, p. 5) |
| Citação indireta (paráfrase) | Autor e ano. A página é opcional | (HOU *et al.*, 2024) |
| Citação de citação | *apud* | (MALTA, 2020 *apud* SILVA, 2022) |

- **Citação direta curta** (até 3 linhas): no corpo do texto, entre aspas duplas.
- **Citação direta longa** (mais de 3 linhas): bloco separado, recuo de 4 cm da margem esquerda, 10 pt, espaçamento simples, sem aspas.
- Supressões usam `[...]`. Acréscimos e comentários do autor usam colchetes.
- Tradução própria de trecho em outro idioma: acrescentar "(tradução nossa)" depois da chamada.
- **[conferir]** Detalhes de pontuação e de dois ou mais autores na revisão 2023 da NBR 10520.

## 11. Referências (NBR 6023)

- Título da seção: REFERÊNCIAS, sem número, centralizado, em negrito e maiúsculas.
- Alinhadas à **esquerda**, espaçamento simples, uma linha em branco entre cada referência.
- Ordem alfabética pelo sobrenome do primeiro autor.
- Sobrenome em MAIÚSCULAS, seguido do prenome. Até três autores, todos entram. Mais de três: o primeiro e *et al.*
- **Destaque** (negrito) uniforme em todas: o título do documento principal. O subtítulo vem sem destaque, depois de dois-pontos.
- Meses abreviados em português: jan., fev., mar., abr., maio, jun., jul., ago., set., out., nov., dez.
- Documentos online levam `Disponível em: URL. Acesso em: dia mês. ano.`

Modelos:

```
Artigo de periódico:
SOBRENOME, Prenome. Título do artigo. Título do periódico, local, v. 1, n. 1, p. 1-10, ano.

Artigo em anais ou preprint:
SOBRENOME, Prenome et al. Título: subtítulo. In: NOME DO EVENTO, ano, local. Anais [...]. Local: Editora, ano.
SOBRENOME, Prenome et al. Título: subtítulo. arXiv, ano. DOI: 00.0000/arXiv.0000.00000. Disponível em: URL. Acesso em: 19 nov. 2026.

Conjunto de dados:
NOME DA INSTITUIÇÃO. Título do conjunto de dados. Local: Instituição, ano. Disponível em: URL. Acesso em: 19 nov. 2026.

Modelo ou biblioteca (repositório):
AUTOR OU ORGANIZAÇÃO. Nome da ferramenta: descrição. Versão x.y. Local: Plataforma, ano. Disponível em: URL. Acesso em: 19 nov. 2026.

Livro:
SOBRENOME, Prenome. Título: subtítulo. Edição. Local: Editora, ano.
```

Exemplos já usados no projeto (referências do Documento de Escopo):

```
HOU, Yupeng et al. Bridging language and items for retrieval and recommendation: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

McAULEY LAB. Amazon Reviews 2023. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.
```

Referências a incluir quando o assunto aparecer: o modelo `all-MiniLM-L6-v2` (Sentence-Transformers), o FAISS e o BLaIR (repositório de código).

**[conferir]** A NBR 6023 teve revisão após 2018. Os modelos acima seguem a versão de 2018.

## 12. Elementos pré-textuais

### Resumo (NBR 6028)

- Título RESUMO, sem número, centralizado.
- Parágrafo único, sem recuo, espaçamento simples, 12 pt.
- Entre 150 e 500 palavras em trabalhos acadêmicos. **[conferir]** o limite exigido.
- Ordem: contexto, objetivo, método, resultados, conclusão. Sem citações e sem tabelas.
- Palavras-chave: 3 a 5, em linha separada, depois de duas linhas em branco, separadas por ponto: `Palavras-chave: Busca neural. Sistemas de recomendação. ANN.`
- Se houver *abstract*, as *keywords* seguem a mesma regra.

### Sumário (NBR 6027)

- Título SUMÁRIO, sem número, centralizado.
- Lista as seções com o mesmo número e a mesma grafia do corpo, na ordem do trabalho. Número da página à direita, ligado ao título por linha pontilhada.
- Não lista os elementos que vêm antes dele (capa, folha de rosto, resumo, listas).

### Capa e folha de rosto

- **Capa:** nome da instituição, nome dos autores, título (e subtítulo), local e ano. Em 12 pt, sem negrito exceto o título, texto centralizado.
- **Folha de rosto:** autores, título, natureza do trabalho (por exemplo, "Relatório do Projeto A2 da disciplina de Tópicos Especiais em Sistemas de Recomendação"), nome da professora e a instituição, local e ano.
- **[conferir]** Se a UNITINS tem modelo de capa e folha de rosto próprio.

## 13. Como aplicar no Google Docs

O Google Docs não tem tudo pronto. O que ele cobre e o que precisa de ajuste manual:

| Regra | Como fazer |
|---|---|
| A4 e margens | Arquivo > Configuração da página: papel A4, superior 3 cm, esquerda 3 cm, inferior 2 cm, direita 2 cm |
| Fonte e espaçamento | Formatar > Estilos de parágrafo > Texto normal > Atualizar. Fonte 12 pt, espaçamento 1,5, justificado, recuo da primeira linha de 1,25 cm |
| Títulos | Estilos de parágrafo Título 1, 2 e 3, ajustados para a formatação da seção 6. A numeração é digitada à mão ou por lista numerada de vários níveis |
| Citações longas | Estilo de parágrafo próprio: 10 pt, espaçamento simples, recuo à esquerda de 4 cm |
| Paginação | Inserir > Números de página, canto superior direito. **[conferir]** Fazer a numeração começar só na primeira página textual exige quebra de seção ou "Primeira página diferente". O comportamento depende da versão do Docs |
| Notas de rodapé | Inserir > Nota de rodapé. Ajustar para 10 pt e espaçamento simples |
| Sumário | Inserir > Índice. Atualizar depois de qualquer mudança nos títulos |
| Legendas | Digitar a legenda acima da figura e a fonte abaixo, com estilos de parágrafo de 10 pt |

Em LaTeX, a classe **abnTeX2** (`abntex2cl`) já implementa a NBR 14724 e a 6024, e o pacote `abntex2cite` implementa as citações da NBR 10520. A decisão entre Docs e LaTeX continua em aberto (Documento de Escopo, seção "Construção do documento").

## 14. Lista de conferência antes da entrega

**Página e texto**
- [ ] A4, margens 3 / 3 / 2 / 2 cm (superior, esquerda, inferior, direita)
- [ ] Fonte única, 12 pt no texto, 10 pt em citações longas, notas, legendas e paginação
- [ ] Espaçamento 1,5 no texto e simples nos itens da seção 3
- [ ] Texto justificado, recuo de 1,25 cm no parágrafo
- [ ] Termos estrangeiros em itálico, siglas definidas na primeira ocorrência

**Estrutura**
- [ ] Seções 1 a 8 na ordem do enunciado
- [ ] Numeração progressiva sem ponto final, títulos alinhados à esquerda
- [ ] Títulos sem número (resumo, sumário, referências) centralizados
- [ ] Seções primárias em página nova
- [ ] Paginação no canto superior direito, a partir da primeira página textual
- [ ] Nenhum título sozinho no fim de página

**Ilustrações e tabelas**
- [ ] Figuras com identificação acima e fonte abaixo
- [ ] Tabelas com título acima, fonte abaixo e sem traços verticais laterais
- [ ] Todas citadas no texto pelo número
- [ ] Vírgula decimal e mesmo número de casas por coluna

**Citações e referências**
- [ ] Toda citação do texto está nas Referências, e toda referência foi citada
- [ ] Chamadas no formato autor-data, com página nas citações diretas
- [ ] Referências em ordem alfabética, alinhadas à esquerda, espaçamento simples
- [ ] Destaque (negrito) no título, uniforme em todas
- [ ] Datas de acesso preenchidas para fontes online

## 15. Pontos em aberto

1. Quais elementos pré-textuais a professora exige (capa, folha de rosto, resumo, sumário, listas).
2. Se há modelo ou manual de normalização da UNITINS que prevaleça sobre este guia.
3. Ferramenta de redação final: Google Docs ou LaTeX (abnTeX2).
4. Versão das normas a seguir (14724, 10520 e 6023 foram revisadas recentemente).
