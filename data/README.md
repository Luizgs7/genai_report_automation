# Dados

Todos os dados são públicos e foram obtidos por API pelo código em `src/copom/collect_*.py`. Os arquivos brutos ficam versionados, para que a análise possa ser reproduzida sem rede. A data da última coleta aparece no relatório e em `raw/brasilapi/taxas.csv` (coluna `data_coleta`). A primeira coleta foi feita em 17/12/2026.

## Fontes e licenças

| Pasta | Fonte | Endpoint | Licença / termos |
|---|---|---|---|
| `raw/copom_comunicados.json` | Banco Central do Brasil: comunicados do Copom | `https://www.bcb.gov.br/api/servico/sitebcb/copom/comunicados` e `/comunicados_detalhes?nro_reuniao=N` | Informação pública (Lei 12.527/2011, Lei de Acesso à Informação) e Política de Dados Abertos do BCB |
| `raw/sgs/` | BCB: Sistema Gerenciador de Séries Temporais (SGS) | `https://api.bcb.gov.br/dados/serie/bcdata.sgs.{código}/dados` | Idem |
| `raw/focus/` | BCB: Expectativas de Mercado (Boletim Focus), API Olinda | `https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/` | Idem |
| `raw/brasilapi/` | BrasilAPI | `https://brasilapi.com.br/api/taxas/v1` | Projeto de código aberto (licença MIT) que redistribui dados públicos |

Ao reutilizar os dados, cite o Banco Central do Brasil como fonte.

## Arquivos

São versionados apenas os dados brutos (`raw/`), o cache e os custos do LLM (`interim/llm_*`) e o histórico de previsões (`predictions/history.csv`). Os demais arquivos abaixo são **gerados pelo pipeline** a cada execução (`make offline` ou `make all`) e ficam fora do git.

| Arquivo | Origem | Descrição |
|---|---|---|
| `raw/copom_comunicados.json` | API do Copom | Respostas brutas de todas as reuniões numa lista JSON ordenada por `nro_reuniao` (texto em HTML) |
| `raw/sgs/selic_meta.csv` | SGS 432 | Meta Selic diária (% a.a.). A série vai até a data da próxima reunião |
| `raw/sgs/ipca_12m.csv` | SGS 13522 | IPCA acumulado em 12 meses (%), mensal |
| `raw/sgs/meta_inflacao.csv` | SGS 13521 | Meta de inflação (%), anual |
| `raw/sgs/ptax_venda.csv` | SGS 1 | Dólar comercial, venda (R$/US$), diário |
| `raw/focus/selic_por_reuniao.csv` | Olinda `ExpectativasMercadoSelic` (baseCalculo = 0) | Mediana diária da Selic esperada para cada reunião |
| `raw/focus/ipca_12m.csv` | Olinda `ExpectativasMercadoInflacao12Meses` (IPCA, suavizada) | Mediana diária do IPCA esperado para os próximos 12 meses |
| `raw/brasilapi/taxas.csv` | BrasilAPI | Snapshot das taxas atuais a cada coleta |
| `interim/comunicados.csv` | derivado | Texto limpo de cada comunicado |
| `interim/text_features.csv` | derivado | Score de dicionário e similaridade com o comunicado anterior |
| `interim/llm_tone.jsonl` | Groq / Gemini | Cache das classificações do LLM (uma linha por reunião, papel e rodada) |
| `interim/llm_usage.csv` | Groq / Gemini | Tokens e latência de cada chamada |
| `processed/reunioes.csv` | derivado | Tabela principal: uma linha por reunião |
| `processed/predicoes_oos.csv` | derivado | Previsões fora da amostra de todos os modelos |
| `processed/metricas.csv`, `comparacoes.csv` | derivado | Métricas com IC bootstrap e diferenças pareadas |
| `processed/validacao_llm.json`, `divergencias_llm.csv` | derivado | Validação do LLM |
| `predictions/proxima_reuniao.json` | derivado | Previsão mais recente |
| `predictions/history.csv` | derivado | Histórico das previsões feitas pelo workflow agendado |

## Dicionário de variáveis

### `processed/reunioes.csv` (uma linha por reunião *t*)

| Variável | Tipo | Descrição |
|---|---|---|
| `reuniao` | int | Número da reunião do Copom |
| `data` | data | Último dia da reunião (dia do anúncio) |
| `n_palavras` | int | Número de palavras do comunicado |
| `selic_antes` | % a.a. | Meta Selic vigente no dia da reunião |
| `selic_depois` | % a.a. | Meta Selic definida na reunião (vigente no dia seguinte) |
| `variacao` | p.p. | `selic_depois − selic_antes` |
| `decisao` | categoria | `cortar`, `manter` ou `subir` (tolerância de 0,01 p.p.) |
| `variacao_anterior` | p.p. | Variação decidida na reunião *t−1* |
| `reuniao_seguinte`, `data_seguinte` | int, data | Identificação da reunião *t+1* |
| `alvo` | categoria | **Decisão na reunião *t+1***: a variável prevista |
| `variacao_seguinte` | p.p. | Variação decidida em *t+1* |
| `ipca_12m` | % | Último IPCA 12 meses já divulgado na data *t* (defasagem de 45 dias) |
| `meta_inflacao` | % | Meta de inflação do ano de *t* |
| `ipca_gap` | p.p. | `ipca_12m − meta_inflacao` |
| `juro_real_ex_post` | p.p. | `selic_depois − ipca_12m` |
| `ptax_var_90d` | % | Variação do dólar PTAX nos 90 dias até *t* |
| `focus_ipca_12m` | % | Mediana Focus do IPCA esperado em 12 meses, até *t* |
| `focus_ipca_gap` | p.p. | `focus_ipca_12m − meta_inflacao` |
| `codigo_focus` | texto | Código da reunião no Focus (`R{ordem}/{ano}`) |
| `codigo_focus_seguinte` | texto | Código da reunião *t+1* |
| `focus_seguinte_pos` | % a.a. | Mediana Focus para *t+1* na semana seguinte a *t* |
| `focus_seguinte_vespera` | % a.a. | Mediana Focus para *t+1* na véspera de *t+1* |
| `focus_implicito_pos` | p.p. | `focus_seguinte_pos − selic_depois` (variação esperada pelo mercado) |
| `focus_implicito_vespera` | p.p. | `focus_seguinte_vespera − selic_depois` |
| `focus_revisao` | p.p. | Mudança da mediana Focus para *t+1*: semana após *t* menos antes de *t* |
| `rotulo_mercado` | categoria | `duro` (revisão > 0,05), `brando` (< −0,05) ou `neutro` |

### `interim/text_features.csv`

| Variável | Descrição |
|---|---|
| `dic_duros`, `dic_brandos` | Ocorrências de termos duros e brandos (lista em `src/copom/text_features.py`) |
| `dic_score` | `(duros − brandos) / (duros + brandos + 1)`, entre −1 e 1 |
| `sim_anterior` | Similaridade de cosseno (frequência de termos) com o comunicado anterior |

### `interim/llm_tone.jsonl`

| Campo | Descrição |
|---|---|
| `reuniao` | Número da reunião |
| `modelo` | Modelo efetivamente usado (ex.: `openai/gpt-oss-120b`, ou o Gemini no fallback) |
| `papel` | `principal` ou `alternativo` (registros antigos sem o campo são deduzidos pelo modelo) |
| `rodada` | 0 = classificação principal; 1 = repetição para medir estabilidade |
| `prompt_versao` | Versão do prompt |
| `gerado_em` | Data e hora da chamada (UTC) |
| `tom` | `brando`, `neutro` ou `duro` |
| `score` | Inteiro de −2 (muito brando) a +2 (muito duro) |
| `proximo_passo` | Próximo passo sugerido pelo texto: `subir`, `manter`, `cortar` ou `indefinido` |
| `justificativa` | Até 40 palavras, citando o texto |
