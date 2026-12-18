# O tom do Copom antecipa a Selic?

Este projeto testa se o tom dos comunicados do Comitê de Política Monetária (Copom) ajuda a prever a próxima decisão da taxa Selic. Os 238 comunicados publicados de 2000 a 2026 foram coletados da API do Banco Central. O tom de cada um foi medido com três métodos: um dicionário de termos, TF-IDF e um LLM (via Groq). Esse tom foi combinado com variáveis macroeconômicas e com as expectativas do Boletim Focus, e os modelos foram avaliados com validação temporal contra baselines simples e contra o consenso de mercado. O relatório termina com uma previsão para a próxima reunião, atualizada toda semana por um workflow do GitHub Actions.

## Pergunta de pesquisa e principais resultados

> O tom dos comunicados do Copom, medido por TF-IDF e por um LLM, melhora a previsão da *próxima* decisão da Selic (subir, manter ou cortar) em relação a (i) um baseline que repete a última decisão e (ii) um modelo só com variáveis macroeconômicas?

<!-- RESULTADOS:INICIO -->
Validação temporal em 119 reuniões (2012–2026), das quais 79 no período de comunicados longos (2017–2026). Atualizado em 18/12/2026.

- **Persistência** (repetir a última decisão) acerta 84%; a **mediana do Focus na véspera** acerta 93% (teto realista).
- **Resposta à pergunta:** Não, nesta amostra: o tom dos comunicados, mesmo lido por um LLM, não superou de forma estatisticamente clara a regra de repetir a última decisão nem o modelo só com variáveis macro.
- **2017–2026:** o melhor modelo com texto (logística: macro + dicionário) teve F1 macro de 0,85, acima da persistência (0,84) e abaixo do modelo só macro (0,87); nenhuma diferença é estatisticamente clara (os intervalos de 95% da diferença pareada incluem zero).
- **LLM como previsor direto:** Usado diretamente como previsor (o "próximo passo" sugerido), o LLM tem F1 macro de 0,76 contra 0,84 da persistência em 2017-2026: não se distingue estatisticamente da persistência.
- **Próxima reunião (284ª, 27/01/2027):** previsão **manter** (89%); o modelo acertou 2 das últimas 3 reuniões.
- Cobertura do LLM: 123 comunicados classificados pelo papel principal e 100 pelo alternativo.
<!-- RESULTADOS:FIM -->

![Selic, tamanho dos comunicados e tom do LLM](reports/figures/panorama.png)

![Comparação de modelos (F1 macro com IC 95%)](reports/figures/modelos.png)

> A seção acima é regenerada a cada execução do pipeline (`python -m copom.update_readme`), assim como o painel e o relatório completo.

## Relatório e status

[![pipeline](https://github.com/Luizgs7/genai_report_automation/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Luizgs7/genai_report_automation/actions/workflows/pipeline.yml)

O projeto gera dois produtos:

| Produto | Para quem | Onde |
|---|---|---|
| **Painel de decisão**: previsão da próxima reunião, alinhamento com o mercado e acertos nas últimas 3 reuniões | Quem precisa tomar decisões de negócio antes do Copom | **GitHub Pages: https://luizgs7.github.io/genai_report_automation/** |
| **Relatório completo**: dados, metodologia, validação do LLM, resultados, custos e limitações | Avaliação técnica e portfólio | [`reports/relatorio_completo.html`](reports/relatorio_completo.html) (HTML autocontido; baixe e abra no navegador) · fonte: [`reports/relatorio_completo.qmd`](reports/relatorio_completo.qmd) |

## Dados

Todas as fontes são públicas e acessadas por API. O código de coleta está em `src/copom/collect_*.py`.

| Fonte | Conteúdo | Licença / termos |
|---|---|---|
| Banco Central: API do site do Copom | Texto dos comunicados (2000–2026) | Informação pública (Lei 12.527/2011) e Política de Dados Abertos do BCB |
| Banco Central: SGS | Meta Selic (432), IPCA 12m (13522), meta de inflação (13521), dólar PTAX (1) | Idem |
| Banco Central: Olinda, Focus | Selic esperada por reunião; IPCA esperado em 12 meses | Idem |
| [BrasilAPI](https://brasilapi.com.br/docs) `/api/taxas/v1` | Selic e CDI atuais (conferência da série do SGS) | MIT (redistribui dados públicos) |

Primeira coleta: 17/12/2026. O workflow agendado atualiza os dados toda semana. O **dicionário de variáveis completo**, com todos os arquivos, está em [`data/README.md`](data/README.md). Variáveis principais:

| Variável | Descrição |
|---|---|
| `alvo` | Decisão da reunião seguinte (`cortar`, `manter`, `subir`), a variável prevista |
| `decisao`, `variacao` | Decisão e variação (p.p.) da reunião atual |
| `ipca_gap`, `focus_ipca_gap` | IPCA observado e esperado, menos a meta de inflação |
| `focus_implicito_pos` | Variação da Selic esperada pelo Focus para a próxima reunião |
| `llm_score` | Tom do comunicado segundo o LLM, de −2 (brando) a +2 (duro) |
| `dic_score` | Tom pelo dicionário de termos, de −1 a 1 |

## Metodologia

1. **Coleta** dos comunicados (HTML para texto), das séries do SGS, das expectativas Focus e de um snapshot da BrasilAPI.
2. **Dataset por reunião.** As decisões vêm da meta Selic. O alvo é a decisão de *t+1*. As variáveis usam apenas informação disponível logo após *t*, respeitando, por exemplo, a defasagem de divulgação do IPCA.
3. **Texto sem LLM:** dicionário de termos duros e brandos, similaridade de cosseno com o comunicado anterior e TF-IDF com SVD ajustado dentro de cada janela de treino.
4. **LLM:** o `openai/gpt-oss-120b` no Groq (temperatura 0, saída JSON) devolve tom, score, próximo passo sugerido e justificativa. Quando a cota diária do Groq acaba, o Gemini assume como fallback, e o modelo usado fica registrado. As respostas ficam em cache, com tokens e latência registrados.
5. **Validação do LLM sem rotulagem manual:**
   - concordância com a reação do mercado (revisão do Focus na semana do comunicado);
   - concordância com um segundo modelo de outra família (`qwen/qwen3.8-27b`);
   - estabilidade em repetição.
6. **Modelos** (validação walk-forward com janela expansiva, de 2012 em diante):
   - baselines: persistência e classe majoritária;
   - LLM zero-shot;
   - benchmarks Focus;
   - regressão logística com blocos de variáveis macro, dicionário, TF-IDF e LLM;
   - gradient boosting.
7. **Métricas:** F1 macro, acurácia e acurácia balanceada, com IC 95% por bootstrap e diferenças pareadas.
8. **Previsão da próxima reunião:** o melhor modelo é retreinado com todo o histórico. Cada previsão é registrada em `data/predictions/history.csv`, e o resultado é preenchido quando a reunião acontece.

Estrutura do repositório:

```
data/            dados brutos, intermediários, processados e previsões (ver data/README.md)
src/copom/       coleta, features, LLM, modelos, previsão, figuras e helpers do relatório
tests/           testes com pytest (sem rede)
reports/         relatório completo (relatorio_completo.qmd → .html autocontido) e figuras
site/            painel de decisão publicado no GitHub Pages (index.qmd)
.github/workflows/pipeline.yml
```

## Como reproduzir

Requisitos: Python 3.11 e `make`. O Quarto é instalado pelo pip (`quarto-cli`).

```bash
git clone https://github.com/Luizgs7/genai_report_automation.git
cd genai_report_automation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3   # kernel usado pelo Quarto

# 1) Reproduzir os resultados com os dados e o cache do LLM versionados (sem rede, sem chaves)
make test
make offline
open reports/relatorio_completo.html   # relatório completo (Linux: xdg-open)
open site/_site/index.html             # painel de decisão

# 2) Atualizar tudo: coleta + LLM + análise + relatório (requer chaves)
cp .env.example .env                   # preencha GROQ_API_KEY e, opcionalmente, GEMINI_API_KEY
make all
```

O `make all` é retomável. O LLM só é chamado para comunicados ainda fora do cache e para sozinho quando a cota diária acaba. No GitHub Actions, as chaves vêm dos *secrets* `GROQ_API_KEY` e `GEMINI_API_KEY`, e nenhuma credencial fica no repositório.

### Deploy e atualização (GitHub Actions)

O workflow ([`.github/workflows/pipeline.yml`](.github/workflows/pipeline.yml)) tem dois modos:

| Gatilho | O que roda |
|---|---|
| **Push na `main` (deploy)**, toda segunda-feira às 11h UTC ou manualmente em *Actions → pipeline → Run workflow* | Lint e testes. Depois, o pipeline completo (`make all`): coleta dados novos, classifica no LLM o que falta no cache, atualiza a previsão, regenera o relatório completo, o painel e a seção de resultados deste README, faz commit dos arquivos essenciais e publica o painel no GitHub Pages |
| **Pull request** | Lint, testes e reprodução offline (`make offline`) com os dados versionados, sem rede e sem chaves. Nada é publicado |

Qualquer erro de código, teste, coleta ou renderização faz o job falhar. Se um fornecedor de LLM estiver indisponível (cota esgotada ou modelo descontinuado), o pipeline emite um aviso e segue com o cache, em vez de bloquear o deploy.

Configuração necessária no GitHub:

- os *secrets* `GROQ_API_KEY` e `GEMINI_API_KEY`;
- *Settings → Pages → Source: GitHub Actions*.

Como o workflow faz commit de volta na `main`, rode `git pull` antes do próximo push.

## Limitações e próximos passos

**Limitações:**

- **Amostra pequena:** 167 reuniões com Focus, das quais cerca de 80 têm comunicados longos. Os intervalos de confiança são largos.
- **Mudanças de regime:** no estilo dos comunicados (2016) e na meta de inflação (meta contínua a partir de 2025).
- **Viés de look-ahead do LLM:** os modelos podem "saber" o que aconteceu depois de cada comunicado. O prompt pede que usem só o texto, mas isso não elimina o viés.
- **Rótulo de mercado ruidoso:** a revisão do Focus mistura o tom do comunicado com a surpresa da decisão e com outros dados da semana.
- **Dependência de fornecedores:** o `llama-3.3-70b` foi descontinuado no Groq durante o projeto. Cotas gratuitas tornam a classificação lenta (cerca de 100 requisições por dia por modelo).
- **Dicionário escrito pelo autor:** é transparente, mas subjetivo.

**Próximos passos:**

- incluir as atas (textos longos) e prever a variação em p.p.;
- usar a curva de juros futuros (DI) como rótulo de mercado;
- acompanhar o desempenho das previsões ao vivo.

## Autoria e contato

**Luiz Gabriel Souza**, Projeto Integrador. Contato: abra uma *issue* neste repositório.

### Uso de ferramentas de IA

- **Claude Code** (Anthropic): usado como assistente de programação para estruturar o pipeline, os testes, o workflow e a redação do relatório e do README. Todo o código e todos os resultados foram revisados e executados pelo autor, que é capaz de explicá-los.
- **Groq** (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`) e **Google Gemini** (fallback): fazem parte do método. Classificam o tom dos comunicados, com prompt, respostas e custos registrados no repositório.

### Referências e bibliotecas

- Banco Central do Brasil: comunicados do Copom, SGS e Sistema de Expectativas de Mercado (Focus).
- BrasilAPI: https://brasilapi.com.br
- Bibliotecas: pandas, NumPy, SciPy, scikit-learn, Matplotlib, BeautifulSoup, requests, groq, python-dotenv, pytest, ruff e Quarto.

## Licença

Código sob licença [MIT](LICENSE). Os dados pertencem às respectivas fontes (ver [`data/README.md`](data/README.md)).
