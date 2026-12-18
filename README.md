# O tom do Copom antecipa a Selic?

[![pipeline](https://github.com/Luizgs7/genai_report_automation/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Luizgs7/genai_report_automation/actions/workflows/pipeline.yml)

Este projeto prevê a próxima decisão do Copom sobre a Selic e testa se o **tom dos comunicados do Banco Central**, lido por um LLM, melhora essa previsão. Toda semana, um pipeline no GitHub Actions coleta dados públicos, classifica os comunicados novos, retreina o modelo e publica um painel atualizado.

**[Ver o painel](https://luizgs7.github.io/genai_report_automation/)** · **[Relatório completo](reports/relatorio_completo.html)** (HTML autocontido: baixe e abra no navegador)

[![Painel com a previsão da próxima reunião do Copom](reports/figures/painel.png)](https://luizgs7.github.io/genai_report_automation/)

## Resultados

<!-- RESULTADOS:INICIO -->
- **Próxima reunião (284ª, 27/01/2027):** **manter**, com 89% de probabilidade.
- **Benchmarks** (119 reuniões, 2012–2026): repetir a última decisão acerta 84%; o consenso do mercado (Focus) na véspera acerta 93%.
- **O texto ajuda?** Não, nesta amostra: o tom dos comunicados, mesmo lido por um LLM, não superou de forma estatisticamente clara a regra de repetir a última decisão nem o modelo só com variáveis macro.

_Atualizado automaticamente em 17/12/2026._
<!-- RESULTADOS:FIM -->

## Como funciona

1. **Dados públicos:**
   - os 238 comunicados do Copom (2000–2026), da API do Banco Central;
   - Selic, IPCA, meta de inflação e câmbio, do SGS;
   - as expectativas do Boletim Focus;
   - a BrasilAPI, para conferir a Selic atual.
   
   Fontes, licenças e dicionário de variáveis estão em [`data/README.md`](data/README.md).
2. **Tom dos comunicados:** é medido de três formas. Um dicionário de termos, TF-IDF e um LLM (`gpt-oss-120b` no Groq, com Gemini como fallback). O LLM devolve tom, score e uma justificativa, com tokens e latência registrados.
3. **Validação do LLM sem rotulagem manual:** compara o tom com a reação do mercado (revisão do Focus), com um segundo modelo de outra família (Qwen) e consigo mesmo, numa segunda rodada.
4. **Modelos:** regressão logística e gradient boosting, avaliados com validação temporal (janela expansiva). A comparação é contra dois baselines (repetir a última decisão e classe majoritária) e contra o consenso de mercado. As métricas são F1 macro e acurácia, com intervalos de confiança por bootstrap.
5. **Publicação:** um painel enxuto para decisão vai para o GitHub Pages, e o relatório completo fica no repositório, com metodologia, custos e limitações.

## Como reproduzir

```bash
git clone https://github.com/Luizgs7/genai_report_automation.git
cd genai_report_automation
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3

make test
make offline   # reproduz tudo com os dados versionados, sem rede e sem chaves de API
make all       # atualiza tudo: coleta, LLM, modelos e relatórios (copie .env.example para .env)
```

**Deploy:** cada push na `main` (e toda segunda-feira) roda o pipeline completo no Actions. O pipeline faz commit dos dados atualizados e publica o painel. Pull requests só reproduzem a análise offline. Para funcionar, o repositório precisa dos *secrets* `GROQ_API_KEY` e `GEMINI_API_KEY` e do Pages configurado com a origem *GitHub Actions*. Como o bot faz commit na `main`, rode `git pull` antes de cada push.

## Limitações

- **Amostra pequena:** cerca de 170 reuniões desde 2006. Diferenças de poucos pontos entre modelos não se distinguem de ruído.
- **Os comunicados mudaram de formato em 2016:** passaram de ~50 para ~800 palavras. Antes disso, quase não há texto para analisar.
- **Viés de look-ahead:** o LLM pode "saber" o que aconteceu depois de cada comunicado. Por isso, os resultados com LLM são um limite superior.
- **Dependência de fornecedores:** cotas gratuitas e modelos descontinuados exigem cache e fallback.

## Stack

Python · pandas · scikit-learn · SciPy · Matplotlib · Groq e Gemini APIs · Quarto · GitHub Actions · GitHub Pages

## Autor

**Luiz Gabriel Souza**: [github.com/Luizgs7](https://github.com/Luizgs7)

O código foi desenvolvido com o apoio do Claude Code (Anthropic) e revisado pelo autor. Os LLMs do Groq e do Gemini fazem parte do método.

Este projeto não é recomendação de investimento. O código está sob licença [MIT](LICENSE), e os dados pertencem às respectivas fontes.
