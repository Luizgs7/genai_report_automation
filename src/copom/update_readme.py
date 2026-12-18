"""Atualiza a seção de resultados do README a partir das métricas mais recentes.

Reescreve apenas o trecho entre os marcadores <!-- RESULTADOS:INICIO --> e
<!-- RESULTADOS:FIM -->, para que o README nunca fique com números desatualizados.

Uso: python -m copom.update_readme
"""

from __future__ import annotations

import re

from copom import report_helpers as h
from copom.config import ROOT

README = ROOT / "README.md"
START, END = "<!-- RESULTADOS:INICIO -->", "<!-- RESULTADOS:FIM -->"


def build_block(r: dict) -> str:
    p = r["proxima"]
    full_n = int(r["metricas"].query("periodo == @h.FULL").n.iloc[0])
    lines = [
        f"- **Próxima reunião ({p['reuniao_alvo']}ª, {h.data_br(p['data_alvo'])}):** "
        f"**{p['previsto']}**, com {h.pct(p['probabilidades'][p['previsto']])} de "
        "probabilidade.",
        f"- **Benchmarks** ({full_n} reuniões, 2012–2026): repetir a última decisão acerta "
        f"{h.pct(h.metric(r, h.FULL, 'persistencia', 'acuracia'))}; o consenso do mercado "
        f"(Focus) na véspera acerta {h.pct(h.metric(r, h.FULL, 'focus_vespera', 'acuracia'))}.",
        f"- **O texto ajuda?** {h.conclusion(r)}",
        "",
        f"_Atualizado automaticamente em {h.data_br(p['gerado_em'])}._",
    ]
    return "\n".join(lines)


def main() -> None:
    text = README.read_text()
    if START not in text or END not in text:
        raise RuntimeError("Marcadores de resultados não encontrados no README.md")
    block = f"{START}\n{build_block(h.load())}\n{END}"
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    README.write_text(new)
    print("README: seção de resultados atualizada")


if __name__ == "__main__":
    main()
