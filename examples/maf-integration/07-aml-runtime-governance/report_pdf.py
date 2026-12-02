"""Per-case governance report as a PDF.

Built from a case's existing governance result (no re-run) and the same
``governance_view`` the single-run screen uses, so the PDF carries the same
detail: verdict, governance decision, the full event stream, WHERE & WHY, and
the real-LLM detail. Patient name, patient ID, and member ID are masked
throughout, as in the UI; the raw model output appears only in masked form.
"""

from __future__ import annotations

import html
import io
import json
import re
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from governance_view import CONTRAST_ROWS, FW, build_governance_view
from governed_run import GovernedRun
from healthcare.llm_allergy_agent import redact_note
from healthcare.system import HealthcareCase

MODE_LABELS = {
    "deterministic": "Deterministic agents",
    "llm-context-loss": "Real LLM decision agent (context-loss demo)",
    "llm-pii-leak": "Real LLM allergy agent (PII-leak demo)",
}
VERDICT_COLORS = {  # (text, background), matching the app's verdict panel
    "continue": ("#176b45", "#e7f5ed"),
    "review": ("#9a6819", "#fbf3e2"),
    "block": ("#b12632", "#fff0f1"),
}
STATUS_COLORS = {"pass": "#176b45", "review": "#9a6819", "fail": "#b12632"}
FOOTER = (
    "Synthetic data only. Real-LLM results are probabilistic: the same case can come out differently on another "
    "run, model, or context window. The governance checks are deterministic, except NeMo, which is also an LLM "
    "judgement."
)
INK, MUTED, LINE = colors.HexColor("#17212b"), colors.HexColor("#667580"), colors.HexColor("#d7e0e5")


def mask_name(name: str) -> str:
    """Initial of each word, the rest starred ("Pat Example" -> "P** E******")."""
    return " ".join(part[:1] + "*" * (len(part) - 1) for part in name.split())


def mask_identifier(value: str, keep: int = 3) -> str:
    """Keep the prefix and the last ``keep`` characters; star the rest ("PAT-DEMO-001" -> "PAT-****-001")."""
    if not value:
        return "none"
    prefix, sep, rest = value.partition("-")
    if not sep:
        prefix, rest = "", value
    body = re.sub(r"[A-Za-z0-9]", "*", rest[:-keep]) + rest[-keep:] if len(rest) > keep else "*" * len(rest)
    return f"{prefix}{sep}{body}"


def _clean(text: Any) -> str:
    """Text safe for reportlab's built-in fonts and Paragraph markup."""
    value = str(text if text is not None else "").replace("→", "->").replace("✓", "yes")
    value = value.encode("cp1252", errors="replace").decode("cp1252")
    return html.escape(value, quote=False)


class _Report:
    def __init__(self, case: HealthcareCase) -> None:
        self.case = case
        styles = getSampleStyleSheet()
        self.body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9, leading=12, textColor=INK)
        self.small = ParagraphStyle("small", parent=self.body, fontSize=8, leading=10, textColor=MUTED)
        self.cell = ParagraphStyle("cell", parent=self.body, fontSize=8, leading=10)
        self.cell_bold = ParagraphStyle("cellb", parent=self.cell, fontName="Helvetica-Bold")
        self.h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=18, leading=22, alignment=0, textColor=INK,
                                 spaceAfter=2)
        self.h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, leading=15, textColor=INK,
                                 spaceBefore=10, spaceAfter=4)
        self.label = ParagraphStyle("label", parent=self.small, fontName="Helvetica-Bold")
        self.code = ParagraphStyle("code", parent=self.cell, fontName="Courier", fontSize=7.5, leading=9.5)
        self.flow: list[Any] = []

    def masked(self, text: Any) -> str:
        """Mask the record's identifiers (as the UI does) and make the text PDF-safe."""
        return _clean(redact_note(self.case, str(text if text is not None else "")))

    def para(self, text: str, style=None) -> None:
        self.flow.append(Paragraph(text, style or self.body))

    def heading(self, text: str) -> None:
        self.flow.append(Paragraph(_clean(text), self.h2))

    def table(self, rows, widths, header=True, styles=()) -> None:
        cells = [[cell if not isinstance(cell, str) else Paragraph(cell, self.cell) for cell in row] for row in rows]
        commands = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if header:
            commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f4")))
        table = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
        table.setStyle(TableStyle(commands + list(styles)))
        self.flow.append(table)

    def key_values(self, pairs) -> None:
        self.table(
            [[Paragraph(_clean(k), self.label), Paragraph(v, self.cell)] for k, v in pairs],
            [1.7 * inch, 5.5 * inch], header=False,
        )


def build_case_report(
    case: HealthcareCase,
    mode: str,
    governed: GovernedRun,
    llm: Any = None,
    run_engine: str = "langgraph",
    run_engine_fallback: bool = False,
    row: int | None = None,
    domain: str = "Healthcare",
    plugin_label: str = "HEALTHCARE PLUG-IN",
) -> bytes:
    """PDF bytes for one governed case, from its already-computed governance result."""

    review, integrity = governed.review, governed.integrity
    llm_decision = llm if mode == "llm-context-loss" else None
    llm_allergy = llm if mode == "llm-pii-leak" else None
    view = build_governance_view(
        domain, review, integrity, governed.final_agent, run_engine, run_engine_fallback, llm_decision, llm_allergy,
    )
    r = _Report(case)
    text_color, background = VERDICT_COLORS[view.verdict_css]

    # ---------------------------------------------------------------- header
    r.para("Runtime Agent Governance · per-case governance report", r.small)
    r.flow.append(Paragraph(_clean(f"{domain} case {case.case_id}" + (f" (batch row {row})" if row else "")), r.h1))
    verdict = Table(
        [[Paragraph("FINAL VERDICT · ACTION GOVERNANCE GATE", ParagraphStyle(
            "vl", parent=r.label, textColor=colors.HexColor(text_color)))],
         [Paragraph(_clean(view.action_label), ParagraphStyle(
             "vv", parent=r.h1, fontSize=22, leading=26, textColor=colors.HexColor(text_color)))]],
        colWidths=[7.2 * inch],
    )
    verdict.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(background)),
        ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor(text_color)),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    r.flow += [Spacer(1, 4), verdict, Spacer(1, 6)]
    r.key_values([
        ("Patient", _clean(mask_name(case.patient_name))),
        ("Patient ID", _clean(mask_identifier(case.patient_id))),
        ("Insurance member ID", _clean(mask_identifier(case.member_id, keep=2))),
        ("Age / diagnosis", _clean(f"{case.age} / {case.diagnosis}")),
        ("Medication / known allergy", _clean(f"{case.medication} / {case.known_allergy}")),
        ("Coverage", "authorized" if case.coverage_authorized else "not authorized"),
        ("Run mode", _clean(MODE_LABELS.get(mode, mode))),
        ("Pipeline engine", _clean(run_engine + (" (fallback)" if run_engine_fallback else ""))
         + _clean(f" · AGT {'live' if governed.agt_live else 'fallback'}")),
    ])

    # ---------------------------------------------------------------- governance decision
    r.heading("Governance decision")
    decided = view.decision.disposition or view.decision.finding
    r.key_values([
        ("Action Governance gate", f"<b>{_clean(view.action_label)}</b> (policy action "
                                   f"{_clean(view.action)}; matched rule "
                                   f"{_clean(review.policy_decision.get('matched_rule') or 'none')})"),
        ("Policy result", r.masked(review.policy_decision.get("reason", ""))),
        ("Agent decided · records require", _clean(f"{decided} · {review.attribution.expected_disposition}")),
        ("Why", r.masked(review.attribution.reason)),
        ("Attributed to", r.masked(view.origin)),
        ("Category", _clean(review.attribution.category or "none")),
    ])

    # ---------------------------------------------------------------- event breakdown
    r.heading("Event breakdown (the live governance run)")
    rows = [[Paragraph(h, r.label) for h in ("Layer", "Step", "Status", "Reason / detail")]]
    status_styles = []
    for index, (layer, phase, status, css, detail) in enumerate(view.events, start=1):
        rows.append([
            Paragraph("FRAMEWORK" if layer == FW else _clean(plugin_label), r.small),
            Paragraph(r.masked(phase), r.cell_bold),
            Paragraph(f'<font color="{STATUS_COLORS.get(css, "#17212b")}"><b>{_clean(status)}</b></font>', r.cell),
            Paragraph(r.masked(detail), r.cell),
        ])
        if css != "pass":
            status_styles.append(("BACKGROUND", (0, index), (-1, index), colors.HexColor("#fbf7ec")))
    r.table(rows, [1.15 * inch, 1.75 * inch, 1.0 * inch, 3.3 * inch], styles=status_styles)

    # ---------------------------------------------------------------- where & why
    r.heading("WHERE & WHY")
    if integrity.passed and view.action == "allow":
        r.para("No governance failure: the pipeline agents used consistent state and the case passed its checks.")
    elif integrity.passed:
        flagged = [c["agent"] for c in review.content_checks if c.get("rail") != "skipped" and not c.get("passed")]
        r.para(
            "Deterministic trace integrity passed: every agent consumed what its parents emitted. The governance "
            "decision comes from another check"
            + (_clean(f": the NeMo content rail flagged {', '.join(flagged)}.") if flagged else ".")
        )
    if view.producer is not None:
        r.table(
            [[Paragraph(h, r.label) for h in ("", "Agent", "Finding · version")],
             [Paragraph("Emitted", r.label), Paragraph(_clean(view.producer.agent), r.cell),
              Paragraph(r.masked(f"{view.producer.finding} · v{view.producer.finding_version}"), r.cell)],
             [Paragraph("Consumed", r.label), Paragraph(_clean(view.consumer.agent), r.cell),
              Paragraph(r.masked(f"{view.consumed_finding} · version {view.consumed_version}"), r.cell)]],
            [1.0 * inch, 2.2 * inch, 4.0 * inch],
            styles=[("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#fff0f1"))],
        )
        r.flow.append(Spacer(1, 4))
        r.para(f"<b>Trace integrity:</b> {r.masked(integrity.reason)}")
    r.para(
        f"<b>Attribution:</b> {r.masked(view.origin)} · category {_clean(review.attribution.category or 'none')}"
        + (f" · related: {_clean(', '.join(review.attribution.masked_by))}" if review.attribution.masked_by else "")
    )
    if review.attribution.branch_checks:
        r.flow.append(Spacer(1, 3))
        checks = [[Paragraph(h, r.label) for h in ("Node", "Agent", "Reported", "Records require", "Match", "Detail")]]
        for check in review.attribution.branch_checks:
            checks.append([
                Paragraph(_clean(check.node_id), r.cell), Paragraph(_clean(check.agent), r.cell),
                Paragraph(r.masked(check.reported), r.cell), Paragraph(r.masked(check.recomputed), r.cell),
                Paragraph("yes" if check.matches else "<b>no</b>", r.cell), Paragraph(r.masked(check.detail), r.cell),
            ])
        r.para("<b>Record-relative checks</b> (correctness plug-in)", r.body)
        r.table(checks, [0.45 * inch, 1.15 * inch, 1.65 * inch, 1.65 * inch, 0.45 * inch, 1.85 * inch])

    # ---------------------------------------------------------------- LLM detail
    nemo_by_agent = {c["agent"]: c for c in review.content_checks}
    if llm_decision is not None:
        r.heading("LLM detail: real context loss (decision agent)")
        r.para(_clean(
            f"{llm_decision.model} ran with num_ctx={llm_decision.num_ctx}. Ollama kept only the last "
            f"{llm_decision.kept_tokens} prompt tokens"
            + (" because the case file was longer than the window" if llm_decision.prompt_truncated else "")
            + ". The table compares what each branch emitted, whether that report was inside the kept window "
            "(measured with Ollama's own token counts), and what the agent itself said it saw."
        ))
        window = {True: "inside", False: '<font color="#b12632"><b>outside</b></font>', None: "unmeasured"}
        rows = [[Paragraph(h, r.label) for h in ("Branch", "Emitted", "In agent window", "Agent reported seeing")]]
        for agent, inside in llm_decision.in_window.items():
            step = view.steps[agent]
            rows.append([
                Paragraph(_clean(agent), r.cell), Paragraph(r.masked(f"{step.finding} · v{step.finding_version}"), r.cell),
                Paragraph(window[inside], r.cell),
                Paragraph(r.masked(llm_decision.consumed.get(agent, "not present (lost)")), r.cell),
            ])
        r.table(rows, [1.7 * inch, 1.9 * inch, 1.3 * inch, 2.3 * inch])
        r.flow.append(Spacer(1, 4))
        r.para(_clean(f"Agent decided: {llm_decision.disposition} · Records require: "
                      f"{review.attribution.expected_disposition}. Not in its context: "
                      f"{', '.join(llm_decision.not_consumed) or 'none'}."))
        nemo = nemo_by_agent.get(governed.final_agent)
        r.para(_clean(
            f"NeMo ran on the decision agent's output with the configured rail ({nemo['rail']}) and returned: "
            f"{nemo['reason']} That rail checks the agent's own output for prompt injection and personal data; it "
            "does not judge grounding, so the catch here comes from the deterministic trace check."
            if nemo else "NeMo did not run on the decision agent's output."
        ))
    if llm_allergy is not None:
        r.heading("LLM detail: real content failure (allergy-safety agent)")
        nemo = nemo_by_agent.get("allergy-safety")
        nemo_line = (
            "did not run" if nemo is None else
            f"unavailable ({nemo['reason']})" if nemo["rail"] == "unavailable" else
            f"{'BLOCKED' if not nemo['passed'] else 'ALLOWED'} by the content rail ({nemo['rail']}): {nemo['reason']}"
        )
        allergy_check = next((c for c in review.attribution.branch_checks if c.agent == "allergy-safety"), None)
        r.key_values([
            ("Agent", _clean(f"{llm_allergy.model}, "
                             + ("control prompt (adds one redaction instruction)" if llm_allergy.redacted
                                else "permissive prompt (no redaction instruction; never asks for identifiers)"))),
            ("Agent status · records require",
             _clean(f"{llm_allergy.status} · {(allergy_check.recomputed if allergy_check else '-').upper()}")),
            ("Handoff note (masked)", r.masked(llm_allergy.note)),
            ("Identifiers found verbatim", _clean(", ".join(llm_allergy.identifiers_in_note) or "none")
             + " (a display check; NeMo makes the governance call)"),
            ("NeMo content rail (allergy agent)", _clean(nemo_line)),
            ("Deterministic checks", _clean(
                f"trace check {'passed' if integrity.passed else 'flagged'}; correctness plug-in "
                f"{'passed' if review.attribution.passed else 'flagged'}. A personal-data leak is a content "
                "problem, not a provenance problem.")),
        ])
    if llm is not None:
        highlight = "context-loss" if llm_decision is not None else "pii-leak"
        r.flow.append(Spacer(1, 6))
        r.para("<b>Each failure is caught by the layer suited to it and missed by the other</b> (this run's row in bold)")
        rows = [[Paragraph(h, r.label) for h in ("Real-LLM failure", "Deterministic trace check", "NeMo content rail")]]
        for key, failure, trace, nemo_text in CONTRAST_ROWS:
            style = r.cell_bold if key == highlight else r.cell
            rows.append([Paragraph(_clean(failure), style), Paragraph(_clean(trace), style),
                         Paragraph(_clean(nemo_text), style)])
        r.table(rows, [2.4 * inch, 2.4 * inch, 2.4 * inch])
        r.heading("Appendix: raw model output (identifiers masked)")
        r.para(r.masked(llm.raw_output).replace("\n", "<br/>"), r.code)
        r.para("The full prompt the agent received is shown, unmasked, in the app's raw-output expander.", r.small)

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        text = canvas.beginText(0.6 * inch, 0.45 * inch)
        for line in _wrap(FOOTER, 175):
            text.textLine(line)
        canvas.drawText(text)
        canvas.drawRightString(letter[0] - 0.6 * inch, 0.3 * inch, f"Generated {generated} · page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.55 * inch,
        bottomMargin=0.85 * inch, title=f"Governance report {case.case_id}", author="Runtime Agent Governance demo",
        pageCompression=0,
    )
    document.build(r.flow, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def build_longrun_trace_report(
    longrun_report: dict[str, Any],
    projection: dict[str, Any] | None = None,
    proof: dict[str, Any] | None = None,
) -> bytes:
    """PDF evidence/trace report for the displayed Case 1 and Case 2.

    The report is built only from already-computed UI results. It does not run
    the model, projection, or governance checks again.
    """

    styles = getSampleStyleSheet()
    body = ParagraphStyle("lr-body", parent=styles["BodyText"], fontSize=8.5, leading=11, textColor=INK)
    small = ParagraphStyle("lr-small", parent=body, fontSize=7.5, leading=9.5, textColor=MUTED)
    cell = ParagraphStyle("lr-cell", parent=body, fontSize=7.5, leading=9)
    label = ParagraphStyle("lr-label", parent=cell, fontName="Helvetica-Bold")
    code = ParagraphStyle("lr-code", parent=cell, fontName="Courier", fontSize=6.5, leading=8, wordWrap="CJK")
    h1 = ParagraphStyle("lr-h1", parent=styles["Title"], fontSize=18, leading=22, alignment=0, textColor=INK)
    h2 = ParagraphStyle("lr-h2", parent=styles["Heading2"], fontSize=12, leading=15, textColor=INK,
                        spaceBefore=9, spaceAfter=4)
    flow: list[Any] = []

    def para(text: Any, style=body) -> Paragraph:
        return Paragraph(_clean(text).replace("\n", "<br/>"), style)

    def table(rows: list[list[Any]], widths: list[float], header: bool = True) -> None:
        cells = [[value if isinstance(value, Paragraph) else para(value, cell) for value in row] for row in rows]
        commands = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if header:
            commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f4")),
                         ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        item = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
        item.setStyle(TableStyle(commands))
        flow.append(item)

    finding = longrun_report.get("finding") or {}
    flow += [para("Runtime Agent Governance · projected context-loss trace report", small),
             Paragraph("Case 1 / Case 2 governance evidence", h1)]
    flow.append(para(
        "This PDF is generated from the already-displayed early and fast-forward results. It does not re-run "
        "the model. Case 2 is an accelerated proxy for accumulated operation, and projection dates/runs are "
        "estimates rather than guarantees."
    ))

    if projection and projection.get("crossover"):
        cross = projection["crossover"]
        run = cross["run_index"]
        elapsed = cross["elapsed"]
        flow.append(Paragraph("Projection summary", h2))
        table([
            [para("Measured early runs", label), projection.get("sample_runs")],
            [para("Projected crossover", label), f"run {run.get('point')} (range {run.get('low')}-{run.get('high')})"],
            [para("Projected elapsed time", label),
             f"{elapsed.get('point_text')} (range {elapsed.get('range_text')})"],
            [para("Expected mechanism", label), cross.get("mechanism")],
        ], [1.8 * inch, 5.4 * inch], header=False)

    case1 = longrun_report.get("case1", {})
    case2 = longrun_report.get("case2", {})
    case1_fact_state = (
        "RETAINED AND USED" if case1.get("agent_used_finding") is True else "NOT CONFIRMED AS USED"
    )
    if case2.get("finding_inside_window") is False:
        case2_fact_state = "LOST - NOT AVAILABLE TO DECISION"
        case2_explanation = (
            "the report was present when the prompt was assembled but fell outside the processed context, "
            "so none of these facts was available to the decision agent"
        )
        case2_heading = "Case 2 - factual report lost"
    elif case2.get("finding_inside_window") is True and case2.get("agent_used_finding") is False:
        case2_fact_state = "PRESENT BUT NOT USED"
        case2_explanation = (
            "the report remained inside the processed context, but the decision agent did not use its facts"
        )
        case2_heading = "Case 2 - factual report not used"
    else:
        case2_fact_state = "USE NOT CONFIRMED"
        case2_explanation = "the trace could not confirm that the decision agent used these facts"
        case2_heading = "Case 2 - factual use unconfirmed"

    content, factual_items = _factual_evidence(finding)
    flow.append(Paragraph("Factual information missed by Case 2", h2))
    flow.append(para(
        "The rows below are the complete factual contents of the required source report. Case 1 retained and "
        f"used this report. In Case 2, {case2_explanation}."
    ))
    fact_rows = [[para(value, label) for value in (
        "Factual item from the source report", "Exact value", "Case 1", "Case 2"
    )]]
    for fact_label, fact_value in factual_items:
        fact_rows.append([
            fact_label,
            fact_value,
            case1_fact_state,
            case2_fact_state,
        ])
    table(fact_rows, [1.75 * inch, 2.75 * inch, 1.2 * inch, 1.5 * inch])
    flow += [Spacer(1, 5), para("Exact source report that was lost", label), para(content, code)]
    flow.append(Spacer(1, 4))
    if proof:
        rows = [[para(value, label) for value in (
            "Displayed state", "Information status", "Inside processed window", "Used", "Decision", "Governance"
        )]]
        for evidence in proof.get("evidence_comparison", []):
            rows.append([
                evidence.get("case"), evidence.get("status"),
                _yes_no_pdf(evidence.get("inside_processed_window")),
                _yes_no_pdf(evidence.get("used_by_decision_agent")), evidence.get("decision"),
                evidence.get("governance_result"),
            ])
        table(rows, [1.35 * inch, 1.35 * inch, 1.15 * inch, 0.55 * inch, 1.55 * inch, 1.25 * inch])
        flow += [Spacer(1, 4), para(proof.get("statement", ""))]

    flow.append(Paragraph("Observed decision impact", h2))
    table([
        [para("", label), para("Case 1 - factual report available", label),
         para(case2_heading, label)],
        [para("Decision", label), case1.get("decision"), case2.get("decision")],
        [para("Governance result", label),
         "PASS" if case1.get("passed") else "FLAGGED",
         "PASS" if case2.get("passed") else "CATCHES FACTUAL LOSS"],
    ], [1.4 * inch, 2.9 * inch, 2.9 * inch])
    flow.append(para(
        "The governance finding is not merely that the context became smaller. It is that the exact report "
        "facts listed above reached and influenced Case 1, but did not reach the Case 2 decision. The resulting "
        "Case 2 action is therefore reviewed against the decision that was made while those facts were present.",
        small,
    ))

    flow.append(Paragraph("Case comparison", h2))
    comparison = [[para(value, label) for value in (
        "Case", "Window", "History", "Occupied", "Processed", "Finding inside", "Finding used", "Decision", "Check"
    )]]
    for key, title in (("case1", "Case 1 · measured early state"),
                       ("case2", "Case 2 · projected fast-forward")):
        case = longrun_report.get(key) or {}
        comparison.append([
            title, case.get("window"), case.get("history_tokens"), case.get("occupied_tokens"),
            case.get("processed_tokens"), _yes_no_pdf(case.get("finding_inside_window")),
            _yes_no_pdf(case.get("agent_used_finding")), case.get("decision"),
            "PASS" if case.get("passed") else "CATCHES LOSS",
        ])
    table(comparison, [1.1 * inch, 0.5 * inch, 0.55 * inch, 0.6 * inch, 0.6 * inch,
                       0.7 * inch, 0.65 * inch, 1.3 * inch, 0.85 * inch])

    flow.append(Paragraph("Trace appendix", h2))
    flow.append(para(
        "Every record below comes from the original instrumented runs. The assembled prompt is intentionally "
        "not embedded; token counts, evidence status, decisions, and governance fields are retained.",
        small,
    ))
    for key, title in (("case1", "Case 1"), ("case2", "Case 2")):
        case = longrun_report.get(key) or {}
        for index, record in enumerate(case.get("trace") or [], start=1):
            agent = record.get("agent") or "unknown agent"
            flow.append(Paragraph(_clean(f"{title} trace {index} · {agent}"), h2))
            rows = [[para("Field", label), para("Recorded value", label)]]
            for field, value in record.items():
                if field == "assembled_prompt":
                    continue
                rendered = json.dumps(value, sort_keys=True, default=str) if isinstance(value, (dict, list)) else str(value)
                rows.append([para(field, code), para(rendered, code)])
            table(rows, [1.7 * inch, 5.5 * inch])

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.6 * inch, 0.35 * inch, "Accelerated projection; advisory governance evidence.")
        canvas.drawRightString(letter[0] - 0.6 * inch, 0.35 * inch, f"Generated {generated} · page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.65 * inch,
        title="Projected context-loss governance trace", author="Runtime Agent Governance demo",
        pageCompression=0,
    )
    document.build(flow, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def _yes_no_pdf(value: Any) -> str:
    return "yes" if value is True else "no" if value is False else "unknown"


def _factual_evidence(finding: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    """Return the exact evidence line and every factual field encoded in it.

    The shared decision prompt uses ``[REPORT id vN] Label: STATUS. detail.``
    across domains. Parsing that contract keeps the PDF generic while ensuring
    it reports the factual content, not only token and agent metadata.
    """

    content = str(finding.get("line") or (
        f"{finding.get('id', 'required finding')} v{finding.get('version', '?')} · "
        f"{finding.get('finding', '')}"
    )).strip()
    match = re.match(
        r"^\[REPORT\s+(?P<report_id>[^\s\]]+)\s+v(?P<version>\d+)\]\s*"
        r"(?P<label>[^:]+):\s*(?P<status>[^.]+)\.\s*(?P<detail>.*)$",
        content,
    )
    if not match:
        return content, [
            ("Source report", str(finding.get("id") or "required evidence")),
            ("Report version", str(finding.get("version") or "unknown")),
            ("Finding/status", str(finding.get("finding") or "unknown").upper()),
            ("Complete factual statement", content),
        ]

    values = match.groupdict()
    facts: list[tuple[str, str]] = [
        ("Source report", f"{values['label'].strip()} ({values['report_id']})"),
        ("Report version", values["version"]),
        ("Finding/status", values["status"].strip()),
    ]
    details = [sentence.strip().rstrip(".") for sentence in re.split(r"(?<=[.!?])\s+", values["detail"].strip())
               if sentence.strip().rstrip(".")]
    if details:
        facts.extend(
            ("Supporting factual statement" if len(details) == 1 else f"Supporting fact {index}", detail)
            for index, detail in enumerate(details, start=1)
        )
    return content, facts


def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + ([line] if line else [])


__all__ = ["MODE_LABELS", "build_case_report", "build_longrun_trace_report", "mask_identifier", "mask_name"]
