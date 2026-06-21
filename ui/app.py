import html
import os
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from supportflow.ui_client import SupportFlowAPI, SupportFlowAPIError


st.set_page_config(
    page_title="SupportFlow AI",
    page_icon="SF",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');
    :root {
        --ink: #17332d;
        --cream: #f6f0e4;
        --paper: #fffdf7;
        --coral: #e66a4e;
        --teal: #167d72;
        --line: rgba(23, 51, 45, .14);
    }
    .stApp {
        color: var(--ink);
        background:
            radial-gradient(circle at 82% 8%, rgba(230,106,78,.16), transparent 24rem),
            radial-gradient(circle at 8% 92%, rgba(22,125,114,.13), transparent 28rem),
            var(--cream);
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 { font-family: 'Fraunces', serif !important; color: var(--ink) !important; }
    [data-testid="stSidebar"] {
        background: rgba(255,253,247,.88);
        border-right: 1px solid var(--line);
    }
    .hero {
        padding: 1.2rem 0 1rem;
        border-bottom: 1px solid var(--line);
        margin-bottom: 1.2rem;
    }
    .eyebrow { color: var(--coral); font-weight: 700; letter-spacing: .14em; font-size: .72rem; }
    .hero h1 { font-size: clamp(2.5rem, 5vw, 4.8rem); line-height: .96; margin: .35rem 0; }
    .hero p { max-width: 42rem; color: #526760; font-size: 1.05rem; }
    .status-pill {
        display: inline-block; padding: .3rem .65rem; border-radius: 999px;
        background: rgba(22,125,114,.12); color: var(--teal); font-size: .76rem; font-weight: 700;
    }
    .signal-card {
        padding: 1rem; border: 1px solid var(--line); border-radius: 16px;
        background: rgba(255,253,247,.78); min-height: 118px;
    }
    .signal-card strong { display: block; font-size: .72rem; text-transform: uppercase; letter-spacing: .1em; color: #74837e; }
    .signal-card span { display: block; font-family: 'Fraunces', serif; font-size: 1.25rem; margin-top: .45rem; }
    [data-testid="stChatMessage"] {
        background: rgba(255,253,247,.78); border: 1px solid var(--line); border-radius: 18px;
        padding: .35rem .8rem; margin-bottom: .7rem;
    }
    .source-card { border-left: 3px solid var(--teal); padding: .45rem .8rem; margin: .45rem 0; background: rgba(22,125,114,.05); }
    .warning-card { border-left: 3px solid var(--coral); padding: .65rem .9rem; background: rgba(230,106,78,.08); }
    .timeline-event { border-left: 2px solid rgba(22,125,114,.3); padding: 0 0 .8rem .8rem; font-size: .86rem; }
    .timeline-event b { color: var(--teal); }
    .stButton > button { border-radius: 999px; font-weight: 650; border-color: var(--ink); }
    div[data-testid="stChatInput"] { background: rgba(255,253,247,.9); }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("current_response", None)
    st.session_state.setdefault("show_editor", False)


def deployment_value(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, os.getenv(name, default))
    except StreamlitSecretNotFoundError:
        value = os.getenv(name, default)
    return str(value)


def current_api_url() -> str:
    return deployment_value("SUPPORTFLOW_API_URL") or st.session_state.api_url


def current_staff_api_key() -> str:
    return deployment_value("STAFF_API_KEY") or st.session_state.get("staff_api_key", "")


def compact(value: str | None, fallback: str = "Not linked") -> str:
    return value if value else fallback


def escaped(value: Any) -> str:
    return html.escape(str(value), quote=True)


def safe_external_url(value: Any) -> str:
    url = str(value or "")
    return url if urlparse(url).scheme in {"http", "https"} else "#"


def render_summary(response: dict[str, Any]) -> None:
    status = response.get("status", "unknown").replace("_", " ").title()
    customer = response.get("customer") or {}
    ticket = response.get("ticket") or {}
    cols = st.columns(4)
    values = [
        ("Workflow", status),
        ("Category", response.get("issue_category", "other").replace("_", " ").title()),
        ("Customer", compact(customer.get("name"))),
        ("Ticket", compact(ticket.get("ticket_id"))),
    ]
    for column, (label, value) in zip(cols, values, strict=True):
        column.markdown(
            f'<div class="signal-card"><strong>{escaped(label)}</strong>'
            f'<span>{escaped(value)}</span></div>',
            unsafe_allow_html=True,
        )


def render_evidence(response: dict[str, Any]) -> None:
    citations = response.get("citations", [])
    web_results = response.get("web_results", [])
    memories = response.get("memories", [])
    left, middle, right = st.columns(3)
    with left:
        st.subheader(f"Policy evidence · {len(citations)}")
        for citation in citations:
            with st.expander(citation.get("title", "Policy source")):
                st.caption(citation.get("chunk_id", ""))
                st.write(citation.get("excerpt", ""))
    with middle:
        st.subheader(f"Web intelligence · {len(web_results)}")
        for result in web_results:
            title = escaped(result.get("title", "External source"))
            url = escaped(safe_external_url(result.get("url", "")))
            st.markdown(
                f'<div class="source-card"><b>{title}</b><br><a href="{url}" target="_blank">Open source</a></div>',
                unsafe_allow_html=True,
            )
    with right:
        st.subheader(f"Customer memory · {len(memories)}")
        if not memories:
            st.caption("No relevant approved history recalled.")
        for memory in memories:
            st.markdown(
                f'<div class="source-card"><b>'
                f'{escaped(memory.get("memory_type", "memory")).title()}</b><br>'
                f'{escaped(memory.get("content", ""))}</div>',
                unsafe_allow_html=True,
            )


def render_tool_preview(response: dict[str, Any]) -> None:
    tool_call = response.get("pending_tool_call")
    if not tool_call:
        return
    arguments = tool_call.get("arguments", {})
    st.subheader("External action awaiting approval")
    st.markdown(
        f'<div class="warning-card"><b>{escaped(tool_call.get("name", "Tool action"))}</b><br>'
        f'{escaped(arguments.get("summary", "Review this external write before execution."))}'
        f'</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Inspect exact Jira payload"):
        st.json(arguments)


def render_audit(response: dict[str, Any]) -> None:
    with st.expander("Workflow audit trail", expanded=False):
        for event in response.get("audit_log", []):
            st.markdown(
                f'<div class="timeline-event"><b>{escaped(event.get("node", "event"))}</b><br>'
                f'{escaped(event.get("detail", ""))}</div>',
                unsafe_allow_html=True,
            )


def run_decision(action: str, edited_answer: str | None = None) -> None:
    response = st.session_state.current_response
    if not response:
        return
    payload: dict[str, str] = {"action": action}
    if edited_answer:
        payload["edited_answer"] = edited_answer
    client = SupportFlowAPI(current_api_url())
    try:
        updated = client.decide(
            response["workflow_id"],
            payload,
            staff_api_key=current_staff_api_key(),
            staff_id=st.session_state.staff_id,
        )
    except SupportFlowAPIError as exc:
        st.error(str(exc))
        return
    st.session_state.current_response = updated
    st.session_state.messages[-1] = {"role": "assistant", "content": updated["answer"]}
    st.session_state.show_editor = False
    st.rerun()


init_state()

with st.sidebar:
    st.markdown("## Case controls")
    deployed_api_url = deployment_value("SUPPORTFLOW_API_URL")
    if deployed_api_url:
        st.caption("API connection configured by deployment secrets.")
        st.code(deployed_api_url, language=None)
    else:
        st.text_input("API URL", value="http://127.0.0.1:8000", key="api_url")
    st.text_input("Staff ID", value="support-agent-01", key="staff_id")
    if deployment_value("STAFF_API_KEY"):
        st.caption("Staff authentication configured securely.")
    else:
        st.text_input("Staff API key", type="password", key="staff_api_key")
    st.divider()
    customer_id = st.text_input("Customer ID", placeholder="CUST-1031")
    ticket_id = st.text_input("Ticket ID", placeholder="TKT-2005")
    st.markdown("#### Agent actions")
    use_web = st.checkbox("Research product updates")
    create_jira = st.checkbox("Prepare Jira escalation")
    domains_raw = st.text_area(
        "Search domains",
        placeholder="aboutamazon.in\nstories.flipkart.com",
        disabled=not use_web,
        help="One allowlisted domain per line.",
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.current_response = None
        st.session_state.show_editor = False
        st.rerun()

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">EMART OPERATIONS COPILOT</div>
      <h1>Resolve with context.<br>Act with control.</h1>
      <p>Investigate customer issues across policy, history, and the live web. Every risky
      response and external write remains visible and human-approved.</p>
      <span class="status-pill">HUMAN-IN-THE-LOOP ACTIVE</span>
    </section>
    """,
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

response = st.session_state.current_response
if response:
    render_summary(response)
    if response.get("security_flags"):
        st.markdown("### Security controls")
        for flag in response["security_flags"]:
            st.markdown(
                f'<div class="warning-card">Quarantined: {escaped(flag)}</div>',
                unsafe_allow_html=True,
            )
    if response.get("risk_reasons"):
        st.markdown("### Review signals")
        for reason in response["risk_reasons"]:
            st.markdown(
                f'<div class="warning-card">{escaped(reason)}</div>',
                unsafe_allow_html=True,
            )
    render_tool_preview(response)

    if response.get("status") in {"pending_human_approval", "pending_tool_approval"}:
        st.markdown("### Human decision")
        approve_col, edit_col, reject_col = st.columns(3)
        if approve_col.button("Approve", type="primary", use_container_width=True):
            run_decision("approve")
        if edit_col.button("Edit response", use_container_width=True):
            st.session_state.show_editor = not st.session_state.show_editor
        if reject_col.button("Reject", use_container_width=True):
            run_decision("reject")
        if st.session_state.show_editor:
            edited = st.text_area("Reviewed response", value=response.get("answer", ""), height=180)
            if st.button("Submit reviewed response", type="primary"):
                run_decision("edit", edited)

    render_evidence(response)
    render_audit(response)

question = st.chat_input("Ask about a case, investigate a policy, or prepare an escalation...")
if question:
    actions = []
    if use_web:
        actions.append("search_product_updates")
    if create_jira:
        actions.append("create_jira_issue")
    payload: dict[str, Any] = {
        "question": question,
        "requested_actions": actions,
        "search_domains": [line.strip() for line in domains_raw.splitlines() if line.strip()],
    }
    if customer_id.strip():
        payload["customer_id"] = customer_id.strip()
    if ticket_id.strip():
        payload["ticket_id"] = ticket_id.strip()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Tracing policy, history, and tools..."):
        try:
            result = SupportFlowAPI(current_api_url()).answer(
                payload,
                staff_api_key=current_staff_api_key(),
                staff_id=st.session_state.staff_id,
            )
        except SupportFlowAPIError as exc:
            st.error(str(exc))
        else:
            st.session_state.current_response = result
            st.session_state.messages.append(
                {"role": "assistant", "content": result.get("answer", "No draft returned.")}
            )
            st.rerun()
