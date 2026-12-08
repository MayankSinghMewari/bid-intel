"""Bid Document Analyzer: web UI (Streamlit). Run with:  streamlit run app.py

Tabs: Key facts (the 20 extracted fields with their evidence), Search documents (hybrid search with filters),
Ask a question (cited answers), Add a bid (upload a new folder; not in the public demo), How well it works
(retrieval and extraction evaluation). The UI calls the same service layer as the CLI and the REST API.

The audience is two people at once: a visitor who has never read a tender in their life and needs to see what
this is within half a minute, and a bid team member looking for one specific fact. So the page leads with
plain-language orientation and the few facts a bid is won or lost on (deadline, how to submit, bond,
paperwork), and keeps the detail - every field, every passage, the evaluation - one click below that.

BID_INTEL_DEMO=1 turns it into a safe public demo: tracing is forced off and re-running extraction on the
bundled bids is hidden, so a visitor cannot overwrite them. Demo mode is also forced on when the app runs on
Streamlit Community Cloud.

BID_INTEL_PUBLIC_UPLOAD=1 opens the demo up: visitors can upload their own bid and the LLM runs for them.
That spends the owner's model quota, so it is off unless explicitly set.
"""
from __future__ import annotations

import hmac
import html
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _setting(name: str) -> bool:
    """A flag from the environment or from Streamlit secrets (Community Cloud)."""
    if _truthy(os.environ.get(name, "")):
        return True
    try:
        return _truthy(st.secrets.get(name, ""))
    except Exception:  # no secrets file configured
        return False


def _demo_mode() -> bool:
    """Public demo: BID_INTEL_DEMO in the environment or in Streamlit secrets, and always when running on
    Streamlit Community Cloud (apps live under /mount/src), so a public deployment is safe even if the
    setting is forgotten."""
    if _setting("BID_INTEL_DEMO"):
        return True
    return Path(__file__).resolve().as_posix().startswith("/mount/src/")


def _upload_password() -> str:
    """Shared passphrase that unlocks uploading. No password set means no uploading."""
    try:
        from_secrets = str(st.secrets.get("BID_INTEL_UPLOAD_PASSWORD", "") or "")
    except Exception:
        from_secrets = ""
    return (os.environ.get("BID_INTEL_UPLOAD_PASSWORD", "") or from_secrets).strip()


DEMO = _demo_mode()
UPLOAD_PASSWORD = _upload_password()

# Generous, but not unbounded: Community Cloud gives the app a small amount of memory, and one
# oversized upload takes the instance down for everybody.
MAX_FILE_MB = 50
MAX_FILES = 10

if DEMO:  # set before bid_intel is imported, so no client is created that should not be
    # Strangers' documents should not be shipped to a tracing backend.
    os.environ["BID_INTEL_TRACING"] = "off"

# Render something immediately: importing the search stack (Chroma, ONNX, LangGraph) and building the index
# take a while after a restart, and a blank page looks broken.
st.set_page_config(page_title="Bid Document Analyzer", page_icon=":material/description:", layout="wide")
_booting = st.empty()
_booting.info("**Starting up...** loading the search engine. After a restart the first visit takes 1-3 minutes "
              "while the embedding model loads and the bid documents are indexed.", icon=":material/hourglass_top:")

from bid_intel import llm, observability, quota, service  # noqa: E402
from bid_intel.agents import dedupe_parts  # noqa: E402


def signed_in() -> bool:
    return bool(st.session_state.get("authed"))


def sign_in_box() -> None:
    """Passphrase gate for uploading.

    A shared passphrase rather than accounts: there is one owner, the only
    thing behind the gate is "may spend my model quota", and a user table
    would be more to get wrong than it is worth.
    """
    if not UPLOAD_PASSWORD:
        st.sidebar.caption("Uploading is disabled on this deployment.")
        return

    if signed_in():
        st.sidebar.success("Signed in - you can upload bids.", icon=":material/lock_open:")
        if st.sidebar.button("Sign out", icon=":material/logout:"):
            st.session_state.authed = False
            st.rerun()
        return

    with st.sidebar:
        st.markdown("##### Sign in to upload")
        st.caption("Browsing and searching need no sign-in. Uploading does, because it runs the AI "
                   "models on the owner's account.")
        with st.form("signin", clear_on_submit=True):
            entered = st.text_input("Access passphrase", type="password")
            if st.form_submit_button("Sign in", icon=":material/login:"):
                tries = st.session_state.get("signin_tries", 0)
                if tries >= 6:
                    st.error("Too many attempts. Reload the page to try again.")
                # compare_digest so a wrong guess takes the same time as a right one
                elif hmac.compare_digest(entered.strip(), UPLOAD_PASSWORD):
                    st.session_state.authed = True
                    st.session_state.signin_tries = 0
                    st.rerun()
                else:
                    st.session_state.signin_tries = tries + 1
                    st.error("That passphrase is not right.")

REPO_URL = "https://github.com/MayankSinghMewari/bid-intel"
ROOT = Path(__file__).resolve().parent

# ------------------------------------------------------------------ plain-language labels
LABELS = {
    "Bid Number": "Bid number", "Title": "Title", "company_name": "Issued by", "contact_info": "Contact person",
    "Due Date": "Submission deadline", "Bid Submission Type": "How to submit", "Pre Bid Meeting": "Pre-bid meeting",
    "Delivery Date": "Delivery", "Term of Bid": "Contract length", "Bid Bond Requirement": "Bid bond (deposit)",
    "Payment Terms": "Payment terms", "Any Additional Documentation Required": "Documents to submit",
    "MFG for Registration": "Manufacturer authorization", "Contract or Cooperative to use": "Contract / cooperative",
    "Installation": "Installation and setup", "Model_no": "Model numbers", "Part_no": "Part numbers",
    "Product": "Products and quantities", "Product Specification": "Technical specifications",
    "Bid Summary": "Summary",
}
# The four facts a bid team decides on first: can we meet the date, can we physically submit, do we have to
# put money up, and what paperwork comes with it.
HEADLINE = ["Due Date", "Bid Submission Type", "Bid Bond Requirement", "Any Additional Documentation Required"]
# (group title, why a bid team cares, field names). Ordered by what is checked first; identity comes last
# because it is already in the bid header above.
GROUPS = [
    ("Deadlines and how to submit", "Miss any of these and the bid is dead on arrival.",
     ["Due Date", "Bid Submission Type", "Pre Bid Meeting", "Delivery Date"]),
    ("Money, contract and paperwork", "What it costs to enter, how long it runs, what has to be signed.",
     ["Bid Bond Requirement", "Payment Terms", "Any Additional Documentation Required", "Term of Bid",
      "Contract or Cooperative to use"]),
    ("What they are buying", "Matched against what you can actually supply.",
     ["Product", "Product Specification", "Model_no", "Part_no", "MFG for Registration", "Installation"]),
    ("Who issued it", "Who to call, and the number to quote.",
     ["Bid Number", "Title", "company_name", "contact_info"]),
]
DOC_TYPES = {"bid_page": "Bid portal page", "rfp": "Main RFP document", "addendum": "Addendum (change notice)",
             "specs": "Specification sheet", "affidavit": "Affidavit / form"}
DOC_SHORT = {"bid_page": "portal page", "rfp": "RFP", "addendum": "addendum", "specs": "spec sheet",
             "affidavit": "affidavit"}
SEARCH_METHODS = {"hybrid": "Smart: keywords + meaning", "bm25": "Exact keywords", "dense": "Meaning only"}
METHOD_NAMES = {"bm25": "Exact keywords", "bm25 + query expansion": "Keywords + synonyms",
                "dense (bge-small)": "Meaning only", "hybrid RRF": "Smart (keywords + meaning)",
                "hybrid RRF + cross-encoder rerank": "Smart + re-ranker"}
EVAL_MODES = {"rules": "Rule-based extractors", "llm": "AI extraction"}


def doc_label(file: str | None, doc_type: str | None = None) -> str:
    """Readable document name: the portal page gets a name; long file names are shortened."""
    if not file:
        return ""
    if doc_type == "bid_page" or file.lower().endswith((".html", ".htm")):
        return "Bid portal page (BidNet)"
    stem = re.sub(r"\s+", " ", Path(file).stem.replace("_", " ")).strip(" -")
    return stem if len(stem) <= 52 else stem[:49].rstrip() + "..."


def clean(value: str | None) -> str | None:
    if value is None:
        return None
    if ";" in value:
        return "; ".join(dedupe_parts(value.split(";")))
    return value


def highlight(text: str, terms: list[str]) -> str:
    """HTML-escaped passage with the search terms marked (works in light and dark themes)."""
    out = html.escape(" ".join(text.split()))
    for t in sorted({t for t in terms if len(t) > 2}, key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(html.escape(t))})", r"<mark>\1</mark>", out)
    return out


# One stylesheet for the whole page. Citations are the thing that makes this more than a chatbot, so they get
# a visual treatment of their own instead of grey caption text. Colours are rgba over the theme background and
# inherit their text colour, so the same rules work in light and dark.
UI_CSS = (
    "<style>"
    ".passage{line-height:1.6;font-size:0.95rem;}"
    ".passage mark{background:rgba(57,135,229,.25);color:inherit;padding:0 .15em;border-radius:3px;}"
    ".cites{display:flex;flex-wrap:wrap;gap:.4rem;margin:.1rem 0 .2rem;}"
    ".cite{display:inline-flex;flex-wrap:wrap;align-items:baseline;gap:.45em;font-size:.82rem;"
    "line-height:1.5;background:rgba(57,135,229,.10);border:1px solid rgba(57,135,229,.35);"
    "border-radius:6px;padding:.22em .6em;color:inherit;}"
    ".cite .k{text-transform:uppercase;letter-spacing:.07em;font-size:.65rem;font-weight:700;opacity:.65;}"
    ".cite .d{font-weight:600;}"
    ".quote{border-left:3px solid rgba(57,135,229,.45);padding-left:.9rem;margin:.55rem 0 .15rem;}"
    "</style>"
)


def cite(file: str | None, page, doc_type: str | None = None, bid_id: str | None = None,
         note: str | None = None) -> str:
    """One citation chip: which file, which page. The differentiator, so it is shown, not hidden."""
    if not file:
        return ""
    bits = [f"<span class='d'>{html.escape(doc_label(file, doc_type))}</span>",
            f"page {html.escape(str(page))}"]
    if doc_type and doc_type in DOC_TYPES:
        bits.append(html.escape(DOC_SHORT.get(doc_type, doc_type)))
    if bid_id:
        bits.append(html.escape(str(bid_id)))
    if note:
        bits.append(html.escape(str(note)))
    return "<span class='cite'><span class='k'>source</span>" + " &middot; ".join(bits) + "</span>"


def cites(chips: list[str]) -> str:
    return "<div class='cites'>" + "".join(c for c in chips if c) + "</div>"


def theme_type() -> str:
    t = st.context.theme
    return (t.get("type") if t else None) or "light"


def theme_toggle() -> None:
    """Dark-mode switch for this visitor only: sets Streamlit's own stored theme in the visitor's browser and
    reloads, so every widget uses the configured light/dark palette (.streamlit/config.toml)."""
    current_dark = theme_type() == "dark"
    want_dark = st.toggle("Dark mode", value=current_dark, key="dark_mode", help="Switch between light and dark.")
    if want_dark != current_dark:
        choice = "Dark" if want_dark else "Light"
        st.html("<script>(function(){const k='stActiveTheme-'+window.location.pathname+'-v2';"
                f"window.localStorage.setItem(k, JSON.stringify('{choice}'));window.location.reload();}})();</script>",
                unsafe_allow_javascript=True)


@st.cache_resource(show_spinner="Building the search index (first visit after a restart only)...")
def warm_index() -> int:
    service.ensure_indexed()
    return len(service.engine().chunks)


def bid_ids() -> list[str]:
    return sorted(f.name for f in service.FOLDERS.iterdir() if f.is_dir())


def load_record(bid: str) -> dict | None:
    path = service.OUT / f"{bid}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def bid_label(bid: str) -> str:
    r = load_record(bid)
    if not r:
        return bid
    org = r["fields"].get("company_name", {}).get("value") or ""
    title = r["fields"].get("Title", {}).get("value") or ""
    return f"{bid} · {org} · {title}" if org else f"{bid} · {title}"


def bid_org(bid: str) -> str:
    r = load_record(bid)
    return (r or {}).get("fields", {}).get("company_name", {}).get("value") or ""


def status_of(f: dict) -> str:
    if f["value"] is None:
        return "Not in the documents"
    return "Verified" if f["validated"] else "Needs review"


def doc_mix(record: dict | None) -> str:
    """"1 portal page, 1 RFP, 2 addendums" - tells a visitor what a bid folder actually contains."""
    counts: dict[str, int] = {}
    for d in (record or {}).get("ingestion", []):
        counts[d.get("doc_type", "other")] = counts.get(d.get("doc_type", "other"), 0) + 1
    parts = []
    for t in DOC_SHORT:
        n = counts.get(t, 0)
        if n:
            parts.append(f"{n} {DOC_SHORT[t]}" + ("s" if n > 1 else ""))
    return ", ".join(parts)


def corpus_stats() -> tuple[int, int, int]:
    """Bids, documents and pages currently loaded - the concrete size of what was read."""
    ids = bid_ids()
    docs = pages = 0
    for b in ids:
        ing = (load_record(b) or {}).get("ingestion") or []
        if ing:
            docs += len(ing)
            pages += sum(int(d.get("pages") or 0) for d in ing)
        else:
            docs += sum(1 for f in (service.FOLDERS / b).iterdir() if f.is_file())
    return len(ids), docs, pages


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### :material/description: Bid Document Analyzer")
    st.caption("Reads public tender documents, finds answers with their sources, and extracts the key facts "
               "of every bid.")
    theme_toggle()
    st.divider()
    chunks = warm_index()
    st.markdown("**Status**")
    st.markdown(f":material/check_circle: Search ready · {chunks} passages indexed")
    provider = llm.provider()
    if DEMO and not signed_in():
        st.info("Public demo: AI writing is off until you sign in. Answers come from the verified facts and "
                "the documents themselves, with a citation on each.", icon=":material/info:")
    elif DEMO:
        use = quota.usage()
        st.markdown(f":material/bolt: AI calls today · {use['llm_calls']}/{use['llm_limit']}")
        st.markdown(f":material/upload_file: Uploads today · {use['uploads']}/{use['upload_limit']}")
        if quota.llm_calls_left() == 0:
            st.warning("The day's AI budget is used up. Answers fall back to the documents until "
                       "midnight UTC.", icon=":material/hourglass:")
    elif provider and not llm.breaker_reason():
        model = llm.GEMINI_MODEL if provider == "gemini" else llm.MODEL
        st.markdown(f":material/smart_toy: AI answers on · {model}")
    elif llm.breaker_reason():
        st.warning(f"AI paused: {llm.breaker_reason()}. Answers fall back to the documents.",
                   icon=":material/hourglass:")
    else:
        st.markdown(":material/do_not_disturb_on: AI answers off (no API key)")
    if DEMO:
        st.caption("Tracing: off in the public demo (Langfuse is used in the full version)")
    elif observability.enabled():
        st.markdown(":material/monitoring: Tracing on · Langfuse")
    else:
        st.caption("Tracing: local JSON only (no Langfuse keys)")
    st.divider()
    st.markdown("**How it works**")
    st.caption("1. Every document is split into short passages and indexed for keyword and meaning search.\n\n"
               "2. AI agents look up each of 20 facts, check every answer against its source, and apply "
               "addendum changes.\n\n"
               "3. Every answer shows the document and page it came from.")
    st.link_button("Source code on GitHub", REPO_URL, icon=":material/code:", width="stretch")

_booting.empty()  # ready: remove the start-up notice

# ------------------------------------------------------------------ header
st.html(UI_CSS)
st.title("Bid Document Analyzer")
st.markdown("##### Reads an entire public tender folder and turns it into a record you can check - "
            "every fact linked to the file and page it came from.")

n_bids, n_docs, n_pages = corpus_stats()
with st.container(border=True):
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown("**:material/folder_open: What a bid looks like**")
        st.markdown("A public tender arrives as a folder of files: the portal listing, the RFP itself, "
                    "addendums that quietly change it, spec sheets and affidavits to sign. Hundreds of pages "
                    "for a handful of facts that decide whether you bid at all.")
    with h2:
        st.markdown("**:material/fact_check: What this does with it**")
        st.markdown("Reads every page and fills in the same **20 facts for every bid** - deadline, how to "
                    "submit, bond, required forms, products and specs - then re-checks each value against the "
                    "passage it came from.")
    with h3:
        st.markdown("**:material/format_quote: Why you can act on it**")
        st.markdown("Every value carries **its file and page number**, so any fact can be verified in seconds. "
                    "When a fact is not in the documents it says so instead of guessing.")
    st.caption(f":material/inventory_2: Loaded right now: **{n_bids} real tenders** · {n_docs} documents · "
               f"{n_pages} pages · {chunks} searchable passages")

sign_in_box()

# The LLM flag is read at call time, so it can follow the session: anonymous visitors get cited
# extractive answers, signed-in ones get AI-written answers on the owner's quota. (Streamlit shares one
# process across sessions, so this is set per script run rather than once at import.)
if DEMO and not (signed_in() and quota.llm_calls_left() > 0):
    os.environ["BID_INTEL_LLM"] = "off"
elif DEMO:
    os.environ.pop("BID_INTEL_LLM", None)

if DEMO and not signed_in():
    st.info(f"**Public demo.** Answers come from the verified facts and the documents themselves, with a "
            f"citation on every one. Sign in on the left to upload your own bid and turn on AI-written "
            f"answers. Code on [GitHub]({REPO_URL}).", icon=":material/visibility:")
elif DEMO:
    st.success("**Signed in.** AI answers are on and you can upload a bid under *Add a bid*.",
               icon=":material/lock_open:")

st.markdown("**New here? Thirty seconds:** open **Key facts** below and pick a bid - that is the whole output "
            "on one screen. Then go to **Ask a question** and try *\"When is the submission deadline for Bid1 "
            "after all addendums?\"* The portal page gives one date; Addendum 2 moved it, and the answer "
            "follows the change and shows you the page that made it.")
st.caption("**Which tab do I want?** · **Key facts**: the finished record for one bid. · "
           "**Search documents**: find the exact wording on a page, in the document's own words. · "
           "**Ask a question**: get an answer written back to you, with its sources. · "
           "**How well it works**: how often it is right, measured.")

TAB_LABELS = [":material/fact_check: Key facts", ":material/search: Search documents",
              ":material/forum: Ask a question", ":material/upload_file: Add a bid",
              ":material/insights: How well it works"]
if DEMO and not signed_in():
    TAB_LABELS.remove(":material/upload_file: Add a bid")
tabs = dict(zip(TAB_LABELS, st.tabs(TAB_LABELS)))
tab_facts = tabs[":material/fact_check: Key facts"]
tab_search = tabs[":material/search: Search documents"]
tab_ask = tabs[":material/forum: Ask a question"]
tab_eval = tabs[":material/insights: How well it works"]
tab_add = tabs.get(":material/upload_file: Add a bid")

# ------------------------------------------------------------------ key facts
with tab_facts:
    ids = bid_ids()
    bid = st.selectbox("Choose a bid", ids, format_func=bid_label, key="extract_bid")
    if not DEMO:
        with st.expander("Re-run the AI agents on this bid"):
            st.caption("Runs the full workflow again and overwrites the saved results for this bid.")
            if st.button("Run extraction", icon=":material/play_arrow:"):
                with st.status(f"Extracting {bid}...", expanded=False) as status:
                    result, _ = service.extract(service.FOLDERS / bid)
                    status.update(label=f"Done: {result['validation']}", state="complete")
                if service.LAST_TRACE_URL:
                    st.link_button("Open the Langfuse trace", service.LAST_TRACE_URL, icon=":material/open_in_new:")
    record = load_record(bid) if bid else None
    if record is None:
        st.info("No results for this bid yet. Run the extraction first.", icon=":material/info:")
    else:
        fields = record["fields"]
        v = record["validation"]
        changes = record.get("addendum_changes", [])

        # who issued it, so the facts below need no introduction
        st.subheader(clean(fields.get("Title", {}).get("value")) or bid)
        org = fields.get("company_name", {}).get("value") or "Unknown issuer"
        number = fields.get("Bid Number", {}).get("value") or "—"
        contact = clean(fields.get("contact_info", {}).get("value")) or "not stated"
        mix = doc_mix(record)
        pages = sum(int(d.get("pages") or 0) for d in record.get("ingestion", []))
        st.markdown(f"**{org}** · bid number **{number}** · contact: {contact}")
        st.caption(f":material/folder_open: Read from {mix or 'the uploaded files'}"
                   f"{f' - {pages} pages in total' if pages else ''}")

        st.markdown("**The four facts a bid team checks first**")
        cards = st.columns(len(HEADLINE))
        for col, name in zip(cards, HEADLINE):
            f = fields.get(name, {})
            with col.container(border=True, height="stretch"):
                st.caption(LABELS[name])
                val = clean(f.get("value"))
                if val:
                    st.markdown(f"**{val[:180] + ('...' if len(val) > 180 else '')}**")
                else:
                    st.markdown("_Not stated in the documents_")
                    st.caption("The agents searched for it and found nothing, so nothing was invented.")
                if f.get("sources"):
                    s0 = f["sources"][0]
                    extra = len(f["sources"]) - 1
                    st.html(cite(s0["file"], s0["page"], s0["doc_type"],
                                 note=f"+{extra} more" if extra > 0 else None))
                if name == "Due Date" and str(f.get("notes", "")).lower().find("addendum") >= 0:
                    st.badge("Changed by an addendum", icon=":material/edit_note:", color="orange")

        summary = fields.get("Bid Summary", {})
        if summary.get("value"):
            with st.container(border=True):
                st.markdown("**The bid in a paragraph**")
                st.markdown(summary["value"])
                written_by_ai = str(summary.get("notes", "")).startswith("generated by")
                st.caption("Written by AI (Gemini) from the verified facts - it can only use facts that were "
                           "already checked against a source" if written_by_ai
                           else "Assembled from the verified facts")

        st.markdown("**How much of this was checked**")
        b1, b2, b3, b4 = st.columns([1, 1, 1, 1])
        with b1:
            st.badge(f"{v['passed']} facts verified", icon=":material/check_circle:", color="green")
        with b2:
            st.badge(f"{v['not_found']} not in the documents", icon=":material/help:", color="gray")
        with b3:
            if v["failed"]:
                st.badge(f"{v['failed']} need review", icon=":material/warning:", color="orange")
        with b4:
            st.badge(f"{len(changes)} addendum changes", icon=":material/edit_note:", color="blue")
        st.caption("**Verified** means the extracted value was found again in the passage cited beside it. "
                   "**Not in the documents** means the agents looked and found nothing - a blank is a result, "
                   "not a failure. **Needs review** means the value and its passage disagree, so a human "
                   "should look.")

        st.subheader("Every extracted fact")
        st.caption("The same 20 fields are extracted for every bid, so two tenders can be compared side by "
                   "side. Nineteen are below; the twentieth is the summary paragraph above. Every row names "
                   "the file and page its value came from.")
        for group, why, names in GROUPS:
            rows = []
            for name in names:
                f = fields.get(name)
                if not f:
                    continue
                s0 = f["sources"][0] if f["sources"] else None
                rows.append({"Fact": LABELS.get(name, name), "Value": clean(f["value"]) or "—",
                             "Status": status_of(f), "Confidence": round(100 * f["confidence"]),
                             "Found in": f"{doc_label(s0['file'], s0['doc_type'])} · p.{s0['page']}" if s0 else "—"})
            st.markdown(f"**{group}** · :gray[{why}]")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "Fact": st.column_config.TextColumn(width="small"),
                "Value": st.column_config.TextColumn(width="large",
                                                     help="What the agents extracted, exactly as the documents "
                                                          "put it."),
                "Status": st.column_config.TextColumn(width="small",
                                                      help="Verified: found again in the cited passage. "
                                                           "Needs review: the value and its passage disagree. "
                                                           "Not in the documents: nothing was found, and "
                                                           "nothing was guessed."),
                "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%",
                                                              width="small",
                                                              help="How strong the evidence was: a labelled "
                                                                   "field on the portal page or a top-ranked "
                                                                   "exact match scores high; a value found "
                                                                   "further down the results scores lower."),
                "Found in": st.column_config.TextColumn(width="medium",
                                                        help="The file and page. Open 'See the evidence' below "
                                                             "to read the passage itself."),
            })

        st.subheader("See the evidence behind any fact")
        st.caption("This is the part that matters: pick a fact and read the exact sentence it was taken from, "
                   "with your value highlighted in it. Nothing here comes from the model's memory.")
        names = [n for _, _, group_names in GROUPS for n in group_names if n in fields]
        field = st.selectbox("Fact", names, format_func=lambda n: LABELS.get(n, n), key="evidence_field")
        f = fields[field]
        st.markdown(f"**{LABELS.get(field, field)}:** {clean(f['value']) or '_Not stated in the documents_'}")
        st.caption(f"{status_of(f)} · confidence {round(100 * f['confidence'])}% · {f['notes']}")
        if not f["sources"]:
            st.info("No passage to show: the agents searched the whole folder for this one and found nothing, "
                    "so the field was left empty rather than filled with a plausible guess.",
                    icon=":material/search_off:")
        for s in f["sources"]:
            with st.container(border=True):
                st.html(cite(s["file"], s["page"], s["doc_type"]))
                st.html(f"<div class='passage quote'>"
                        f"{highlight(s['evidence'], (f['value'] or '').split(';')[:1])}</div>")

        if changes:
            with st.expander(f"What the addendums changed ({len(changes)}) - and why the deadline above may "
                             f"differ from the portal page"):
                st.caption("Addendums are issued after the RFP and silently override it. Each line below was "
                           "found in an addendum and applied to the facts above.")
                st.dataframe(pd.DataFrame([{"Addendum": c["addendum"], "Page": c["page"], "Change": c["change"]}
                                           for c in changes]), hide_index=True, width="stretch")
        st.download_button("Download all facts (JSON)", json.dumps(record, indent=2, ensure_ascii=False),
                           file_name=f"{bid}.json", mime="application/json", icon=":material/download:",
                           help="The whole record, citations included - the same shape the REST API returns.")

# ------------------------------------------------------------------ search
SEARCH_EXAMPLES = ["bid bond", "delivery within days of award", "required affidavits", "Latitude 5550",
                   "pre-proposal meeting", "invoice payment"]


def _use_search_example() -> None:
    if st.session_state.get("search_example"):
        st.session_state.search_q = st.session_state.search_example


with tab_search:
    st.markdown("**Search finds the passages themselves**, in the document's own words, so you can read the "
                "original wording and quote it. If you would rather have the answer written back to you, "
                "use *Ask a question*.")
    st.caption("Type a few words - not a full question. Each result shows the passage, the document and the "
               "page, best match first.")
    st.pills("Try an example", SEARCH_EXAMPLES, key="search_example", on_change=_use_search_example)
    q = st.text_input("Search the bid documents", key="search_q", placeholder="e.g. bid bond")
    c1, c2 = st.columns([1, 2])
    s_bid = c1.selectbox("Bid", ["All bids", *bid_ids()],
                         format_func=lambda b: b if b == "All bids" else bid_label(b), key="search_bid")
    s_types = c2.multiselect("Document types (optional)", list(DOC_TYPES), format_func=DOC_TYPES.get,
                             key="search_types")
    with st.expander("Advanced search settings"):
        s_mode = st.segmented_control("Search method", list(SEARCH_METHODS), format_func=SEARCH_METHODS.get,
                                      default="hybrid", required=True, key="search_mode",
                                      help="Smart search combines exact keywords with meaning, and ranks the "
                                           "right page first most often (see How well it works).")
        s_k = st.slider("Number of results", 1, 10, 5, key="search_k")
        s_rerank = st.toggle("Re-rank with a second model", key="search_rerank",
                             help="Slower, and on our test set it ranked the right page first less often.")
    if q:
        hits = service.search(q, None if s_bid == "All bids" else s_bid, int(s_k), s_types or None,
                              s_mode or "hybrid", s_rerank)
        if not hits:
            st.warning("No matching passages. Try fewer or different words.", icon=":material/search_off:")
        else:
            st.caption(f"{len(hits)} passages, best match first")
            terms = re.findall(r"[A-Za-z0-9.\-]+", q)
            for h in hits:
                with st.container(border=True):
                    head, tags = st.columns([3, 2], vertical_alignment="center")
                    head.markdown(f"**{h['rank']}. {doc_label(h['file'], h['doc_type'])}** · page {h['page']}")
                    with tags:
                        t1, t2 = st.columns(2)
                        t1.badge(h["bid_id"], icon=":material/folder:", color="gray")
                        t2.badge(DOC_TYPES.get(h["doc_type"], h["doc_type"]), color="blue")
                    st.html(f"<div class='passage quote'>{highlight(h['text'][:900], terms)}</div>")
                    st.caption("Best match for your words" if h["rank"] == 1 else "Also relevant",
                               help=f"Raw ranking score: {h['score']} (only meaningful for comparing results "
                                    "of the same search).")

# ------------------------------------------------------------------ ask
ASK_EXAMPLES = ["When is the submission deadline for Bid1 after all addendums?",
                "Which affidavits are required for the Dell laptop bid?",
                "What is the delivery requirement for Bid2?",
                "Who is the procurement contact for Bid1?",
                "Is a bid bond required for Bid1 or Bid2?"]
ANSWER_SOURCE = {"llm": ":material/smart_toy: Written by the AI, using only the cited passages",
                 "record": ":material/fact_check: Taken from the verified key facts",
                 "extractive": ":material/format_quote: Quoted straight from the documents, no AI writing",
                 "not_found": ":material/search_off: Nothing relevant was found in the documents"}


def _use_ask_example() -> None:
    if st.session_state.get("ask_example"):
        st.session_state.pending_question = st.session_state.ask_example
        st.session_state.ask_example = None


def render_answer(r: dict) -> None:
    kind = r.get("answer_type", "extractive")
    if kind == "record" and r.get("facts"):
        for f in r["facts"]:
            st.markdown(f"**{f['bid_id']} · {LABELS.get(f['field'], f['field'])}**")
            st.markdown(clean(f["value"]) if f["value"] else "_Not stated in the documents._")
            if f["file"]:
                st.html(cite(f["file"], f["page"], note=f["note"] or None))
        if r.get("supporting"):
            with st.expander("Supporting sentences from the documents"):
                st.markdown(r["supporting"])
    elif kind == "not_found":
        st.markdown("I couldn't find this in the documents.")
    else:
        st.markdown(r["answer"])
    st.caption(ANSWER_SOURCE.get(kind, ""))
    if r.get("citations"):
        # Shown, not tucked into an expander: the sources are the point of the answer.
        st.html(cites([cite(c["file"], c["page"], bid_id=c["bid_id"]) for c in r["citations"][:6]]))
        if len(r["citations"]) > 6:
            with st.expander(f"All sources ({len(r['citations'])})"):
                for c in r["citations"]:
                    st.markdown(f"**[{c['n']}]** {doc_label(c['file'])} · page {c['page']} · `{c['bid_id']}`")
    if r.get("trace_url"):
        st.markdown(f"[See how this answer was produced (Langfuse trace)]({r['trace_url']})")


with tab_ask:
    st.markdown("**Ask gets you an answer in words**, assembled only from these documents and shown with the "
                "file and page behind it. If you would rather read the original passages yourself, use "
                "*Search documents*.")
    st.caption("Ask in plain English. Mention a bid (\"Bid2\", \"the Dell laptop bid\") to focus on one, or "
               "\"both bids\" to compare them. Every answer says where it came from: the verified facts, the "
               "documents themselves, or AI writing over the cited passages.")
    st.pills("Try a question", ASK_EXAMPLES, key="ask_example", on_change=_use_ask_example)
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg["result"])
    prompt = st.chat_input("Ask about the bids...") or st.session_state.pop("pending_question", None)
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.spinner("Searching the documents..."):
            result = service.ask(prompt)
        st.session_state.chat.append({"role": "assistant", "result": result})
        st.rerun()
    if st.session_state.chat and st.button("Clear the conversation", icon=":material/delete:"):
        st.session_state.chat = []
        st.rerun()

# ------------------------------------------------------------------ add a bid (not in the public demo)
if tab_add is not None:
    with tab_add:
        st.markdown("Upload the files of **one** bid (portal page, RFP, addendums, spec sheets, affidavits). "
                    "They are saved as a new bid, indexed, and read by the AI agents. No code changes needed.")
        st.caption("Indexing and extraction run while you wait - about a minute for a typical folder. When it "
                   "finishes, the new bid appears in the *Key facts* list alongside the bundled ones.")
        if DEMO:
            left = quota.uploads_left()
            st.warning(
                f"**{left} of {quota.upload_limit()} uploads left today.** Up to **{MAX_FILES} files**, "
                f"**{MAX_FILE_MB}MB** each. Anything you upload here is visible to other visitors and is "
                "wiped when the app restarts, so do not upload anything confidential.",
                icon=":material/warning:")
        new_id = st.text_input("Name for this bid", placeholder="e.g. Bid3")
        files = st.file_uploader("Bid documents (PDF or HTML)", type=["pdf", "html", "htm"],
                                 accept_multiple_files=True)

        too_many = files is not None and len(files) > MAX_FILES
        oversized = [f.name for f in (files or []) if f.size > MAX_FILE_MB * 1024 * 1024]
        if too_many:
            st.error(f"That is {len(files)} files; the limit is {MAX_FILES}.")
        if oversized:
            st.error(f"Over {MAX_FILE_MB}MB: {', '.join(oversized[:4])}")

        blocked = too_many or bool(oversized)
        if st.button("Index and extract", icon=":material/rocket_launch:",
                     disabled=blocked or not (new_id and files)):
            # The tab is hidden without a sign-in, but check again here: hiding a control is not a
            # permission check, and this one spends money.
            if DEMO and not signed_in():
                st.error("Sign in on the left to upload.")
                st.stop()
            if DEMO and quota.uploads_left() <= 0:
                st.error(f"The demo accepts {quota.upload_limit()} upload per day and today's is used. "
                         "The counter resets at midnight UTC. Run it locally from the repo for more.")
                st.stop()
            if DEMO:
                # Count before the work starts: a failed run still costs model calls.
                quota.record_upload()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", new_id):
                st.error("Use letters, digits, '-' or '_' only (max 40 characters).")
            elif (service.FOLDERS / new_id).exists():
                st.error(f"A bid named {new_id} already exists.")
            else:
                folder = service.FOLDERS / new_id
                folder.mkdir(parents=True)
                for f in files:
                    (folder / Path(f.name).name).write_bytes(f.getvalue())  # basename only: no path traversal
                with st.status(f"Processing {new_id}...", expanded=True) as status:
                    st.write(service.index_folder(folder)["status"])
                    result, _ = service.extract(folder)
                    status.update(label=f"{new_id}: {result['validation']}", state="complete")
                st.success(f"Done. Open **Key facts** and choose {new_id}.")

# ------------------------------------------------------------------ how well it works
with tab_eval:
    st.markdown("Anything that reads documents for you is only useful if you can tell when it is wrong. "
                "So both halves of the system - finding the right page, and reading the right value off it - "
                "are measured against answers written out by hand from these documents.")
    st.caption("Both tests run from the command line and write the files this page reads, so the numbers "
               "below are the last real run, not a claim.")

    st.subheader("1. Does the search find the right page?")
    rpath = ROOT / "eval" / "retrieval_results.json"
    if rpath.exists():
        rows = json.loads(rpath.read_text(encoding="utf-8"))["configs"]
        n_q = rows[0]["questions"] if rows else 0
        st.markdown(f"**The test.** {n_q} questions about these bids, each one marked by hand with the single "
                    f"page that answers it. Every question is run through the search, and we look at where "
                    f"that page lands in the results. A fact can only be extracted from a page the search "
                    f"found, so this number sets the ceiling for everything else.")
        best_row = max(rows, key=lambda r: r["Recall@1"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Right page ranked **first**", f"{best_row['Recall@1']:.0%}",
                  f"{round(best_row['Recall@1'] * n_q)} of {n_q} questions", delta_color="off",
                  help="The very first result was the correct page - no scrolling, no second guess.")
        m2.metric("Right page in the **top 3**", f"{best_row['Recall@3']:.0%}",
                  f"{round(best_row['Recall@3'] * n_q)} of {n_q} questions", delta_color="off",
                  help="The correct page was somewhere in the first three results.")
        m3.metric("Time per search", f"{best_row['ms_per_query']:.0f} ms", "on a plain CPU, no GPU",
                  delta_color="off", help="Measured over the same 20 questions.")
        st.caption(f"Using the default search method: **{METHOD_NAMES.get(best_row['config'], best_row['config'])}**.")

        st.markdown("**Every method we tried, and how often it put the right page first**")
        import altair as alt
        dark = theme_type() == "dark"
        hi, lo = ("#3987e5", "#184f95") if dark else ("#2a78d6", "#86b6ef")  # validated: same hue, both themes
        ink, muted, grid = ("#f0efec", "#898781", "#2c2c2a") if dark else ("#0b0b0b", "#898781", "#e1e0d9")
        df = pd.DataFrame([{"Method": METHOD_NAMES.get(r["config"], r["config"]),
                            "Top-1": round(100 * r["Recall@1"]), "Top-3": round(100 * r["Recall@3"]),
                            "MRR": r["MRR"]} for r in rows])
        df["best"] = df["Top-1"] == df["Top-1"].max()
        df["label"] = df["Top-1"].astype(str) + "%"
        base = alt.Chart(df).encode(
            y=alt.Y("Method:N", sort="-x", title=None),
            x=alt.X("Top-1:Q", title="Correct page ranked first (%)", scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("Method:N"), alt.Tooltip("Top-1:Q", title="Ranked first (%)"),
                     alt.Tooltip("Top-3:Q", title="In top 3 (%)"), alt.Tooltip("MRR:Q", format=".3f")])
        bars = base.mark_bar(cornerRadiusEnd=4, size=20).encode(
            color=alt.condition(alt.datum.best, alt.value(hi), alt.value(lo)))
        labels = base.mark_text(align="left", dx=6, color=ink).encode(text="label:N")
        chart = (bars + labels).properties(height=230).configure_axis(
            labelColor=muted, titleColor=muted, gridColor=grid, domainColor=grid, tickColor=grid,
        ).configure_view(strokeWidth=0)
        st.altair_chart(chart, width="stretch", theme=None)
        best = df.loc[df["Top-1"].idxmax(), "Method"]
        st.caption(f"**{best}** is the default because it ranks the right page first most often. The extra "
                   "re-ranker finds every right page within the top 5 but ranks it first less often, so it is "
                   "off by default - you can switch it on under *Advanced search settings*.")
        with st.expander("What these numbers are called, in plain words"):
            st.markdown(
                "- **Ranked first** (*Recall@1* in the table below) - the share of questions where the "
                "correct page was the very first result. The number that matters most here, because the "
                "extraction agents read the top result.\n"
                "- **In the top 3 / top 5** (*Recall@3*, *Recall@5*) - the share where the correct page was "
                "anywhere in the first three or five results. A person scanning results would still find it.\n"
                "- **MRR** (*mean reciprocal rank*) - one number for the whole list. Each question scores "
                "1 if the right page was first, 1/2 if second, 1/3 if third, and the scores are averaged. "
                "1.0 would mean the right page is always first; 0.88 means it is usually first and almost "
                "never far down.\n"
                "- **Twenty questions is a small test set.** It is enough to choose between search methods, "
                "not enough to quote a precision to three decimal places.")
        with st.expander("Full results table"):
            st.dataframe(pd.DataFrame(rows).rename(columns={"config": "Configuration"}), hide_index=True,
                         width="stretch")
            st.caption("Recall@k: share of questions with the right page in the top k. MRR: average of 1/rank of "
                       "the first right page. `python -m bid_intel eval-retrieval`")

    st.subheader("2. Are the extracted facts correct?")
    epath = ROOT / "eval" / "extraction_results.json"
    if epath.exists():
        res = json.loads(epath.read_text(encoding="utf-8"))
        st.markdown("**The test.** Every one of the 20 fields was written out by hand from the documents "
                    "first, then compared with what the system produced. Fields that are genuinely ambiguous "
                    "in the documents - where two readers would disagree - are left out of the score rather "
                    "than counted as wins.")
        for mode, per in res.items():
            total_c = sum(r["correct"] for r in per.values())
            total_n = sum(r["scored"] for r in per.values())
            st.markdown(f"**{EVAL_MODES.get(mode, mode)}** - {total_c} of {total_n} scored facts matched the "
                        f"hand-written answer.")
            cols = st.columns(len(per) + 1)
            cols[0].metric("All bids", f"{total_c / total_n:.0%}", f"{total_c} of {total_n} facts",
                           delta_color="off")
            for col, (b, r) in zip(cols[1:], per.items()):
                col.metric(b, f"{r['accuracy']:.0%}", f"{r['correct']} of {r['scored']} facts",
                           delta_color="off", help=bid_org(b) or None)
        st.caption("**Read this with the caveat:** the rule-based extractors were written while reading these "
                   "two bids, so this score is optimistic - it says the pipeline works end to end, not that it "
                   "will score 97% on a tender nobody has seen. The AI extraction layer is the part that "
                   "generalises, and the citation on every value is what lets you check a bid it has never "
                   "met. `python -m bid_intel eval-extraction`")
