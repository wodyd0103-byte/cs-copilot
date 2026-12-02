"""CS Copilot 웹 데모 (Streamlit).

실행: streamlit run app.py
"""
import pandas as pd
import streamlit as st

from cs_copilot import llm, rules, tickets
from cs_copilot.config import CATEGORIES, GAME_NAME
from cs_copilot.pipeline import CSCopilot
from cs_copilot.voc import detect_spikes, weekly_counts

st.set_page_config(page_title="CS Copilot", page_icon="🎧", layout="wide")

BRANDS = tickets.load_brands()
FORMS = tickets.load_forms()
URGENCY_ICON = {"높음": "🔴", "보통": "🟡", "낮음": "🟢"}
TABLE_LABELS = {"ticket_id": "티켓 번호", "date": "접수일", "brand_name": "브랜드", "form_name": "양식",
                "text": "문의 내용", "예측_유형": "AI 분류", "불만도": "불만도", "tags": "태그"}


@st.cache_resource
def load_copilot() -> CSCopilot:
    return CSCopilot()


@st.cache_data
def load_sample_tickets() -> list[dict]:
    return tickets.load_tickets()


copilot = load_copilot()
SAMPLE = load_sample_tickets()
SAMPLE_BY_ID = {t["ticket_id"]: t for t in SAMPLE}


@st.cache_data
def classify(texts: tuple[str, ...]) -> pd.DataFrame:
    return copilot.classifier.predict_many(list(texts))


def sample_ticket_ids() -> list[int]:
    """유형 × 브랜드마다 하나씩 고른 시연용 티켓. 맞는 양식으로 접수됐고 양식 입력값이 있는 티켓을 우선한다."""
    def preference(t: dict) -> tuple[bool, bool]:
        return t["label"]["category"] in FORMS[t["form"]]["categories"], bool(t["fields"])

    picked = []
    for category in CATEGORIES:
        for brand_id in BRANDS:
            candidates = [t for t in SAMPLE if t["label"]["category"] == category and t["brand"] == brand_id]
            if candidates:
                picked.append(max(candidates, key=preference)["ticket_id"])
    return picked


def fmt(value) -> str:
    if value is None:
        return "확인 불가"
    if isinstance(value, bool):
        return "있음" if value else "없음"
    return str(value)


def render_ticket(t: dict) -> None:
    brand = BRANDS.get(t["brand"], {"name": t["brand"]})
    form = FORMS.get(t["form"], {"name": t["form"], "fields": []})
    meta = t["metadata"]
    st.markdown(f"#### 🎫 #{t['ticket_id']} · {brand['name']} · {form['name']}")
    st.caption(f"접수 채널: {meta['channel']} · 접수 시각: {meta['created_at'][:16].replace('T', ' ')}")
    c1, c2, c3 = st.columns([1, 1.3, 1])
    with c1:
        st.markdown("**양식 입력값** (고객 입력)")
        labels = {f["key"]: f["label"] for f in form.get("fields", [])}
        if t["fields"]:
            st.dataframe(pd.DataFrame({"항목": [labels.get(k, k) for k in t["fields"]],
                                       "값": [fmt(v) for v in t["fields"].values()]}), hide_index=True)
        else:
            st.caption("입력 항목이 없는 양식입니다.")
    with c2:
        st.markdown("**메타데이터** (시스템 자동 수집)")
        st.dataframe(pd.DataFrame({"항목": [tickets.METADATA_LABELS.get(k, k) for k in meta],
                                   "값": [fmt(v) for v in meta.values()]}), hide_index=True)
    with c3:
        st.markdown("**시스템 태그** (접수 시 자동)")
        st.markdown(" ".join(f"`{tag}`" for tag in t["tags"]))


def normalize_uploaded(df: pd.DataFrame) -> pd.DataFrame | None:
    """업로드한 CSV를 샘플 데이터와 같은 모양으로 맞춘다. brand·form·tags 열은 없어도 된다."""
    if "text" not in df.columns:
        st.error("CSV에 'text' 열이 필요합니다.")
        return None
    df = df.copy()
    df["text"] = df["text"].astype(str)
    if "ticket_id" not in df.columns:
        df["ticket_id"] = range(1, len(df) + 1)
    for col, registry in (("brand", BRANDS), ("form", FORMS)):
        df[col] = df[col].fillna("(없음)").astype(str) if col in df.columns else "(없음)"
        df[f"{col}_name"] = df[col].map(lambda v, reg=registry: reg.get(v, {}).get("name", v))
    if "tags" in df.columns:
        df["tags"] = df["tags"].fillna("").map(lambda s: [x.strip() for x in str(s).split(";") if x.strip()])
    else:
        df["tags"] = [[] for _ in range(len(df))]
    return df


st.title("🎧 CS Copilot")
st.caption(f"게임 고객문의 AI 상담 보조 시스템 · 가상 게임 '{GAME_NAME}' 데이터로 시연")

with st.sidebar:
    st.header("설정")
    llm_ready = llm.has_credentials()
    use_llm = st.toggle("LLM 모드 (Claude)", value=llm_ready, disabled=not llm_ready)
    if not llm_ready:
        st.info("ANTHROPIC_API_KEY가 없어서 오프라인 모드(TF-IDF 분류 + 템플릿 답변)로 동작합니다.")
    st.divider()
    st.markdown(
        "**동작 방식**\n"
        "1. 문의 유형·긴급도 분류\n"
        "2. 브랜드별 상담 가이드(FAQ) 검색\n"
        "3. 근거 기반 답변 초안 생성\n"
        "4. AI 태그와 상담사 검토 필요 여부 표시"
    )

tab_assist, tab_voc = st.tabs(["💬 상담 보조", "📊 VOC 대시보드"])

with tab_assist:
    mode = st.radio("문의 불러오기", ["샘플 티켓", "새 문의 작성"], horizontal=True)
    ticket = None
    if mode == "샘플 티켓":
        tid = st.selectbox(
            "샘플 티켓", sample_ticket_ids(),
            format_func=lambda i: (f"#{i} · {BRANDS[SAMPLE_BY_ID[i]['brand']]['name']} · "
                                   f"{FORMS[SAMPLE_BY_ID[i]['form']]['name']} · {SAMPLE_BY_ID[i]['description'][:28]}…"))
        ticket = SAMPLE_BY_ID[tid]
        st.info(ticket["description"])
    else:
        c1, c2, c3 = st.columns(3)
        brand_id = c1.selectbox("브랜드", list(BRANDS), format_func=lambda b: BRANDS[b]["name"])
        channel = c2.selectbox("접수 채널", list(BRANDS[brand_id]["channels"]))
        os_name = c3.selectbox("OS", list(BRANDS[brand_id]["os"]))
        if channel == "이메일":
            form_id = "general"
            st.caption("이메일 문의는 양식 없이 '일반 문의'로 접수됩니다.")
        else:
            form_id = st.selectbox("문의 양식", list(FORMS), format_func=lambda f: FORMS[f]["name"])
        fields = {}
        form_fields = FORMS[form_id]["fields"]
        for col, field in zip(st.columns(max(1, len(form_fields))), form_fields):
            if field["type"] == "choice":
                fields[field["key"]] = col.selectbox(field["label"], [o["value"] for o in field["options"]])
            else:
                value = col.text_input(f"{field['label']} (선택)")
                if value.strip():
                    fields[field["key"]] = value.strip()
        text = st.text_area("문의 내용", height=120)
        if text.strip():
            ticket = tickets.new_ticket(text, brand_id, form_id, channel, os_name, fields,
                                        ticket_id=max(SAMPLE_BY_ID) + 1)

    if ticket:
        render_ticket(ticket)

    if st.button("분석하기", type="primary", disabled=ticket is None):
        with st.spinner("분석 중..."):
            r = copilot.analyze(ticket["description"], use_llm=use_llm, brand=BRANDS.get(ticket["brand"]))

        for w in r.warnings:
            st.warning(w)

        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("문의 유형", r.category, f"신뢰도 {r.category_confidence:.0%}" if r.mode == "offline" else "LLM 판단")
        c2.metric("긴급도", f"{URGENCY_ICON[r.urgency]} {r.urgency}", "규칙 보정" if r.urgency_source == "rule" else None)
        c3.metric("고객 불만도", f"{r.frustration}/100", r.frustration_level, delta_color="off")
        c4.metric("상담사 검토", "필요" if r.needs_human else "자동 응대 가능")

        ai = tickets.ai_tags(r.category, r.urgency, r.needs_human, r.frustration_level, FORMS.get(ticket["form"], {}))
        st.markdown("**AI가 붙이는 태그** " + " ".join(f"`{tag}`" for tag in ai))
        if "ai_form_mismatch" in ai:
            st.warning(f"고객이 고른 양식({FORMS[ticket['form']]['name']})과 AI가 판단한 유형({r.category})이 다릅니다. "
                       "담당 팀 재배정이 필요할 수 있습니다.")

        if r.summary:
            st.markdown(f"**요약:** {r.summary}")
        if r.reason:
            st.caption(f"판단 근거: {r.reason}")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("✍️ 답변 초안")
            st.text_area("상담사가 검토·수정 후 발송", value=r.answer_draft, height=320, key="draft")
            st.caption(f"생성 모드: {'Claude LLM' if r.mode == 'llm' else '오프라인 템플릿'}")
        with right:
            st.subheader("📚 참고한 상담 가이드")
            for f in r.faqs:
                with st.expander(f"[{f.id}] {f.title} · 유사도 {f.score:.2f}"):
                    st.caption(f.category)
                    st.write(f.content)

with tab_voc:
    st.write("문의를 일괄 분류해서 브랜드·양식·태그별로 나눠 보고, 급증과 우선 처리 대상을 찾습니다.")
    uploaded = st.file_uploader("CSV 업로드 (text 열 필수, date·brand·form·tags 열 선택). 없으면 샘플 데이터 사용",
                                type="csv")
    if uploaded:
        df = normalize_uploaded(pd.read_csv(uploaded))
        if df is None:
            st.stop()
    else:
        df = tickets.to_frame(SAMPLE)
        st.caption("샘플 데이터는 모델 학습에 쓴 데이터라서 분류 결과가 실제 성능보다 좋게 보입니다. "
                   "실제 성능은 reports/eval_results.md를 참고하세요.")

    df = df.reset_index(drop=True)
    preds = classify(tuple(df["text"]))
    df["예측_유형"] = preds["category"].to_numpy()
    df["예측_긴급도"] = preds["urgency"].to_numpy()
    df["불만도"] = df["text"].map(rules.frustration_score)

    f1, f2, f3 = st.columns(3)
    sel_brands = f1.multiselect("브랜드", sorted(df["brand_name"].unique()))
    sel_forms = f2.multiselect("양식", sorted(df["form_name"].unique()))
    sel_tags = f3.multiselect("태그 (하나라도 포함)", sorted({tag for ts in df["tags"] for tag in ts}))
    view = df
    if sel_brands:
        view = view[view["brand_name"].isin(sel_brands)]
    if sel_forms:
        view = view[view["form_name"].isin(sel_forms)]
    if sel_tags:
        view = view[view["tags"].map(lambda ts: any(tag in ts for tag in sel_tags))]
    if view.empty:
        st.warning("조건에 맞는 문의가 없습니다.")
        st.stop()

    # 전용 양식으로 들어온 문의 중 AI 판단 유형이 양식과 다른 비율 (일반 문의 양식은 제외)
    specific = view[view["form"].map(lambda f: bool(FORMS.get(f, {}).get("categories")))]
    mismatch = (specific.apply(lambda r: r["예측_유형"] not in FORMS[r["form"]]["categories"], axis=1).mean()
                if len(specific) else None)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("문의", f"{len(view)}건")
    m2.metric("긴급 문의", f"{(view['예측_긴급도'] == '높음').sum()}건")
    m3.metric("평균 불만도", f"{view['불만도'].mean():.0f}/100")
    m4.metric("양식 불일치 의심", "-" if mismatch is None else f"{mismatch:.0%}",
              help="고객이 고른 전용 양식과 AI가 판단한 유형이 다른 비율입니다. 담당 팀 재배정이 필요할 수 있는 문의입니다.")

    if "date" in view.columns:
        spikes = detect_spikes(view, cat_col="예측_유형")
        if spikes:
            st.subheader("🚨 문의 급증 감지")
            for s in spikes:
                st.error(f"**{s['week'].month}월 {s['week'].day}일 주** · {s['category']} 문의 {s['count']}건 "
                         f"(평소 주간 {s['baseline']:.0f}건의 {s['ratio']:.1f}배)")
        else:
            st.success("평소보다 문의가 크게 늘어난 유형이 없습니다.")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("유형별 문의 수 (AI 분류)")
        st.bar_chart(view["예측_유형"].value_counts(), horizontal=True)
    with g2:
        st.subheader("유형 × 긴급도")
        st.dataframe(pd.crosstab(view["예측_유형"], view["예측_긴급도"]), use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        st.subheader("브랜드별 문의 수")
        st.bar_chart(view["brand_name"].value_counts(), horizontal=True)
    with g4:
        st.subheader("양식별 문의 수")
        st.bar_chart(view["form_name"].value_counts(), horizontal=True)

    if "date" in view.columns:
        st.subheader("주간 문의 추이")
        st.line_chart(weekly_counts(view, cat_col="예측_유형"))

    tag_counts = pd.Series([tag for ts in view["tags"] for tag in ts]).value_counts()
    if len(tag_counts):
        st.subheader("자주 붙은 태그 Top 10")
        st.bar_chart(tag_counts.head(10), horizontal=True)

    st.subheader("🔴 우선 처리 대상")
    urgent = view[view["예측_긴급도"] == "높음"].sort_values("불만도", ascending=False)
    cols = [c for c in TABLE_LABELS if c in urgent.columns]
    st.dataframe(urgent[cols].rename(columns=TABLE_LABELS), use_container_width=True, hide_index=True)
