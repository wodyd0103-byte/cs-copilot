"""CS Copilot 웹 데모 (Streamlit).

실행: streamlit run app.py
"""
import pandas as pd
import streamlit as st

from cs_copilot import llm, rules
from cs_copilot.config import GAME_NAME, TRAIN_PATH
from cs_copilot.pipeline import CSCopilot
from cs_copilot.voc import detect_spikes, weekly_counts

st.set_page_config(page_title="CS Copilot", page_icon="🎧", layout="wide")


@st.cache_resource
def load_copilot() -> CSCopilot:
    return CSCopilot()


copilot = load_copilot()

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
        "2. 상담 가이드(FAQ) 검색\n"
        "3. 근거 기반 답변 초안 생성\n"
        "4. 상담사 검토 필요 여부 표시"
    )

tab_assist, tab_voc = st.tabs(["💬 상담 보조", "📊 VOC 대시보드"])

URGENCY_ICON = {"높음": "🔴", "보통": "🟡", "낮음": "🟢"}

with tab_assist:
    examples = [
        "누가 제 계정으로 접속해서 스킨을 다 환불해버렸어요 해킹당한 것 같아요",
        "결제는 됐는데 젬이 안 들어왔어요 벌써 한 시간째예요 빨리 확인해주세요",
        "패치 이후로 계속 튕깁니다 오류 코드 0x0042 떠요",
        "인터넷이 끊겨서 나간 건데 탈주 패널티 받았어요 억울합니다",
    ]
    example = st.selectbox("예시 문의 선택 (또는 직접 입력)", ["직접 입력"] + examples)
    ticket = st.text_area("고객 문의 내용", value="" if example == "직접 입력" else example, height=120)

    if st.button("분석하기", type="primary", disabled=not ticket.strip()):
        with st.spinner("분석 중..."):
            r = copilot.analyze(ticket, use_llm=use_llm)

        for w in r.warnings:
            st.warning(w)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("문의 유형", r.category, f"신뢰도 {r.category_confidence:.0%}" if r.mode == "offline" else "LLM 판단")
        c2.metric("긴급도", f"{URGENCY_ICON[r.urgency]} {r.urgency}", "규칙 보정" if r.urgency_source == "rule" else None)
        c3.metric("고객 불만도", f"{r.frustration}/100", r.frustration_level, delta_color="off")
        c4.metric("상담사 검토", "필요" if r.needs_human else "자동 응대 가능")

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
    st.write("문의 데이터를 일괄 분류해서 유형·긴급도·추이를 한눈에 봅니다.")
    uploaded = st.file_uploader("CSV 업로드 (text, date 열 필요). 없으면 샘플 데이터 사용", type="csv")
    df = pd.read_csv(uploaded) if uploaded else pd.read_csv(TRAIN_PATH)
    if not uploaded:
        st.caption("샘플 데이터는 모델 학습에 쓴 데이터라서 분류 결과가 실제 성능보다 좋게 보입니다. "
                   "실제 성능은 reports/eval_results.md를 참고하세요.")

    if "text" not in df.columns:
        st.error("CSV에 'text' 열이 필요합니다.")
        st.stop()

    preds = copilot.classifier.predict_many(df["text"].astype(str))
    df = df.reset_index(drop=True)
    df["예측_유형"] = preds["category"]
    df["예측_긴급도"] = preds["urgency"]
    df["불만도"] = df["text"].astype(str).map(rules.frustration_score)

    m1, m2, m3 = st.columns(3)
    m1.metric("전체 문의", f"{len(df)}건")
    m2.metric("긴급 문의", f"{(df['예측_긴급도'] == '높음').sum()}건")
    m3.metric("평균 불만도", f"{df['불만도'].mean():.0f}/100")

    if "date" in df.columns:
        spikes = detect_spikes(df, cat_col="예측_유형")
        if spikes:
            st.subheader("🚨 문의 급증 감지")
            for s in spikes:
                st.error(f"**{s['week'].month}월 {s['week'].day}일 주** · {s['category']} 문의 {s['count']}건 "
                         f"(평소 주간 {s['baseline']:.0f}건의 {s['ratio']:.1f}배)")
        else:
            st.success("평소보다 문의가 크게 늘어난 유형이 없습니다.")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("유형별 문의 수")
        st.bar_chart(df["예측_유형"].value_counts(), horizontal=True)
    with g2:
        st.subheader("유형 × 긴급도")
        st.dataframe(pd.crosstab(df["예측_유형"], df["예측_긴급도"]), use_container_width=True)

    if "date" in df.columns:
        st.subheader("주간 문의 추이")
        st.line_chart(weekly_counts(df, cat_col="예측_유형"))

    st.subheader("🔴 우선 처리 대상")
    urgent = df[df["예측_긴급도"] == "높음"].sort_values("불만도", ascending=False)
    st.dataframe(urgent[[c for c in ["date", "text", "예측_유형", "불만도"] if c in urgent.columns]],
                 use_container_width=True, hide_index=True)
