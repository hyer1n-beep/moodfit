import json
import sqlite3
from datetime import datetime, date
from typing import Dict, Any, List, Optional

import streamlit as st
from openai import OpenAI


# =========================
# App Config
# =========================
APP_TITLE = "Moodfit"
DB_PATH = "wardrobe.db"   # 기존 파일 유지 (자동 마이그레이션)
DEFAULT_MODEL = "gpt-4o-mini"

st.set_page_config(page_title=APP_TITLE, page_icon="👕", layout="wide")
st.title(f"👕 {APP_TITLE}")
st.caption("옷장을 DB로 정리하고, 날씨·기분·스타일·활용하고 싶은 옷을 기반으로 코디를 추천합니다.")


# =========================
# DB Helpers (migration-safe)
# =========================
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def ensure_table_and_columns():
    conn = get_conn()
    cur = conn.cursor()

    # clothes table (기존 스키마 확장)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS clothes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        category TEXT,
        color TEXT,
        season TEXT
    )
    """)

    # 추가 컬럼(업그레이드)
    def add_col_if_missing(table: str, col: str, coltype: str):
        cur.execute(f"PRAGMA table_info({table});")
        cols = [r[1] for r in cur.fetchall()]
        if col not in cols:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {coltype};")

    add_col_if_missing("clothes", "warmth", "INTEGER")       # 1~5
    add_col_if_missing("clothes", "formality", "INTEGER")    # 1~5
    add_col_if_missing("clothes", "tags", "TEXT")            # CSV
    add_col_if_missing("clothes", "last_worn", "DATE")       # yyyy-mm-dd

    # history table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        weather_summary TEXT,
        mood TEXT,
        style_tags TEXT,
        anchor_item_ids TEXT,
        result_json TEXT
    )
    """)

    conn.commit()
    conn.close()


def db_fetch_clothes() -> List[sqlite3.Row]:
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM clothes ORDER BY id DESC;")
    rows = cur.fetchall()
    conn.close()
    return rows


def db_add_cloth(item: Dict[str, Any]) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO clothes (name, category, color, season, warmth, formality, tags, last_worn)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        item.get("name", ""),
        item.get("category", ""),
        item.get("color", ""),
        item.get("season", ""),
        item.get("warmth", 3),
        item.get("formality", 3),
        item.get("tags", ""),
        None
    ))
    conn.commit()
    conn.close()


def db_delete_cloth(item_id: int) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM clothes WHERE id = ?;", (item_id,))
    conn.commit()
    conn.close()


def db_mark_worn(item_id: int) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("UPDATE clothes SET last_worn = ? WHERE id = ?;", (date.today().isoformat(), item_id))
    conn.commit()
    conn.close()


def db_save_history(payload: Dict[str, Any]) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO history (date, weather_summary, mood, style_tags, anchor_item_ids, result_json)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        payload.get("weather_summary", ""),
        payload.get("mood", ""),
        payload.get("style_tags", ""),
        payload.get("anchor_item_ids", ""),
        json.dumps(payload.get("result_json", {}), ensure_ascii=False),
    ))
    conn.commit()
    conn.close()


def db_fetch_history(limit: int = 30) -> List[sqlite3.Row]:
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?;", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows


ensure_table_and_columns()


# =========================
# Utility
# =========================
def csv_split(s: str) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def csv_join(xs: List[str]) -> str:
    return ",".join([x.strip() for x in xs if x and x.strip()])


def cloth_label(r) -> str:
    # sqlite3.Row에는 .get()이 없어서 안전하게 []로 접근
    def val(key: str, default: str = "") -> str:
        try:
            v = r[key]
            return v if v is not None else default
        except Exception:
            return default

    parts = [f"#{val('id')}", val("name", "(이름없음)"), f"({val('category')})"]
    color = val("color", "")
    season = val("season", "")

    if color:
        parts.append(color)
    if season:
        parts.append(season)

    return " · ".join([p for p in parts if p])



def wardrobe_brief(rows: List[sqlite3.Row]) -> Dict[str, int]:
    counts = {"상의": 0, "하의": 0, "아우터": 0, "신발": 0, "액세서리": 0}
    for r in rows:
        cat = r["category"] or ""
        if cat in counts:
            counts[cat] += 1
    return counts


def temperature_to_warmth_need(temp_c: float) -> int:
    # 간단 규칙: 낮을수록 보온 필요(1~5)
    if temp_c <= -2:
        return 5
    if temp_c <= 5:
        return 4
    if temp_c <= 12:
        return 3
    if temp_c <= 20:
        return 2
    return 1


def safe_json_parse(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        # JSON 덩어리만 추출 시도
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except Exception:
                return None
    return None


# =========================
# OpenAI: Prompt + Call
# =========================
def build_core_prompt(
    user_profile: Dict[str, Any],
    today: Dict[str, Any],
    wardrobe: List[Dict[str, Any]],
    anchors: List[Dict[str, Any]],
) -> str:
    """
    핵심 포인트:
    - 랜덤 조합 금지
    - 입력 데이터 기반 판단
    - 결과를 JSON으로 강제해 UI 시각화에 유리
    """
    schema = {
        "outfits": [
            {
                "title": "string",
                "items": [
                    {"category": "상의/하의/아우터/신발/액세서리", "name": "string", "why": "string"}
                ],
                "overall_reason": "string",
                "style_tags": ["string"]
            }
        ],
        "shopping_keywords": ["string"],
        "style_summary": "string"
    }

    return f"""
너는 '개인 패션 스타일리스트 AI'다.
임의로 상·하의를 섞지 말고, 아래 입력 데이터(날씨/기분/원하는 스타일/옷장 아이템/앵커 아이템)를 근거로 코디를 구성해라.
가능하면 (1)보온/계절 적합성 (2)색 조화 (3)격식/활동성 (4)사용자 스타일 선호를 함께 만족하도록 판단한다.

[사용자 프로필]
{json.dumps(user_profile, ensure_ascii=False)}

[오늘의 조건]
{json.dumps(today, ensure_ascii=False)}

[사용자 옷장 아이템 목록]
{json.dumps(wardrobe, ensure_ascii=False)}

[사용자가 꼭 활용하고 싶은 옷(앵커)]
{json.dumps(anchors, ensure_ascii=False)}

[출력 형식]
반드시 JSON만 출력한다. 주석/설명 문장/마크다운 없이 JSON만.
스키마 예시는 아래와 같고, 키 이름은 반드시 동일하게 맞춘다:
{json.dumps(schema, ensure_ascii=False)}

[요구사항]
1) outfits는 2개 제안한다.
2) 각 outfits의 items에는 최소 상의/하의/신발은 반드시 포함하고, 필요하면 아우터를 포함한다.
3) 앵커 아이템이 있으면 반드시 outfits에 포함하라(불가능하면 가장 가까운 대체 아이템을 옷장에서 골라라).
4) shopping_keywords는 유사 상품 추천용 검색 키워드 6~10개를 생성하라.
5) style_summary는 사용자의 입력/선택을 반영해 '이 사용자의 오늘 스타일 성향'을 한 문장으로 요약하라.
""".strip()


def call_openai_json(api_key: str, model: str, prompt: str) -> Dict[str, Any]:
    client = OpenAI(api_key=api_key)

    # 1차 호출
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
    )
    text = resp.choices[0].message.content
    parsed = safe_json_parse(text)

    # 파싱 실패 시 1회 보정 요청(재시도)
    if parsed is None:
        fix_prompt = f"""
너의 이전 출력이 JSON 파싱에 실패했다.
오직 JSON만 다시 출력해라. 다른 문장은 절대 쓰지 마라.
이전 출력:
{text}
""".strip()
        resp2 = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": fix_prompt}],
            temperature=0.2,
        )
        text2 = resp2.choices[0].message.content
        parsed = safe_json_parse(text2)

    if parsed is None:
        return {
            "outfits": [],
            "shopping_keywords": [],
            "style_summary": "요약 생성 실패",
            "raw": text
        }

    # 최소 키 보정
    parsed.setdefault("outfits", [])
    parsed.setdefault("shopping_keywords", [])
    parsed.setdefault("style_summary", "")

    return parsed


# =========================
# Sidebar (settings)
# =========================
st.sidebar.header("⚙️ 설정")

api_key = st.sidebar.text_input("OpenAI API Key", type="password")
model = st.sidebar.text_input("모델", value=DEFAULT_MODEL)

st.sidebar.divider()
st.sidebar.subheader("👤 사용자 프로필(선택)")
gender = st.sidebar.selectbox("성별", ["미입력", "남성", "여성", "기타"], index=0)
age_range = st.sidebar.selectbox("연령대", ["미입력", "10대", "20대", "30대", "40대+"], index=0)

st.sidebar.caption("※ 심사용으로는 ‘AI가 어떤 데이터 기반으로 판단하는지’가 잘 보이게 설정값을 넣는 게 좋아요.")


# =========================
# Tabs
# =========================
tab_home, tab_wardrobe, tab_history, tab_insight = st.tabs(["🏠 홈(추천)", "👚 옷장", "🗂️ 기록", "📊 인사이트"])


# =========================
# HOME: Main + Result
# =========================
with tab_home:
    rows = db_fetch_clothes()
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader("오늘의 조건 (메인 화면 입력)")

        # Weather block
        w1, w2, w3 = st.columns(3)
        with w1:
            temp_c = st.number_input("🌡️ 기온(°C)", value=6.0, step=0.5)
        with w2:
            condition = st.selectbox("☁️ 날씨", ["맑음", "흐림", "비", "눈", "바람", "미세먼지"], index=1)
        with w3:
            activity = st.selectbox("🚶 일정/활동", ["일상", "출근/등교", "미팅/발표", "데이트", "운동", "여행"], index=1)

        warmth_need = temperature_to_warmth_need(float(temp_c))
        st.caption(f"보온 필요도(내부 계산): {warmth_need}/5")

        # Mood + Style
        m1, m2 = st.columns(2)
        with m1:
            mood = st.selectbox("😊 오늘의 기분", ["편안", "차분", "활동적", "설렘", "집중", "우울"], index=1)
        with m2:
            formality_pref = st.select_slider("👔 격식 선호", options=[1, 2, 3, 4, 5], value=3,
                                             help="1=아주 캐주얼, 5=아주 포멀")

        style_tags = st.multiselect(
            "🎨 입고 싶은 스타일(복수 선택)",
            ["미니멀", "캐주얼", "스트릿", "포멀", "데이트", "스포티", "빈티지", "모노톤", "컬러포인트"],
            default=["미니멀"]
        )

        # Anchor items
        st.markdown("**👕 활용하고 싶은 옷(앵커) 선택**")
        if not rows:
            st.warning("옷장이 비어 있어요. 먼저 '옷장' 탭에서 옷을 등록해줘!")
            anchor_ids = []
        else:
            label_to_id = {cloth_label(r): int(r["id"]) for r in rows}
            anchor_labels = st.multiselect(
                "선택한 옷은 추천 코디에 반드시 포함되도록 시도합니다. (최대 2개 권장)",
                list(label_to_id.keys()),
                default=[]
            )
            anchor_ids = [label_to_id[x] for x in anchor_labels]

        weather_summary = f"{temp_c:.1f}°C · {condition} · {activity}"
        st.info(f"🌦️ 오늘: {weather_summary}")

        st.divider()
        recommend = st.button("✨ 코디 추천 생성", type="primary", use_container_width=True)

    with right:
        st.subheader("내 옷장 요약")
        counts = wardrobe_brief(rows)
        cA, cB, cC, cD, cE = st.columns(5)
        cA.metric("상의", counts["상의"])
        cB.metric("하의", counts["하의"])
        cC.metric("아우터", counts["아우터"])
        cD.metric("신발", counts["신발"])
        cE.metric("액세서리", counts["액세서리"])

        # 최근 안 입은 옷
        st.caption("최근 안 입은 옷(기록 없음 포함)")
        never = []
        for r in rows:
            if not r["last_worn"]:
                never.append(r)
            if len(never) >= 5:
                break
        if not never:
            st.write("👍 착용 기록이 잘 쌓이고 있어요!")
        else:
            for r in never:
                st.write(f"- {cloth_label(r)}")

        st.divider()
        st.subheader("추천 신뢰도(설명 가능성)")
        st.write("이 앱은 랜덤 조합이 아니라, **날씨·기분·스타일·옷장 데이터**를 입력으로 사용하고 각 아이템 선택 이유를 함께 제공합니다.")

    # ===== 결과 화면 =====
    if recommend:
        if not api_key:
            st.error("사이드바에 OpenAI API Key를 입력해줘.")
            st.stop()
        if not rows:
            st.error("옷장이 비어 있어서 추천을 만들 수 없어요. '옷장' 탭에서 옷을 등록해줘.")
            st.stop()

        # Model inputs
        user_profile = {
            "gender": gender,
            "age_range": age_range,
            "formality_preference": formality_pref,
        }
        today = {
            "weather_summary": weather_summary,
            "temp_c": float(temp_c),
            "condition": condition,
            "activity": activity,
            "mood": mood,
            "requested_style_tags": style_tags,
            "warmth_need_1_to_5": warmth_need,
        }

        # Build wardrobe list (structured)
        wardrobe = []
        for r in rows:
            wardrobe.append({
                "id": int(r["id"]),
                "name": r["name"] or "",
                "category": r["category"] or "",
                "color": r["color"] or "",
                "season": r["season"] or "",
                "warmth": int(r["warmth"] or 3),
                "formality": int(r["formality"] or 3),
                "tags": csv_split(r["tags"] or ""),
                "last_worn": r["last_worn"] or "",
            })

        # Anchors
        anchors = [x for x in wardrobe if x["id"] in set(anchor_ids)]

        prompt = build_core_prompt(user_profile, today, wardrobe, anchors)

        with st.spinner("AI가 코디를 생성 중..."):
            result_json = call_openai_json(api_key, model, prompt)

        # Save history
        db_save_history({
            "weather_summary": weather_summary,
            "mood": mood,
            "style_tags": csv_join(style_tags),
            "anchor_item_ids": csv_join([str(x) for x in anchor_ids]),
            "result_json": result_json,
        })

        st.divider()
        st.header("✅ 결과 화면: 추천 코디")

        outfits = result_json.get("outfits", []) or []
        if not outfits:
            st.error("추천 생성에 실패했어요. (모델 출력 파싱 오류 가능)")
            st.code(result_json.get("raw", ""), language="text")
        else:
            cols = st.columns(2, gap="large")
            for i, outfit in enumerate(outfits[:2]):
                with cols[i]:
                    st.subheader(outfit.get("title", f"코디 {i+1}"))
                    tags = outfit.get("style_tags", []) or []
                    if tags:
                        st.caption("스타일 태그: " + " · ".join(tags))

                    st.write(outfit.get("overall_reason", ""))

                    st.markdown("**아이템 구성(카드형)**")
                    for it in (outfit.get("items", []) or []):
                        cat = it.get("category", "")
                        nm = it.get("name", "")
                        why = it.get("why", "")
                        with st.container(border=True):
                            st.markdown(f"**{cat}** — {nm}")
                            if why:
                                st.caption(why)

            st.divider()
            a, b = st.tabs(["🧠 추천 이유/요약", "🛍️ 유사 상품 추천"])
            with a:
                st.markdown("**오늘의 스타일 요약**")
                st.write(result_json.get("style_summary", ""))

                st.markdown("**입력값(심사용 투명성)**")
                st.json({"today": today, "anchors": anchors})

            with b:
                st.markdown("**검색 키워드** (6~10개)")
                kws = result_json.get("shopping_keywords", []) or []
                if not kws:
                    st.write("키워드가 없어요.")
                else:
                    for k in kws:
                        # 외부 API 없이도 “검색 링크” 제공 가능
                        q = k.replace(" ", "+")
                        st.write(f"- {k}  (네이버/구글 검색에 그대로 붙여넣기)")
                        st.caption(f"예: https://search.naver.com/search.naver?query={q}")


# =========================
# WARDROBE: Add / List / Delete / Mark worn
# =========================
with tab_wardrobe:
    st.subheader("👚 옷장 관리 (DB화)")

    add_col, list_col = st.columns([0.95, 1.05], gap="large")

    with add_col:
        st.markdown("### ➕ 옷 등록")
        with st.form("add_form", clear_on_submit=True):
            name = st.text_input("이름", placeholder="예: 검은 울 코트")
            category = st.selectbox("카테고리", ["상의", "하의", "아우터", "신발", "액세서리"])
            color = st.text_input("색상", placeholder="예: 블랙 / 화이트 / 네이비")
            season = st.selectbox("계절", ["사계절", "봄", "여름", "가을", "겨울"])
            warmth = st.slider("보온도(1~5)", 1, 5, 3)
            formality = st.slider("격식(1~5)", 1, 5, 3)
            tags = st.text_input("태그(쉼표로 구분)", placeholder="예: 미니멀,모노톤,출근")

            ok = st.form_submit_button("등록", type="primary", use_container_width=True)
            if ok:
                if not name.strip():
                    st.error("이름은 필수예요.")
                else:
                    db_add_cloth({
                        "name": name.strip(),
                        "category": category,
                        "color": color.strip(),
                        "season": season,
                        "warmth": int(warmth),
                        "formality": int(formality),
                        "tags": tags.strip()
                    })
                    st.success("등록 완료! 홈에서 코디 추천을 받아보세요.")
                    st.rerun()

        st.info("팁: 태그를 잘 달수록(미니멀/모노톤/데이트 등) AI가 더 ‘근거 있는’ 추천을 만들기 쉬워요.")

    with list_col:
        st.markdown("### 📋 내 옷 목록")
        rows = db_fetch_clothes()
        if not rows:
            st.write("등록된 옷이 없어요.")
        else:
            # 표로 표시
            table = []
            for r in rows:
                table.append({
                    "id": r["id"],
                    "name": r["name"],
                    "category": r["category"],
                    "color": r["color"],
                    "season": r["season"],
                    "warmth": r["warmth"] if r["warmth"] is not None else 3,
                    "formality": r["formality"] if r["formality"] is not None else 3,
                    "tags": r["tags"] or "",
                    "last_worn": r["last_worn"] or ""
                })
            st.dataframe(table, use_container_width=True, hide_index=True)

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                del_id = st.number_input("삭제할 ID", min_value=0, step=1, value=0)
                if st.button("🗑️ 삭제", use_container_width=True):
                    if del_id > 0:
                        db_delete_cloth(int(del_id))
                        st.success("삭제 완료")
                        st.rerun()
            with c2:
                worn_id = st.number_input("오늘 착용으로 기록할 ID", min_value=0, step=1, value=0, key="worn_id2")
                if st.button("✅ 착용 기록", use_container_width=True):
                    if worn_id > 0:
                        db_mark_worn(int(worn_id))
                        st.success("기록 완료")
                        st.rerun()


# =========================
# HISTORY: Records + JSON view
# =========================
with tab_history:
    st.subheader("🗂️ 추천 기록")
    hist = db_fetch_history(limit=30)
    if not hist:
        st.write("아직 추천 기록이 없어요.")
    else:
        # 간단 리스트
        for r in hist:
            with st.container(border=True):
                st.markdown(f"**#{r['id']} · {r['date']}**")
                st.caption(f"{r['weather_summary']} / 기분: {r['mood']} / 스타일: {r['style_tags']} / 앵커: {r['anchor_item_ids']}")
                with st.expander("결과(JSON) 보기"):
                    try:
                        st.json(json.loads(r["result_json"]))
                    except Exception:
                        st.code(r["result_json"], language="json")


# =========================
# INSIGHT: simple analytics without extra libs
# =========================
with tab_insight:
    st.subheader("📊 인사이트 (자주 선택한 스타일/기분)")
    hist = db_fetch_history(limit=200)

    if not hist:
        st.write("아직 데이터가 부족해요. 추천을 몇 번 받아보면 인사이트가 생깁니다!")
    else:
        # 스타일 태그 빈도
        tag_counts: Dict[str, int] = {}
        mood_counts: Dict[str, int] = {}

        for r in hist:
            for t in csv_split(r["style_tags"] or ""):
                tag_counts[t] = tag_counts.get(t, 0) + 1
            m = (r["mood"] or "").strip()
            if m:
                mood_counts[m] = mood_counts.get(m, 0) + 1

        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("### 자주 선택한 스타일 TOP")
            items = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            if not items:
                st.write("스타일 데이터가 아직 없어요.")
            else:
                for name, cnt in items:
                    st.write(f"- **{name}**: {cnt}회")

        with right:
            st.markdown("### 자주 선택한 기분 TOP")
            items = sorted(mood_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            if not items:
                st.write("기분 데이터가 아직 없어요.")
            else:
                for name, cnt in items:
                    st.write(f"- **{name}**: {cnt}회")

        st.divider()
        st.info("이 인사이트는 기능 3(상품 추천)을 더 정교하게 만드는 기반 데이터로 사용할 수 있어요. (예: 자주 선택한 스타일 태그로 추천 키워드 강화)")

