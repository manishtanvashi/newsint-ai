import streamlit as st
from src.retrieval.retriever import search
from src.retrieval.reranker import rerank
from src.retrieval.keyword_boost import keyword_match_boost, clean_query, get_suggestions, is_weak_match
from src.generation.multi_agent import generate_multi_agent_answer, generate_news_stories, format_bullets, generate_general_answer
from src.validation.query_validator import validate_query
from src.validation.query_rewriter import rewrite_query


def normalize_response(ans):
    """Normalize response to always have the same shape"""
    if isinstance(ans, dict):
        return {
            "answer": str(ans.get("answer", ans.get("hook", ""))).strip(),
            "suggested_topics": ans.get("suggested_topics", []) or []
        }
    return {
        "answer": str(ans).strip() if ans else "",
        "suggested_topics": []
    }

# ─────────────────────────────────────────
#  PAGE CONFIG  — must be the FIRST st call
# ─────────────────────────────────────────
st.set_page_config(
    page_title="NEWSINT // AI News Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────
#  GLOBAL CSS  — NASA / mission-control aesthetic
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ─────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600;700&family=Orbitron:wght@400;700;900&display=swap');

/* ── Reset / Base ───────────────────────── */
html, body, [class*="css"] {
    background-color: #020c18 !important;
    color: #c8dff0 !important;
    font-family: 'Rajdhani', sans-serif !important;
}

/* ── Starfield canvas ───────────────────── */
#stars-canvas {
    position: fixed;
    top: 0; left: 0;
    width: 100vw; height: 100vh;
    pointer-events: none;
    z-index: 0;
}

/* ── App wrapper ─────────────────────────── */
.block-container {
    padding: 2rem 3rem 4rem !important;
    max-width: 1400px !important;
    position: relative;
    z-index: 1;
}

/* ── Header bar ─────────────────────────── */
.nasa-header {
    display: flex;
    align-items: center;
    gap: 1.5rem;
    padding: 1.2rem 2rem;
    background: linear-gradient(135deg, rgba(0,24,48,0.95), rgba(0,40,80,0.85));
    border: 1px solid #0a4a7a;
    border-left: 4px solid #00b4ff;
    box-shadow: 0 0 40px rgba(0,180,255,0.12), inset 0 0 60px rgba(0,60,120,0.15);
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
}
.nasa-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 1px;
    background: linear-gradient(90deg, transparent, #00b4ff, transparent);
    animation: scanline 4s linear infinite;
}
@keyframes scanline {
    0% { opacity: 0.3; transform: scaleX(0.3); }
    50% { opacity: 1; transform: scaleX(1); }
    100% { opacity: 0.3; transform: scaleX(0.3); }
}
.mission-badge {
    font-family: 'Orbitron', monospace;
    font-size: 0.6rem;
    color: #00b4ff;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    line-height: 1.8;
}
.system-id {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #4a8ab0;
    letter-spacing: 0.15em;
}
.header-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 2.2rem !important;
    font-weight: 900 !important;
    color: #e8f4ff !important;
    letter-spacing: 0.12em !important;
    margin: 0 !important;
    text-shadow: 0 0 30px rgba(0,180,255,0.5), 0 0 60px rgba(0,100,200,0.3);
    line-height: 1 !important;
}
.header-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #4a9ac0;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #00ff9d;
    box-shadow: 0 0 10px #00ff9d, 0 0 20px #00ff9d;
    animation: pulse-dot 2s ease-in-out infinite;
    flex-shrink: 0;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.6; transform: scale(0.85); }
}
.corner-tag {
    margin-left: auto;
    text-align: right;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #2a6a9a;
    line-height: 1.9;
}

/* ── Input panel ────────────────────────── */
.input-panel {
    background: linear-gradient(135deg, rgba(0,20,45,0.9), rgba(0,30,60,0.8));
    border: 1px solid #0a3a60;
    border-top: 2px solid #0070b8;
    padding: 1.8rem 2rem;
    margin-bottom: 2rem;
    position: relative;
}
.input-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #0080c8;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* ── Streamlit input override ────────────── */
.stTextInput > div > div > input {
    background: rgba(0,15,35,0.95) !important;
    border: 1px solid #0a4a7a !important;
    border-bottom: 2px solid #0070b8 !important;
    color: #a0d8f8 !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    padding: 0.85rem 1rem !important;
    border-radius: 0 !important;
    caret-color: #00b4ff;
    box-shadow: inset 0 0 20px rgba(0,60,120,0.3) !important;
    transition: all 0.3s ease !important;
}
.stTextInput > div > div > input:focus {
    border-bottom-color: #00b4ff !important;
    box-shadow: inset 0 0 30px rgba(0,100,200,0.3), 0 2px 0 #00b4ff !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder {
    color: #1a4a6a !important;
    font-style: italic;
}

/* ── Button override ─────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #003060, #004a90) !important;
    color: #a0d8ff !important;
    border: 1px solid #0060b0 !important;
    border-top: 1px solid #0090e0 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.3em !important;
    padding: 0.8rem 2.5rem !important;
    border-radius: 0 !important;
    text-transform: uppercase !important;
    transition: all 0.25s ease !important;
    position: relative;
    overflow: hidden;
    width: 100% !important;
}
.stButton > button::after {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0,180,255,0.15), transparent);
    transition: left 0.5s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #004080, #0060c0) !important;
    color: #e0f4ff !important;
    border-color: #00b4ff !important;
    box-shadow: 0 0 25px rgba(0,180,255,0.3), inset 0 0 15px rgba(0,120,200,0.2) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:hover::after { left: 100%; }
.stButton > button:active { transform: translateY(0) !important; }

/* ── Result card ─────────────────────────── */
.result-card {
    background: linear-gradient(160deg, rgba(0,18,40,0.97), rgba(0,25,55,0.93));
    border: 1px solid #0a3a60;
    border-left: 3px solid #00b4ff;
    padding: 2rem 2.2rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    animation: card-in 0.6s ease forwards;
}
@keyframes card-in {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; right: 0;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(0,100,200,0.08), transparent 70%);
    pointer-events: none;
}
.result-query-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #00b4ff;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.result-query-tag::before {
    content: '▶';
    font-size: 0.5rem;
    color: #00ff9d;
}
.result-query-text {
    font-family: 'Orbitron', monospace;
    font-size: 1.05rem;
    color: #e0f0ff;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin-bottom: 1.2rem;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid rgba(0,100,180,0.3);
}
.answer-body {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.1rem;
    font-weight: 400;
    color: #b0cce0;
    line-height: 1.75;
}
/* Make markdown inside answer look good */
.answer-body strong { color: #7dd4f8; }
.answer-body h1, .answer-body h2, .answer-body h3 {
    font-family: 'Orbitron', monospace;
    color: #a0d4f0;
    letter-spacing: 0.05em;
}
.answer-body ul li::marker { color: #00b4ff; }
.answer-body a { color: #40aaff; }

/* ── Source expander ─────────────────────── */
.streamlit-expanderHeader {
    background: rgba(0,15,35,0.8) !important;
    border: 1px solid #0a3060 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.7rem !important;
    color: #4a8ab0 !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    border-radius: 0 !important;
}
.streamlit-expanderContent {
    background: rgba(0,10,28,0.9) !important;
    border: 1px solid #0a2a50 !important;
    border-top: none !important;
    border-radius: 0 !important;
}

/* ── Source item ─────────────────────────── */
.source-item {
    padding: 0.85rem 1.2rem;
    border-left: 2px solid #0050a0;
    margin-bottom: 0.7rem;
    background: rgba(0,20,45,0.6);
    transition: border-color 0.2s ease;
}
.source-item:hover { border-left-color: #00b4ff; }
.source-num {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.62rem;
    color: #00b4ff;
    letter-spacing: 0.2em;
}
.source-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: #c0dcf0;
    margin: 0.15rem 0;
}
.source-title-link {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: #00b4ff;
    margin: 0.15rem 0;
    text-decoration: none;
    transition: color 0.2s ease, text-shadow 0.2s ease;
    cursor: pointer;
}
.source-title-link:hover {
    color: #7dd4f8;
    text-decoration: underline;
    text-shadow: 0 0 10px rgba(0,180,255,0.3);
}
.source-url {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #2a6a9a;
    word-break: break-all;
}
.source-url a {
    color: #3080b8 !important;
    text-decoration: none;
}
.source-url a:hover { color: #00b4ff !important; text-decoration: underline; }

/* ── Hook Answer (Product Style) ─────────── */
.hook-answer {
    font-family: 'Nunito', sans-serif;
    font-size: 1.1rem;
    line-height: 1.6;
    color: #e0f0ff;
    margin-bottom: 1.5rem;
    padding: 1.5rem;
    background: rgba(0,30,60,0.4);
    border-left: 4px solid #00b4ff;
    border-radius: 8px;
}

.hook-answer strong {
    font-weight: 700;
    color: #00b4ff;
}

.hook-answer ul {
    list-style: none;
    padding: 0;
    margin: 0;
}

.hook-answer li {
    padding: 0.8rem 0;
    border-bottom: 1px solid rgba(0,180,255,0.1);
    display: block;
}

.hook-answer li:last-child {
    border-bottom: none;
}

.hook-answer li::before {
    content: "•";
    color: #00b4ff;
    margin-right: 0.8rem;
    font-weight: bold;
}

/* ── Divider ─────────────────────────────── */
hr { border-color: #0a3060 !important; }

/* ── Spinner ─────────────────────────────── */
.stSpinner > div {
    border-top-color: #00b4ff !important;
}

/* ── Scrollbar ───────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #020c18; }
::-webkit-scrollbar-thumb { background: #0a3a60; }
::-webkit-scrollbar-thumb:hover { background: #00b4ff; }

/* ── Grid telemetry strip ────────────────── */
.telemetry-strip {
    display: flex;
    gap: 1.5rem;
    padding: 0.7rem 1.2rem;
    background: rgba(0,15,35,0.8);
    border: 1px solid #0a2a50;
    margin-bottom: 2rem;
    overflow-x: auto;
}
.tele-item {
    flex-shrink: 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.62rem;
    color: #2a5a7a;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.tele-item span {
    color: #00b4ff;
    font-weight: bold;
}
.tele-sep { color: #0a2a40; }

/* ── Empty state ─────────────────────────── */
.empty-state {
    text-align: center;
    padding: 5rem 2rem;
    opacity: 0.4;
}
.empty-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    display: block;
}
.empty-text {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #2a5070;
    letter-spacing: 0.3em;
    text-transform: uppercase;
}
</style>

<!-- Enhanced Starfield with Shooting Stars and Nebula -->
<canvas id="stars-canvas"></canvas>
<script>
(function() {
    const canvas = document.getElementById('stars-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let W = canvas.width  = window.innerWidth;
    let H = canvas.height = window.innerHeight;
    
    // Background stars
    const stars = Array.from({length: 250}, () => ({
        x: Math.random() * W,
        y: Math.random() * H,
        r: Math.random() * 1.5 + 0.3,
        a: Math.random(),
        s: Math.random() * 0.006 + 0.001,
    }));
    
    // Shooting stars
    const shootingStars = [];
    function createShootingStar() {
        return {
            x: Math.random() * W,
            y: Math.random() * H * 0.5,
            vx: (Math.random() - 0.5) * 8 + 4,
            vy: Math.random() * 4 + 2,
            len: Math.random() * 80 + 40,
            life: 1,
            decay: Math.random() * 0.02 + 0.01
        };
    }
    
    // Nebula clouds
    const nebulae = Array.from({length: 5}, () => ({
        x: Math.random() * W,
        y: Math.random() * H,
        r: Math.random() * 300 + 200,
        hue: Math.random() * 60 + 180,
        a: Math.random() * 0.03 + 0.01,
        dx: (Math.random() - 0.5) * 0.2,
        dy: (Math.random() - 0.5) * 0.2
    }));
    
    let frame = 0;
    
    function draw() {
        ctx.clearRect(0, 0, W, H);
        
        // Draw nebula
        nebulae.forEach(n => {
            n.x += n.dx;
            n.y += n.dy;
            if (n.x < -n.r) n.x = W + n.r;
            if (n.x > W + n.r) n.x = -n.r;
            if (n.y < -n.r) n.y = H + n.r;
            if (n.y > H + n.r) n.y = -n.r;
            
            const gradient = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, n.r);
            gradient.addColorStop(0, `hsla(${n.hue}, 70%, 50%, ${n.a})`);
            gradient.addColorStop(0.5, `hsla(${n.hue}, 60%, 30%, ${n.a * 0.5})`);
            gradient.addColorStop(1, 'transparent');
            ctx.fillStyle = gradient;
            ctx.fillRect(0, 0, W, H);
        });
        
        // Draw stars
        stars.forEach(s => {
            s.a += s.s;
            if (s.a > 1) s.s = -Math.abs(s.s);
            if (s.a < 0) s.s = Math.abs(s.s);
            ctx.beginPath();
            ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(160,210,255,${s.a * 0.8})`;
            ctx.fill();
        });
        
        // Draw shooting stars
        if (Math.random() < 0.02) {
            shootingStars.push(createShootingStar());
        }
        
        for (let i = shootingStars.length - 1; i >= 0; i--) {
            const ss = shootingStars[i];
            ss.x += ss.vx;
            ss.y += ss.vy;
            ss.life -= ss.decay;
            
            if (ss.life <= 0) {
                shootingStars.splice(i, 1);
                continue;
            }
            
            const gradient = ctx.createLinearGradient(
                ss.x, ss.y,
                ss.x - ss.vx * ss.len / 10,
                ss.y - ss.vy * ss.len / 10
            );
            gradient.addColorStop(0, `rgba(200, 230, 255, ${ss.life})`);
            gradient.addColorStop(1, 'transparent');
            
            ctx.strokeStyle = gradient;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(ss.x, ss.y);
            ctx.lineTo(ss.x - ss.vx * ss.len / 10, ss.y - ss.vy * ss.len / 10);
            ctx.stroke();
        }
        
        frame++;
        requestAnimationFrame(draw);
    }
    
    draw();
    window.addEventListener('resize', () => {
        W = canvas.width  = window.innerWidth;
        H = canvas.height = window.innerHeight;
    });
})();
</script>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0
if "suggested_query" not in st.session_state:
    st.session_state.suggested_query = None
if "query_key" not in st.session_state:
    st.session_state.query_key = 0
if "query_value" not in st.session_state:
    st.session_state.query_value = ""
if "auto_analyze" not in st.session_state:
    st.session_state.auto_analyze = False

# ─────────────────────────────────────────
#  AVAILABLE TOPICS (Dynamic extraction)
# ─────────────────────────────────────────
def get_available_topics():
    """Extract topics dynamically from the database"""
    try:
        from src.loader import load_documents
        docs = load_documents("data/news.csv")
        # Extract unique categories as topics
        categories = set()
        for doc in docs:
            category = doc.metadata.get("category", "").strip()
            if category:
                categories.add(category)
        
        # Also extract keywords from documents
        keywords = set()
        for doc in docs[:50]:  # Sample first 50 docs for keywords
            keywords_str = doc.metadata.get("keywords", "")
            if keywords_str:
                for kw in keywords_str.split(","):
                    kw = kw.strip()
                    if kw:
                        keywords.add(kw)
        
        # Combine and format
        topics = list(categories) + list(keywords)
        topics = [t for t in topics if t and len(t) > 2]  # Filter empty and very short
        topics = list(set(topics))  # Remove duplicates
        
        if not topics:
            # Fallback to static topics if extraction fails
            return """
- AI in healthcare
- AI in radiology
- AI funding and investment
- AI policy and regulation
- Technology news
- Medical AI applications
- AI in business
- AI ethics and bias
- AI workforce impact
- AI research and development
"""
        
        # Format as list
        topics_list = "\n".join([f"- {topic}" for topic in topics[:20]])  # Limit to top 20
        return topics_list
    except Exception as e:
        # Fallback to static topics on error
        return """
- AI in healthcare
- AI in radiology
- AI funding and investment
- AI policy and regulation
- Technology news
- Medical AI applications
- AI in business
- AI ethics and bias
- AI workforce impact
- AI research and development
"""

AVAILABLE_TOPICS = get_available_topics()

# ─────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="nasa-header">
    <div>
        <div class="mission-badge">MISSION CONTROL  //  NEWS INTELLIGENCE DIVISION</div>
        <div class="header-title">NEWSINT</div>
        <div class="header-sub">Autonomous News Analysis System · v2.4</div>
    </div>
    <div class="status-dot"></div>
    <div class="corner-tag">
        SYSTEM STATUS: NOMINAL<br>
        AGENTS: ONLINE<br>
        RETRIEVAL: ACTIVE
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  TELEMETRY STRIP
# ─────────────────────────────────────────
q_total = st.session_state.query_count
st.markdown(f"""
<div class="telemetry-strip">
    <div class="tele-item">QUERIES PROCESSED <span>{q_total}</span></div>
    <div class="tele-sep">|</div>
    <div class="tele-item">RETRIEVAL ENGINE <span>VECTOR · BM25</span></div>
    <div class="tele-sep">|</div>
    <div class="tele-item">RERANKER <span>CROSS-ENCODER</span></div>
    <div class="tele-sep">|</div>
    <div class="tele-item">AGENTS <span>ANALYST · CRITIC · SYNTHESIZER</span></div>
    <div class="tele-sep">|</div>
    <div class="tele-item">TOP-K <span>3 DOCS</span></div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  INPUT PANEL
# ─────────────────────────────────────────
with st.container():
    st.markdown('<div class="input-label">▸ Intelligence Query</div>', unsafe_allow_html=True)
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input(
            label="query",
            label_visibility="collapsed",
            placeholder="Enter news topic, event, or geopolitical query…",
            key=f"query_input_{st.session_state.query_key}",
            value=st.session_state.query_value,
        )
    with col_btn:
        analyze = st.button("⬡  ANALYZE", use_container_width=True)

# ─────────────────────────────────────────
#  PROCESSING
# ─────────────────────────────────────────
# Auto-analyze if suggestion was clicked
if st.session_state.auto_analyze and st.session_state.query_value:
    query = st.session_state.query_value
    st.session_state.auto_analyze = False
    analyze = True

if analyze and query:
    # Try retrieval first
    clean_q = clean_query(query)
    initial_results = search(clean_q, k=15)
    initial_docs = []
    for item in initial_results:
        if isinstance(item, tuple):
            initial_docs.append(item[0])
        else:
            initial_docs.append(item)
    
    # Check if retrieval found relevant docs
    if initial_docs and not is_weak_match(clean_q, initial_docs):
        # Good match found - use retrieval
        with st.spinner("🛰️  Multi-agent intelligence gathering in progress…"):
            # Rewrite query for better retrieval
            rewritten_query = rewrite_query(clean_q)
            
            # Search without strict filtering - increase k for better coverage
            results = search(rewritten_query, k=15)
            
            # Unpack results (handle both tuple and doc formats)
            docs = []
            for item in results:
                if isinstance(item, tuple):
                    docs.append(item[0])
                else:
                    docs.append(item)
            
            # Apply keyword match boost
            docs = keyword_match_boost(rewritten_query, docs)
            docs = docs[:5]  # Take more docs for better grounding
            
            # Rerank
            docs = rerank(rewritten_query, docs, top_k=3)

            # Check if match is weak
            weak = is_weak_match(rewritten_query, docs)

            # Generate brief answer
            answer  = generate_multi_agent_answer(query, docs)

            # Generate suggestions if weak match
            suggested_topics = []
            if weak:
                suggested_topics = get_suggestions(docs)

            # Add suggested_topics to answer dict
            if isinstance(answer, dict):
                answer["suggested_topics"] = suggested_topics
            else:
                answer = {
                    "answer": answer,
                    "suggested_topics": suggested_topics
                }

            # Store full answer dict in history to preserve suggested_topics
            st.session_state.history.append((query, answer, docs))
            st.session_state.query_count += 1
    else:
        # No good match in database - use general LLM
        with st.spinner("🛰️  Generating answer…"):
            answer = generate_general_answer(query)

            # Generate suggestions from initial docs
            suggested_topics = get_suggestions(initial_docs) if initial_docs else []

            # Store as dict for consistency
            answer_dict = {
                "answer": answer,
                "suggested_topics": suggested_topics
            }
            st.session_state.history.append((query, answer_dict, initial_docs))
            st.session_state.query_count += 1

# ─────────────────────────────────────────
#  RESULTS
# ─────────────────────────────────────────
st.markdown("---")

if not st.session_state.history:
    st.markdown("""
    <div class="empty-state">
        <span class="empty-icon">🛰️</span>
        <div class="empty-text">Awaiting intelligence query<br>// Enter a topic to begin analysis //</div>
    </div>
    """, unsafe_allow_html=True)
else:
    for idx, (q, ans, docs) in enumerate(reversed(st.session_state.history)):
        # Normalize response
        normalized = normalize_response(ans)
        answer_text = normalized["answer"]
        suggested_topics = normalized["suggested_topics"]

        # Treat placeholder / failure strings as no-answer
        bad_markers = [
            "your query is not suitable",
            "data not found",
            "no relevant data",
            "no relevant news found",
        ]
        has_answer = bool(answer_text) and not any(m in answer_text.lower() for m in bad_markers)
        has_suggestions = bool(suggested_topics)

        # ── Result card ──
        st.markdown(f"""
        <div class="result-card">
            <div class="result-query-tag">Intelligence Report</div>
            <div class="result-query-text">{q}</div>
            <div class="answer-body">
        """, unsafe_allow_html=True)

        # ---------- Render exactly ONE main state ----------
        if has_answer:
            # Main answer card only
            formatted_answer = format_bullets(answer_text)
            st.markdown(formatted_answer, unsafe_allow_html=True)

            # Optional: related topics under the answer, but not as an error state
            if has_suggestions:
                st.markdown("### Related topics")
                for topic in suggested_topics[:3]:
                    st.markdown(f"- {topic}")

            # Show the "Here's what's unfolding" button if docs exist
            if docs:
                button_key = f"unfold_button_{idx}_{q}"
                if st.button(f"Here's what's unfolding → Full Story", key=button_key, use_container_width=True):
                    with st.spinner("Loading full story..."):
                        news_stories = generate_news_stories(docs)
                        st.markdown(news_stories)

        elif has_suggestions:
            # Suggestions-only state
            st.markdown("""
            <div style="text-align:center; padding: 2rem 0 1rem 0;">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">🔍</div>
                <div style="font-family: 'Orbitron', monospace; font-size: 1.2rem; color: #ff6b6b; margin-bottom: 1rem;">
                    No exact match found
                </div>
                <div style="font-family: 'Orbitron', monospace; font-size: 1rem; color: #7fcfff; margin-bottom: 1.5rem;">
                    Try one of these related topics
                </div>
            </div>
            """, unsafe_allow_html=True)

            for topic in suggested_topics[:3]:
                st.markdown(f"""
                <div style="
                    font-family: 'Orbitron', monospace;
                    font-size: 1.15rem;
                    color: #00b4ff;
                    margin-bottom: 0.9rem;
                    padding: 0.9rem 1rem;
                    border: 1px solid rgba(0,180,255,0.35);
                    border-radius: 10px;
                    background: rgba(0, 25, 60, 0.55);
                ">
                    {topic}
                </div>
                """, unsafe_allow_html=True)

        else:
            # True empty state only
            st.markdown("""
            <div style="text-align:center; padding: 2rem 0 1rem 0;">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">🔍</div>
                <div style="font-family: 'Orbitron', monospace; font-size: 1.2rem; color: #ff6b6b; margin-bottom: 1rem;">
                    No relevant news found
                </div>
                <div style="font-family: 'Orbitron', monospace; font-size: 1rem; color: #7fcfff;">
                    Try topics like AI policy, healthcare AI, startups, or regulation
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Show sources as clickable links if docs exist
        if docs:
            with st.expander("📡  SOURCE DOCUMENTS"):
                for i, doc in enumerate(docs, 1):
                    title  = doc.metadata.get("title", "Untitled Document")
                    source = doc.metadata.get("source", "")
                    url    = doc.metadata.get("url", "")

                    if url:
                        title_html = f'<a href="{url}" target="_blank" class="source-title-link">{title}</a>'
                    else:
                        title_html = f'<span class="source-title">{title}</span>'

                    st.markdown(f"""
                    <div class="source-item">
                        <div class="source-num">SOURCE // {i:02d}</div>
                        {title_html}
                        <div class="source-url">📍 {source}</div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("</div></div>", unsafe_allow_html=True)